import json
import os

from .hashing import sha256_file, sha256_state

PRED_LINEARS = ("qlinear1", "qlinear2", "qlinear3", "klinear1", "klinear2", "klinear3")


class CheckpointError(RuntimeError):
    pass


def _torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def pinned(kind, path_key):
    """Return the pinned record for a checkpoint (or None if nothing was pinned yet)."""
    pin_file = os.environ.get("JREPRO_PIN_FILE") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "pinned_checkpoints.json")
    if not os.path.exists(pin_file):
        return None, pin_file
    with open(pin_file) as f:
        pins = json.load(f)
    return pins.get(kind, {}).get(path_key), pin_file





def inspect_predictor(pred_dir, num_layers=32):
    pth = os.path.join(pred_dir, "predictor.pth")
    cfgp = os.path.join(pred_dir, "pruned_config.pth")
    for p in (pth, cfgp):
        if not os.path.exists(p):
            raise CheckpointError(f"missing predictor file {p}. A trained predictor is required; this framework "
                                  "never substitutes a randomly initialised predictor for Llama-2.")
    state = _torch_load(pth)
    cfg = _torch_load(cfgp)
    layers = cfg["layers"]
    rep = {
        "predictor_dir": os.path.realpath(pred_dir),
        "predictor_pth_sha256": sha256_file(pth),
        "pruned_config_sha256": sha256_file(cfgp),
        "predictor_pth_bytes": os.path.getsize(pth),
        "tensor_count": len(state),
        "weight_tensors": sum(k.endswith(".weight") for k in state),
        "bias_tensors": sum(k.endswith(".bias") for k in state),
        "parameter_count": int(sum(v.numel() for v in state.values())),
        "dtypes": sorted({str(v.dtype) for v in state.values()}),
        "num_layers_in_config": len(layers),
        "state_sha256": sha256_state(state),
    }

    problems = []
    for i, lc in enumerate(layers):
        if lc is None:
            problems.append(f"layer {i}: pruned_config entry is None")
            continue
        pre = f"model.layers.{i}.self_attn.predictor."
        exp = {"qlinear1": (lc["q1_outdim"], None), "qlinear2": (lc["q2_outdim"], lc["q1_outdim"]),
               "qlinear3": (None, lc["q2_outdim"]), "klinear1": (lc["k1_outdim"], None),
               "klinear2": (lc["k2_outdim"], lc["k1_outdim"]), "klinear3": (None, lc["k2_outdim"])}
        for lin, (out_d, in_d) in exp.items():
            w = state.get(pre + lin + ".weight")
            b = state.get(pre + lin + ".bias")
            if w is None:
                problems.append(f"missing {pre + lin}.weight")
                continue
            if out_d is not None and w.shape[0] != out_d:
                problems.append(f"{pre + lin}.weight out {w.shape[0]} != config {out_d}")
            if in_d is not None and w.shape[1] != in_d:
                problems.append(f"{pre + lin}.weight in {w.shape[1]} != config {in_d}")
            if b is not None and b.shape[0] != w.shape[0]:
                problems.append(f"{pre + lin}.bias shape {tuple(b.shape)} != out {w.shape[0]}")
    rep["structure_problems"] = problems
    rep["layer_dims"] = layers
    return rep, state, cfg


def check_predictor_report(rep, num_layers=32, require_bias=True):
    errs = list(rep["structure_problems"])
    exp_tensors = 12 * num_layers if require_bias else 6 * num_layers
    if rep["tensor_count"] != exp_tensors:
        errs.append(f"tensor_count {rep['tensor_count']} != expected {exp_tensors}")
    if require_bias and rep["bias_tensors"] != 6 * num_layers:
        errs.append(f"bias_tensors {rep['bias_tensors']} != expected {6 * num_layers}")
    if rep["num_layers_in_config"] != num_layers:
        errs.append(f"pruned_config has {rep['num_layers_in_config']} layers, model has {num_layers}")
    pin, pin_file = pinned("predictor", "llama2-7b-released")
    rep["pin_file"] = pin_file
    if pin:
        for k in ("predictor_pth_sha256", "pruned_config_sha256", "tensor_count", "parameter_count"):
            if pin.get(k) is not None and pin[k] != rep[k]:
                errs.append(f"{k} = {rep[k]} differs from pinned {pin[k]} ({pin_file})")
        rep["pin_verified"] = not errs
    else:
        rep["pin_verified"] = None
    if errs:
        raise CheckpointError("released predictor failed verification:\n  - " + "\n  - ".join(errs))
    return rep


def load_predictor_strict(model, pred_dir, num_layers=32):
    """Copy the released predictor into an (un-wrapped) Jenga LlamaForCausalLM, strictly."""
    import torch
    rep, state, _ = inspect_predictor(pred_dir, num_layers)
    check_predictor_report(rep, num_layers)
    own = model.state_dict()
    model_pred = {k for k in own if ".predictor." in k}
    unknown = [k for k in state if k not in own]
    uncovered = sorted(model_pred - set(state))
    shape_bad = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if unknown or uncovered or shape_bad:
        raise CheckpointError(f"predictor/model key mismatch: unknown={unknown[:5]} ({len(unknown)}), "
                              f"uncovered={uncovered[:5]} ({len(uncovered)}), shape={shape_bad[:5]}")
    with torch.no_grad():
        for k, v in state.items():
            own[k].copy_(v)

    mism = [k for k, v in state.items() if not torch.equal(own[k].cpu(), v.to(own[k].dtype))]
    if mism:
        raise CheckpointError(f"predictor copy verification failed for {len(mism)} tensors, e.g. {mism[:3]}")
    rep["loaded_tensors"] = len(state)
    rep["model_predictor_tensors"] = len(model_pred)
    rep["model_dtype"] = str(next(iter(own[k] for k in model_pred)).dtype)
    rep["loaded_param_count"] = int(sum(own[k].numel() for k in model_pred))
    return rep


def freeze_and_hash_predictor(model):
    """requires_grad=False on all predictor params (they are already frozen after get_peft_model);
    returns the hash of the in-model predictor state, re-checked after training."""
    named = {}
    for n, p in model.named_parameters():
        if ".predictor." in n:
            p.requires_grad_(False)
            named[n] = p
    trainable = [n for n, p in model.named_parameters() if ".predictor." in n and p.requires_grad]
    if trainable:
        raise CheckpointError(f"predictor parameters are trainable: {trainable[:3]}")
    return sha256_state({k: v.detach() for k, v in named.items()}), len(named)


def predictor_state_hash(model):
    return sha256_state({n: p.detach() for n, p in model.named_parameters() if ".predictor." in n})





def _adapter_tensors(adapter_dir):
    st = os.path.join(adapter_dir, "adapter_model.safetensors")
    bn = os.path.join(adapter_dir, "adapter_model.bin")
    if os.path.exists(st):
        from safetensors.torch import load_file
        return load_file(st), st
    if os.path.exists(bn):
        return _torch_load(bn), bn
    raise CheckpointError(f"no adapter_model.safetensors / adapter_model.bin in {adapter_dir}")


def inspect_adapter(adapter_dir):
    tensors, wfile = _adapter_tensors(adapter_dir)
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        acfg = json.load(f)
    files = {}
    for fn in sorted(os.listdir(adapter_dir)):
        p = os.path.join(adapter_dir, fn)
        if os.path.isfile(p):
            files[fn] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    lora_keys = [k for k in tensors if "lora_" in k]
    other_keys = [k for k in tensors if "lora_" not in k]
    rep = {
        "adapter_dir": os.path.realpath(adapter_dir),
        "weights_file": os.path.basename(wfile),
        "files": files,
        "tensor_count": len(tensors),
        "lora_tensor_count": len(lora_keys),
        "non_lora_tensors": other_keys,
        "parameter_count": int(sum(v.numel() for v in tensors.values())),
        "lora_parameter_count": int(sum(tensors[k].numel() for k in lora_keys)),
        "r": acfg.get("r"), "lora_alpha": acfg.get("lora_alpha"), "lora_dropout": acfg.get("lora_dropout"),
        "target_modules": sorted(acfg.get("target_modules") or []),
        "modules_to_save": acfg.get("modules_to_save"),
        "base_model_name_or_path": acfg.get("base_model_name_or_path"),
        "peft_type": acfg.get("peft_type"),
        "state_sha256": sha256_state(tensors),
        "extra_files_not_loaded_by_peft": [f for f in files if f.endswith((".bin", ".pt", ".pth", ".safetensors"))
                                           and not f.startswith("adapter_model")],
    }
    return rep, tensors


def verify_adapter_loaded(peft_model, adapter_dir, adapter_name="default", expected_targets=None, num_layers=32):
    """After PeftModel.from_pretrained: every tensor in the adapter file must be present in the model with the
    same values (dtype-cast), and every LoRA parameter of the model must come from the file."""
    import torch
    rep, tensors = inspect_adapter(adapter_dir)
    params = dict(peft_model.named_parameters())
    missing, mismatched = [], []
    used = set()
    for k, v in tensors.items():
        cands = [k.replace(".lora_A.weight", f".lora_A.{adapter_name}.weight")
                  .replace(".lora_B.weight", f".lora_B.{adapter_name}.weight"),
                 k.replace(".weight", f".{adapter_name}.weight"), k]
        hit = next((c for c in cands if c in params), None)
        if hit is None:

            hit = next((n for n in params if n.endswith(k.split("base_model.model.", 1)[-1])), None)
        if hit is None:
            missing.append(k)
            continue
        used.add(hit)
        if not torch.equal(params[hit].detach().cpu(), v.to(params[hit].dtype)):
            mismatched.append(k)
    model_lora = {n for n in params if "lora_" in n}
    uncovered = sorted(model_lora - used)
    exp_lora = 2 * len(expected_targets or rep["target_modules"]) * num_layers
    errs = []
    if missing:
        errs.append(f"{len(missing)} adapter tensors not found in model, e.g. {missing[:3]}")
    if mismatched:
        errs.append(f"{len(mismatched)} adapter tensors differ after loading, e.g. {mismatched[:3]}")
    if uncovered:
        errs.append(f"{len(uncovered)} LoRA parameters of the model were not loaded from the file, e.g. {uncovered[:3]}")
    if rep["lora_tensor_count"] != exp_lora:
        errs.append(f"lora_tensor_count {rep['lora_tensor_count']} != expected {exp_lora}")
    if expected_targets and sorted(expected_targets) != rep["target_modules"]:
        errs.append(f"target_modules {rep['target_modules']} != expected {sorted(expected_targets)}")
    if errs:
        raise CheckpointError(f"adapter {adapter_dir} failed verification:\n  - " + "\n  - ".join(errs))
    rep["verified_loaded"] = True
    pin, _ = pinned("adapter", os.path.realpath(adapter_dir))
    if pin and pin.get("state_sha256") and pin["state_sha256"] != rep["state_sha256"]:
        raise CheckpointError(f"adapter {adapter_dir} state hash differs from pinned value")
    rep["pin_verified"] = (pin is not None) or None
    return rep
