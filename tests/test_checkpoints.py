import os

import pytest
import torch
import torch.nn as nn

from conftest import needs_jenga

L = 3


def _fake_release(tmp, with_bias=True, layers=L):
    from jenga.models.predictor import PrunableAttnPredictorInfer
    cfg, state = {"layers": []}, {}
    torch.manual_seed(0)
    for i in range(layers):
        lc = {"q1_outdim": 4 + i, "q2_outdim": 64, "k1_outdim": 3, "k2_outdim": 32}
        cfg["layers"].append(lc)
        p = PrunableAttnPredictorInfer(dim=128, hidden_dim=512, **lc)
        for k, v in p.state_dict().items():
            if with_bias or not k.endswith("bias"):
                state[f"model.layers.{i}.self_attn.predictor.{k}"] = v.clone().to(torch.bfloat16)
    os.makedirs(tmp, exist_ok=True)
    torch.save(state, os.path.join(tmp, "predictor.pth"))
    torch.save(cfg, os.path.join(tmp, "pruned_config.pth"))
    return cfg, state


class _Attn(nn.Module):
    def __init__(self, lc):
        super().__init__()
        from jenga.models.predictor import PrunableAttnPredictorInfer
        self.predictor = PrunableAttnPredictorInfer(dim=128, hidden_dim=512, **lc)


class _Layer(nn.Module):
    def __init__(self, lc):
        super().__init__()
        self.self_attn = _Attn(lc)


class _Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer(lc) for lc in cfg["layers"]])


@needs_jenga
def test_strict_load_ok(tmp_path):
    from jrepro.checkpoints import load_predictor_strict
    cfg, state = _fake_release(str(tmp_path / "p"))
    m = _Model(cfg).to(torch.bfloat16)
    rep = load_predictor_strict(m, str(tmp_path / "p"), num_layers=L)
    assert rep["tensor_count"] == 12 * L and rep["bias_tensors"] == 6 * L and rep["loaded_tensors"] == 12 * L
    assert len(rep["predictor_pth_sha256"]) == 64 and rep["parameter_count"] == sum(v.numel() for v in state.values())
    k = "model.layers.1.self_attn.predictor.qlinear1.bias"
    assert torch.equal(m.state_dict()[k], state[k])


@needs_jenga
def test_missing_biases_fail(tmp_path):
    from jrepro.checkpoints import CheckpointError, load_predictor_strict
    cfg, _ = _fake_release(str(tmp_path / "p"), with_bias=False)
    with pytest.raises(CheckpointError, match="bias"):
        load_predictor_strict(_Model(cfg), str(tmp_path / "p"), num_layers=L)


@needs_jenga
def test_shape_and_key_mismatch_fail(tmp_path):
    from jrepro.checkpoints import CheckpointError, load_predictor_strict
    cfg, state = _fake_release(str(tmp_path / "p"))
    other = {"layers": [dict(lc, q2_outdim=lc["q2_outdim"] + 1) for lc in cfg["layers"]]}
    with pytest.raises(CheckpointError):
        load_predictor_strict(_Model(other), str(tmp_path / "p"), num_layers=L)
    with pytest.raises(CheckpointError):
        load_predictor_strict(_Model({"layers": cfg["layers"] + cfg["layers"][:1]}), str(tmp_path / "p"), num_layers=L)


@needs_jenga
def test_pin_mismatch_fails(tmp_path, monkeypatch):
    import json
    from jrepro.checkpoints import CheckpointError, load_predictor_strict
    cfg, _ = _fake_release(str(tmp_path / "p"))
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({"predictor": {"llama2-7b-released": {"predictor_pth_sha256": "0" * 64}}}))
    monkeypatch.setenv("JREPRO_PIN_FILE", str(pin))
    with pytest.raises(CheckpointError, match="pinned"):
        load_predictor_strict(_Model(cfg), str(tmp_path / "p"), num_layers=L)


def test_adapter_verification(tmp_path):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from jrepro.checkpoints import CheckpointError, verify_adapter_loaded
    cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      vocab_size=50, max_position_embeddings=64)
    torch.manual_seed(0)
    base = LlamaForCausalLM(cfg)
    lc = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0)
    pm = get_peft_model(base, lc)
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            p.data.normal_()
    pm.save_pretrained(str(tmp_path / "ad"))
    torch.manual_seed(1)
    fresh = PeftModel.from_pretrained(LlamaForCausalLM(cfg), str(tmp_path / "ad"))
    rep = verify_adapter_loaded(fresh, str(tmp_path / "ad"), expected_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                                num_layers=2)
    assert rep["lora_tensor_count"] == 16 and rep["verified_loaded"]
    with pytest.raises(CheckpointError):
        verify_adapter_loaded(fresh, str(tmp_path / "ad"), expected_targets=["q_proj", "v_proj"], num_layers=2)
    with torch.no_grad():
        next(p for n, p in fresh.named_parameters() if "lora_B" in n).add_(1.0)
    with pytest.raises(CheckpointError, match="differ"):
        verify_adapter_loaded(fresh, str(tmp_path / "ad"), num_layers=2)
