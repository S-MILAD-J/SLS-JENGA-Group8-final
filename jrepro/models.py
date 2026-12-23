import math
import os

import torch

from .checkpoints import freeze_and_hash_predictor, load_predictor_strict
from .hashing import sha256_state

BEGIN_TOKEN, END_TOKEN = "<<BEGIN>>", "<<END>>"
DEFAULT_PAD_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_UNK_TOKEN = "[PAD]", "</s>", "<s>", "<unk>"
LLAMA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
OPT_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]
METHODS = ("lora", "longlora", "jenga")


def set_RoPE(config, model_max_length):
    """Verbatim logic of the authors' set_RoPE."""
    orig_rope_scaling = getattr(config, "rope_scaling", None)
    if orig_rope_scaling is None:
        orig_rope_scaling = {"factor": 1}
    orig_rope_scaling_factor = orig_rope_scaling["factor"] if "factor" in orig_rope_scaling.keys() else 1
    orig_ctx_len = getattr(config, "max_position_embeddings", None)
    if orig_ctx_len:
        orig_ctx_len *= orig_rope_scaling_factor
        if model_max_length > orig_ctx_len:
            scaling_factor = float(math.ceil(model_max_length / orig_ctx_len))
            config.rope_scaling = {"type": "linear", "factor": scaling_factor}
    return config


def load_tokenizer(model_path, seq_len):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, model_max_length=seq_len, padding_size="right", use_fast=True)


def add_authors_special_tokens(tokenizer, model):
    from jenga.utils.others import smart_tokenizer_and_embedding_resize
    special = {}
    if tokenizer.pad_token is None:
        special["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None:
        special["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None:
        special["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None:
        special["unk_token"] = DEFAULT_UNK_TOKEN
    if tokenizer.cls_token is None:
        special["cls_token"] = BEGIN_TOKEN
    if tokenizer.sep_token is None:
        special["sep_token"] = END_TOKEN
    special["additional_special_tokens"] = ["[INST]", "[/INST]"]
    n_new = smart_tokenizer_and_embedding_resize(special_tokens_dict=special, tokenizer=tokenizer, model=model)
    return {"special_tokens_added": special, "num_new_tokens": n_new, "vocab_size_after": len(tokenizer)}


def apply_lora(model, targets, lora_seed):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=targets, lora_dropout=0, bias="none", task_type="CAUSAL_LM")
    torch.manual_seed(lora_seed)
    torch.cuda.manual_seed_all(lora_seed)
    model = get_peft_model(model, cfg)
    lora = {n: p for n, p in model.named_parameters() if "lora_" in n}
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"lora_init_sha256": sha256_state({k: v.detach() for k, v in lora.items()}),
                   "lora_tensors": len(lora), "trainable_params": int(trainable),
                   "lora_config": {"r": 8, "lora_alpha": 16, "lora_dropout": 0, "bias": "none",
                                   "target_modules": targets}}


def build_llama(method, model_path, seq_len, predictor_dir=None, jenga_mlp_mode="memory-script",
                sparse=0.4, pool_size=64, block_ratio=0.25, seed=42, lora_seed=None, with_lora=True,
                dtype=torch.bfloat16):
    from jenga.utils.others import seed_everything
    from jenga.utils import config_utils as cu
    info = {"model_family": "llama", "method": method, "model_path": os.path.realpath(model_path),
            "seq_len": seq_len, "dtype": str(dtype), "attn_implementation": "flash_attention_2"}
    seed_everything(seed)
    if method == "lora":
        from jenga.models.modeling_llama_base import LlamaForCausalLM
        config = cu.get_llama_baseline(model_name=model_path, flash_attention=True)
    elif method == "longlora":
        from jenga.models.modeling_llama_llora import LlamaForCausalLM
        config = cu.get_llama_llora(model_name=model_path, flash_attention=True, block_ratio=block_ratio)
        info["block_ratio"] = block_ratio
    elif method == "jenga":
        from jenga.models.modeling_llama import LlamaForCausalLM
        if not predictor_dir:
            raise ValueError("jenga needs predictor_dir (the authors' released predictor)")
        config = cu.get_llama_qk(model_name=model_path, flash_attention=True, pool_size=pool_size, thresh=sparse)
        cfg = torch.load(os.path.join(predictor_dir, "pruned_config.pth"), map_location="cpu", weights_only=False)
        config.predictor_layers = cfg["layers"]
        if jenga_mlp_mode == "time-script":
            config.time = True
        elif jenga_mlp_mode != "memory-script":
            raise ValueError(jenga_mlp_mode)
        info.update(sparse=sparse, pool_size=pool_size, jenga_mlp_mode=jenga_mlp_mode,
                    mlp_prune_ratio=None if jenga_mlp_mode == "time-script" else 0.8)
    else:
        raise ValueError(method)

    config = set_RoPE(config, seq_len)
    info["rope_scaling"] = getattr(config, "rope_scaling", None)
    model = LlamaForCausalLM.from_pretrained(model_path, torch_dtype=dtype, config=config)
    if method == "jenga":
        info["predictor"] = load_predictor_strict(model, predictor_dir, num_layers=config.num_hidden_layers)
    tok = load_tokenizer(model_path, seq_len)
    info["tokenizer"] = add_authors_special_tokens(tok, model)
    if with_lora:
        model, linfo = apply_lora(model, LLAMA_TARGETS, seed if lora_seed is None else lora_seed)
        info.update(linfo)
        if method == "jenga":
            h, n = freeze_and_hash_predictor(model)
            info["predictor_in_model_sha256"], info["predictor_in_model_tensors"] = h, n
    return model, tok, info


def extend_opt_positions(model, seq_len):
    from jenga.models.modeling_opt_base import OPTLearnedPositionalEmbedding
    max_positions = seq_len - 2
    original_num_embeddings = model.model.decoder.embed_positions.num_embeddings - 2
    original = model.model.decoder.embed_positions.weight.data
    assert (max_positions + 2) % original_num_embeddings == 0
    dup = torch.cat([original[:-2] * i for i in range(1, (max_positions + 2) // original_num_embeddings + 1)]
                    + [original[-2:]], dim=0)
    model.model.decoder.embed_positions = OPTLearnedPositionalEmbedding(max_positions + 2,
                                                                        model.model.decoder.embed_positions.embedding_dim)
    model.model.decoder.embed_positions.weight.data = dup
    return {"opt_position_table": [int(original.shape[0]), int(dup.shape[0])]}


def build_opt(method, model_path, seq_len, sparse=0.4, block_ratio=0.25, seed=42, lora_seed=None,
              allow_random_opt_predictor=False, dtype=torch.bfloat16):
    from jenga.utils.others import seed_everything
    from jenga.utils import config_utils as cu
    info = {"model_family": "opt", "method": method, "model_path": os.path.realpath(model_path),
            "seq_len": seq_len, "dtype": str(dtype), "attn_implementation": "flash_attention_2"}
    seed_everything(seed)
    if method == "lora":
        from jenga.models.modeling_opt_base import OPTForCausalLM
        config = cu.get_opt_baseline(model_name=model_path, flash_attention=True)
    elif method == "longlora":
        from jenga.models.modeling_opt_llora import OPTForCausalLM
        config = cu.get_opt_llora(model_name=model_path, flash_attention=True, block_ratio=block_ratio)
        info["block_ratio"] = block_ratio
    elif method == "jenga":
        if not allow_random_opt_predictor:
            raise ValueError("The authors' OPT Jenga scripts use a RANDOMLY INITIALISED predictor (no trained OPT "
                             "predictor is released). Pass allow_random_opt_predictor=True to reproduce that "
                             "behaviour explicitly; it is then recorded as predictor='upstream-random-init'.")
        from jenga.models.modeling_opt import OPTForCausalLM
        config = cu.get_opt_qk(model_name=model_path, flash_attention=True, pool_size=64, thresh=sparse, mlp_cut=0.5)
        info.update(sparse=sparse, predictor={"kind": "upstream-random-init",
                                              "note": "modeling_opt.py builds PrunableAttnPredictorInfer; weights come "
                                                      "from OPT _init_weights (normal, std=init_std) after "
                                                      f"seed_everything({seed}); identical to the authors' scripts"})
    else:
        raise ValueError(method)
    model = OPTForCausalLM.from_pretrained(model_path, torch_dtype=dtype, config=config)
    info.update(extend_opt_positions(model, seq_len))
    if method == "jenga":
        info["predictor"]["random_predictor_sha256"] = sha256_state(
            {n: p.detach() for n, p in model.named_parameters() if ".predictor." in n})
    tok = load_tokenizer(model_path, seq_len)
    info["tokenizer"] = add_authors_special_tokens(tok, model)
    model, linfo = apply_lora(model, OPT_TARGETS, seed if lora_seed is None else lora_seed)
    info.update(linfo)
    if method == "jenga":
        h, n = freeze_and_hash_predictor(model)
        info["predictor_in_model_sha256"], info["predictor_in_model_tensors"] = h, n
    return model, tok, info


def build(model_family, method, model_path, seq_len, **kw):
    if model_family == "llama":
        kw.pop("allow_random_opt_predictor", None)
        return build_llama(method, model_path, seq_len, **kw)
    if model_family == "opt":
        for k in ("predictor_dir", "jenga_mlp_mode", "pool_size", "with_lora"):
            kw.pop(k, None)
        return build_opt(method, model_path, seq_len, **kw)
    raise ValueError(model_family)
