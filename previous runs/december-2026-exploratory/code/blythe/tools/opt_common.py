import os

import torch
from transformers import AutoTokenizer

from jenga.utils.config_utils import get_opt_baseline, get_opt_qk
from jenga.utils.others import smart_tokenizer_and_embedding_resize

BEGIN_TOKEN, END_TOKEN = "<<BEGIN>>", "<<END>>"
DEFAULT_PAD_TOKEN, DEFAULT_EOS_TOKEN = "[PAD]", "</s>"
DEFAULT_BOS_TOKEN, DEFAULT_UNK_TOKEN = "<s>", "<unk>"


def build_opt(model_path, method, model_max_length, flash_attention=True,
              pool_size=64, thresh=0.4, mlp_cut=0.5, dtype=torch.bfloat16,
              predictor_path=None):
    """predictor_path (NOVELTY, idea 5): folder with predictor.pth + pruned_config.pth made by
    src/experiment/ablation/predictor/opt_rp.py. None = random predictor (original repo behaviour)."""
    if method == "jenga":
        from jenga.models.modeling_opt import OPTForCausalLM, OPTLearnedPositionalEmbedding
        config = get_opt_qk(model_name=model_path, flash_attention=flash_attention,
                            pool_size=pool_size, thresh=thresh, mlp_cut=mlp_cut)
    elif method == "lora":
        from jenga.models.modeling_opt_base import OPTForCausalLM, OPTLearnedPositionalEmbedding
        config = get_opt_baseline(model_name=model_path, flash_attention=flash_attention)
    else:
        raise ValueError(f"unknown method {method!r} (use 'jenga' or 'lora')")

    if predictor_path:
        if method != "jenga":
            raise ValueError("predictor_path only makes sense with method='jenga'")


        pruned_cfg = torch.load(os.path.join(predictor_path, "pruned_config.pth"))
        config.predictor_layers = pruned_cfg["layers"]

    model = OPTForCausalLM.from_pretrained(model_path, torch_dtype=dtype, config=config)

    if predictor_path:

        state = torch.load(os.path.join(predictor_path, "predictor.pth"), map_location="cpu")
        own = model.state_dict()
        loaded, skipped = 0, []
        for k, v in state.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                loaded += 1
            else:
                skipped.append(k)
        print(f"[predictor] loaded {loaded} tensors from {predictor_path}; skipped {len(skipped)}")
        if skipped:
            print("[predictor] first skipped keys:", skipped[:5])
        if loaded == 0:
            raise RuntimeError("no predictor weights were loaded - check predictor_path")


    max_positions = model_max_length - 2
    original_num_embeddings = model.model.decoder.embed_positions.num_embeddings - 2
    original = model.model.decoder.embed_positions.weight.data
    assert (max_positions + 2) % original_num_embeddings == 0, \
        "sequence length must be a multiple of 2048 for OPT"
    repeats = (max_positions + 2) // original_num_embeddings
    stretched = torch.cat([original[:-2] * i for i in range(1, repeats + 1)] + [original[-2:]], dim=0)
    model.model.decoder.embed_positions = OPTLearnedPositionalEmbedding(
        max_positions + 2, model.model.decoder.embed_positions.embedding_dim)
    model.model.decoder.embed_positions.weight.data = stretched.to(dtype)


    tokenizer = AutoTokenizer.from_pretrained(model_path, model_max_length=model_max_length,
                                              padding_side="right", use_fast=True)
    special = {}
    if tokenizer.pad_token is None: special["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None: special["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None: special["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None: special["unk_token"] = DEFAULT_UNK_TOKEN
    if tokenizer.cls_token is None: special["cls_token"] = BEGIN_TOKEN
    if tokenizer.sep_token is None: special["sep_token"] = END_TOKEN
    special["additional_special_tokens"] = ["[INST]", "[/INST]"]
    smart_tokenizer_and_embedding_resize(special_tokens_dict=special, tokenizer=tokenizer, model=model)
    return model, tokenizer
