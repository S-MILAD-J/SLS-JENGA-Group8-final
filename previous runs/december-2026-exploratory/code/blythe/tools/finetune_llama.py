import json
import math
import os
import time
from dataclasses import dataclass, field
from functools import partial

import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainerCallback

from jenga.models.modeling_llama import LlamaForCausalLM
from jenga.novelty import get_mode
from jenga.utils.config_utils import get_llama_qk
from jenga.utils.others import seed_everything, smart_tokenizer_and_embedding_resize

BEGIN_TOKEN, END_TOKEN = "<<BEGIN>>", "<<END>>"
DEFAULT_PAD_TOKEN, DEFAULT_EOS_TOKEN = "[PAD]", "</s>"
DEFAULT_BOS_TOKEN, DEFAULT_UNK_TOKEN = "<s>", "<unk>"


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="checkpoints/llama2")
    predictor_path: str = field(default="checkpoints/predictor")
    n_train_docs: int = field(default=5000)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    optim: str = field(default="adamw_torch")
    flash_attention: bool = field(default=True)
    pool_size: int = field(default=64)
    thresh: float = field(default=0.4)
    model_max_length: int = field(default=8192)


def set_RoPE(config, model_max_length):
    scaling = getattr(config, "rope_scaling", None) or {"factor": 1}
    factor = scaling.get("factor", 1)
    orig = getattr(config, "max_position_embeddings", None)
    if orig and model_max_length > orig * factor:
        config.rope_scaling = {"type": "linear", "factor": float(math.ceil(model_max_length / (orig * factor)))}
    return config


def tokenize_fn(tokenizer, example):
    L = tokenizer.model_max_length
    out = tokenizer(tokenizer.eos_token.join(example["text"]), truncation=False,
                    return_tensors="pt", pad_to_multiple_of=L, padding=True)
    return {"input_ids": out["input_ids"].view(-1, L)}


class StepTimer(TrainerCallback):
    def __init__(self): self.times, self._t = [], None
    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize(); self._t = time.time()
    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize(); self.times.append(time.time() - self._t)


def main():
    margs, targs = transformers.HfArgumentParser((ModelArguments, TrainingArguments)).parse_args_into_dataclasses()
    seed_everything(targs.seed)
    print(f"JENGA_MODE={get_mode()}  JENGA_SPARSE={os.environ.get('JENGA_SPARSE', '-')}  seed={targs.seed}  JENGA_PRED={os.environ.get('JENGA_PRED', 'base')}  predictor={margs.predictor_path}")

    config = get_llama_qk(model_name=margs.model_name_or_path, flash_attention=targs.flash_attention,
                          pool_size=targs.pool_size, thresh=targs.thresh)
    config = set_RoPE(config, targs.model_max_length)
    pruned = torch.load(os.path.join(margs.predictor_path, "pruned_config.pth"))
    config.predictor_layers = pruned["layers"]
    model = LlamaForCausalLM.from_pretrained(margs.model_name_or_path, torch_dtype=torch.bfloat16, config=config)
    pth = os.path.join(margs.predictor_path, "predictor.pth")
    state = torch.load(pth, map_location="cpu")
    own = model.state_dict()
    loaded, skipped = 0, []
    for k, v in state.items():
        if k in own and own[k].shape == v.shape:
            own[k].copy_(v); loaded += 1
        else:
            skipped.append(k)
    print(f"[predictor] loaded {loaded} of {len(state)} tensors")
    if loaded == 0:
        raise RuntimeError("no predictor weights loaded - wrong predictor_path or JENGA_PRED?")

    saved_m = sum(v.numel() for v in state.values()) / 1e6
    model_m = sum(t.numel() for n, t in model.named_parameters() if ".predictor." in n) / 1e6
    pred_info = {"predictor_path": os.path.realpath(margs.predictor_path),
                 "predictor_pth_mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(pth))),
                 "predictor_tensors_loaded": loaded, "predictor_tensors_in_file": len(state),
                 "predictor_saved_params_M": round(saved_m, 2), "predictor_params_in_model_M": round(model_m, 2)}
    print("[predictor-check] " + json.dumps(pred_info))
    if skipped:
        raise RuntimeError(f"predictor only partly loaded ({len(skipped)} tensors skipped, e.g. {skipped[:3]}) - "
                           "JENGA_PRED must be the variant the predictor was trained with")

    tokenizer = AutoTokenizer.from_pretrained(margs.model_name_or_path, model_max_length=targs.model_max_length,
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

    ds = load_dataset("./dataset/RedPajama-Data-1T-Sample", trust_remote_code=True)["train"]
    ds = ds.select(range(min(margs.n_train_docs, len(ds))))
    ds = ds.map(partial(tokenize_fn, tokenizer), batched=True, num_proc=4, remove_columns=ds.column_names)
    print(f"training chunks of {targs.model_max_length} tokens: {len(ds)}  (steps requested: {targs.max_steps})")

    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             lora_dropout=0, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    if targs.gradient_checkpointing:
        model.config.use_cache = False
        model.enable_input_require_grads()

    timer = StepTimer()
    trainer = Trainer(model=model, tokenizer=tokenizer, args=targs, train_dataset=ds,
                      data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
                      callbacks=[timer])
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    trainer.save_model()
    trainer.save_state()

    steady = timer.times[5:] or timer.times
    summary = {
        "jenga_mode": get_mode(), "jenga_pred": os.environ.get("JENGA_PRED", "base"),
        "jenga_sparse": os.environ.get("JENGA_SPARSE"), "seed": targs.seed,
        "seq_len": targs.model_max_length, "steps": len(timer.times),
        "final_train_loss": result.training_loss,
        "last_logged_loss": next((h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h), None),
        "mean_step_time_s": sum(steady) / len(steady),
        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "train_runtime_s": result.metrics.get("train_runtime"),
        **pred_info,
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(targs.output_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
