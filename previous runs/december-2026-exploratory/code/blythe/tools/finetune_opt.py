import json
import os
import time
from dataclasses import dataclass, field
from functools import partial

import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForLanguageModeling, Trainer, TrainerCallback

from jenga.utils.others import seed_everything
from opt_common import build_opt


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="checkpoints/opt-1.3b")
    method: str = field(default="jenga", metadata={"help": "jenga or lora"})
    n_train_docs: int = field(default=5000, metadata={"help": "RedPajama documents to use"})
    predictor_path: str = field(default="", metadata={"help": "trained OPT predictor folder (idea 5); empty = random predictor"})


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    optim: str = field(default="adamw_torch")
    flash_attention: bool = field(default=True)
    pool_size: int = field(default=64)
    thresh: float = field(default=0.4)
    mlp_cut: float = field(default=0.5)
    model_max_length: int = field(default=4096)


def tokenize_fn(tokenizer, example):

    L = tokenizer.model_max_length
    out = tokenizer(tokenizer.eos_token.join(example["text"]), truncation=False,
                    return_tensors="pt", pad_to_multiple_of=L, padding=True)
    return {"input_ids": out["input_ids"].view(-1, L)}


class StepTimer(TrainerCallback):
    """Records wall-clock time of each optimisation step."""
    def __init__(self): self.times, self._t = [], None
    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize(); self._t = time.time()
    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize(); self.times.append(time.time() - self._t)


def main():
    parser = transformers.HfArgumentParser((ModelArguments, TrainingArguments))
    margs, targs = parser.parse_args_into_dataclasses()
    seed_everything(42)

    model, tokenizer = build_opt(margs.model_name_or_path, margs.method, targs.model_max_length,
                                 flash_attention=targs.flash_attention, pool_size=targs.pool_size,
                                 thresh=targs.thresh, mlp_cut=targs.mlp_cut,
                                 predictor_path=margs.predictor_path or None)

    ds = load_dataset("./dataset/RedPajama-Data-1T-Sample", trust_remote_code=True)["train"]
    ds = ds.select(range(min(margs.n_train_docs, len(ds))))
    ds = ds.map(partial(tokenize_fn, tokenizer), batched=True, num_proc=4,
                remove_columns=ds.column_names)
    print(f"training chunks of {targs.model_max_length} tokens: {len(ds)}  (steps requested: {targs.max_steps})")

    lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
                             lora_dropout=0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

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
        "method": margs.method,
        "predictor_path": margs.predictor_path or "random",
        "seq_len": targs.model_max_length,
        "steps": len(timer.times),
        "final_train_loss": result.training_loss,
        "last_logged_loss": next((h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h), None),
        "mean_step_time_s": sum(steady) / len(steady),
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(targs.output_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
