"""BF16 LoRA training with response-only loss and validation-selected checkpoint."""
import argparse
import json
import os
import platform
import time
from pathlib import Path
from dataclasses import dataclass

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import transformers
import peft
import accelerate
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, TrainerCallback, set_seed
from peft import LoraConfig, get_peft_model
from common import read_jsonl, prompt_text, answer_text, write_json


@dataclass
class Collator:
    tokenizer: object

    def __call__(self, rows):
        size = ((max(len(r["input_ids"]) for r in rows) + 7) // 8) * 8
        return {key: torch.tensor([r[key] + [pad] * (size-len(r[key])) for r in rows])
                for key, pad in [("input_ids", self.tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100)]}


class Events(TrainerCallback):
    def __init__(self, path):
        self.path = Path(path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "step": state.global_step, **(logs or {})}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lora-alpha", type=int)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not 0 <= args.dropout < 1 or args.rank < 1:
        raise ValueError("LoRA rank must be positive; dropout must be in [0, 1)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    lengths = {}

    def dataset(split):
        records = read_jsonl(Path(args.data) / (split + ".jsonl"))
        if args.max_steps > 0:
            records = records[:32]
        rows, sizes = [], []
        for r in records:
            prompt = prompt_text(tokenizer, r)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            response = tokenizer.encode(answer_text(r) + tokenizer.eos_token, add_special_tokens=False)
            full = ids + response
            if len(full) > args.max_length:
                raise ValueError("Truncation forbidden: " + r["id"] + " " + str(len(full)))
            rows.append({"input_ids": full, "attention_mask": [1]*len(full), "labels": [-100]*len(ids)+response})
            sizes.append(len(full))
        lengths[split] = {"n": len(rows), "min": min(sizes), "max": max(sizes), "mean": sum(sizes)/len(sizes)}
        return Dataset.from_list(rows)

    train, dev = dataset("train"), dataset("dev")
    write_json(out / "token_lengths.json", lengths)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    model.config.use_cache = False
    config = LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=args.lora_alpha or args.rank*2, lora_dropout=args.dropout,
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], bias="none")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    trainable_parameters, total_parameters = model.get_nb_trainable_parameters()
    training = TrainingArguments(output_dir=str(out), num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=True, tf32=True,
        optim="adamw_torch", lr_scheduler_type="cosine", warmup_ratio=0.08, weight_decay=0.01,
        max_grad_norm=1.0, logging_steps=5 if args.max_steps < 0 else 1, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=3, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", seed=args.seed, data_seed=args.seed, dataloader_num_workers=2, dataloader_pin_memory=True,
        remove_unused_columns=False, save_safetensors=True, disable_tqdm=True)
    trainer = Trainer(model=model, args=training, train_dataset=train, eval_dataset=dev,
                      data_collator=Collator(tokenizer), callbacks=[Events(out / "events.jsonl")])
    started = time.time()
    initial = trainer.evaluate()
    write_json(out / "initial_validation.json", initial)
    result = trainer.train()
    final = trainer.evaluate()
    adapter = out / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(adapter)
    trainer.save_state()
    write_json(out / "summary.json", {"args": vars(args), "training": result.metrics, "initial_validation": initial,
        "selected_validation": final, "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric, "elapsed_seconds": time.time()-started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated()/1024**3,
        "trainable_parameters": trainable_parameters, "total_parameters": total_parameters,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                        "peft": peft.__version__, "accelerate": accelerate.__version__, "gpu": torch.cuda.get_device_name(0)}})
    print("TRAINING_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
