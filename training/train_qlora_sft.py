#!/usr/bin/env python3
"""
12 GB VRAM QLoRA SFT trainer for Seffle REPL trajectories (tuned for RTX 4080 Laptop 12 GB).

Trains ONLY on assistant turns (masked loss on system/user/tool tokens) from JSONL produced by:
    seffle export-sft --in training/runs/rollouts --out training/runs/sft.jsonl --only-passed

Recommended base model on 12 GB VRAM:
    Qwen/Qwen3-8B (4-bit NF4 QLoRA, bf16 compute, gradient checkpointing)
or for fastest bf16 LoRA iteration:
    Qwen/Qwen3-4B

Dependencies (install inside a WSL2 venv):
    pip install torch transformers datasets peft trl bitsandbytes accelerate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)


def tokenize_assistant_only(example: dict, tokenizer, max_seq_len: int) -> dict:
    """
    Apply the model's native chat template with `tools` and mask loss (-100) on every token
    except assistant turns (tool calls + final answers).
    """
    messages = example["messages"]
    tools = example.get("tools")

    full_ids = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
    )
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]

    labels = [-100] * len(full_ids)
    # Incrementally locate each assistant message span by comparing prefix token lengths.
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        prefix_ids = tokenizer.apply_chat_template(
            messages[:idx],
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
        )
        upto_ids = tokenizer.apply_chat_template(
            messages[: idx + 1],
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
        )
        start = min(len(prefix_ids), len(full_ids))
        end = min(len(upto_ids), len(full_ids))
        for pos in range(start, end):
            labels[pos] = full_ids[pos]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def pad_collate(batch: list[dict], pad_token_id: int) -> dict:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(x["attention_mask"] + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="SFT JSONL from `seffle export-sft`")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    ap.add_argument("--out", type=Path, default=Path("training/checkpoints/seffle-qwen3-8b-lora"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--merge-out", type=Path, default=None, help="Optional merged bf16 model dir (for GGUF/Ollama/vLLM)")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No training examples found in {args.data}")
    print(f"Loaded {len(rows)} SFT trajectories from {args.data}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized = [tokenize_assistant_only(r, tokenizer, args.max_seq_len) for r in rows]
    supervised_tokens = sum(sum(1 for t in x["labels"] if t != -100) for x in tokenized)
    print(f"Prepared {len(tokenized)} sequences ({supervised_tokens:,} supervised assistant tokens)")
    ds = Dataset.from_list(tokenized)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=1,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        data_collator=lambda b: pad_collate(b, tokenizer.pad_token_id),
    )
    trainer.train()

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"Saved LoRA adapter to {args.out}")

    if args.merge_out is not None:
        from peft import AutoPeftModelForCausalLM

        del trainer, model
        torch.cuda.empty_cache()
        print(f"Merging LoRA into CPU bf16 weights at {args.merge_out} ...")
        merged = AutoPeftModelForCausalLM.from_pretrained(
            args.out,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        ).merge_and_unload()
        args.merge_out.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.merge_out, safe_serialization=True)
        tokenizer.save_pretrained(args.merge_out)
        print(f"Saved merged model to {args.merge_out}")


if __name__ == "__main__":
    main()
