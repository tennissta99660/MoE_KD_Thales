"""
Teacher 1 (PrimeVul — Vulnerability Detection) Training Script — Colab Compatible
Trains a Qwen3-4B LoRA adapter on the colin/PrimeVul dataset to classify C/C++
functions as vulnerable or benign.

Dataset: colin/PrimeVul  (pre-split: primevul_train.jsonl / primevul_valid.jsonl)
Train:   ~20k  (5,000 vulnerable + 15,000 benign  → 3:1 ratio)
Val:     ~2k   (500 vulnerable + 1,500 benign from official valid split)

Usage (Colab):
    !pip install torch transformers peft datasets accelerate
    !python scripts/colab_train_teacher_primevul.py
"""

import os
import torch
import random
import argparse
from collections import Counter
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model

try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
        print("Mounted Google Drive.")
except ImportError:
    pass


# ============================================================
# CONFIG
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Teacher 1 (PrimeVul) LoRA adapter for binary vulnerability classification."
    )
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--dataset_name", type=str, default="colin/PrimeVul")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/content/drive/MyDrive/Thales_internship/teacher_primevul_adapter",
    )
    parser.add_argument("--num_vuln_train", type=int, default=2500, help="Vulnerable examples in train")
    parser.add_argument("--num_benign_train", type=int, default=7500, help="Benign examples in train (3:1)")
    parser.add_argument("--num_vuln_val", type=int, default=250, help="Vulnerable examples in val")
    parser.add_argument("--num_benign_val", type=int, default=750, help="Benign examples in val")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    return parser.parse_args()


# ============================================================
# STRATIFIED SAMPLER
# ============================================================
def stratified_sample(dataset, num_vuln: int, num_benign: int, seed: int = 42):
    """Split dataset into vulnerable/benign pools and sample the requested counts."""
    vuln_indices = []
    benign_indices = []
    for i, ex in enumerate(dataset):
        # PrimeVul uses 'target' field: 1 = vulnerable, 0 = benign
        label = int(ex.get("target", ex.get("label", 0)))
        if label == 1:
            vuln_indices.append(i)
        else:
            benign_indices.append(i)

    rng = random.Random(seed)
    rng.shuffle(vuln_indices)
    rng.shuffle(benign_indices)

    selected_vuln = vuln_indices[: min(num_vuln, len(vuln_indices))]
    selected_benign = benign_indices[: min(num_benign, len(benign_indices))]

    print(f"  Pool: {len(vuln_indices)} vulnerable, {len(benign_indices)} benign")
    print(f"  Sampled: {len(selected_vuln)} vulnerable, {len(selected_benign)} benign")

    all_selected = selected_vuln + selected_benign
    rng.shuffle(all_selected)
    return dataset.select(all_selected)


# ============================================================
# MAIN
# ============================================================
def main():
    args = parse_args()
    print("=" * 70)
    print(" Training Teacher 1: PrimeVul — Vulnerability Detection")
    print(f" Base Model     : {args.base_model}")
    print(f" Dataset        : {args.dataset_name}")
    print(f" Output Adapter : {args.output_dir}")
    print(f" Train target   : {args.num_vuln_train} vuln + {args.num_benign_train} benign")
    print(f" Val target     : {args.num_vuln_val} vuln + {args.num_benign_val} benign")
    print("=" * 70)

    # 1. LOAD DATASET (pre-split JSONL files)
    print("\nLoading PrimeVul dataset splits...")
    train_split = load_dataset(args.dataset_name, split="train")
    valid_split = load_dataset(args.dataset_name, split="validation")
    print(f"  Raw train: {len(train_split)} | Raw valid: {len(valid_split)}")

    # 2. STRATIFIED SAMPLING
    print("\nStratified sampling — train:")
    train_dataset = stratified_sample(
        train_split, args.num_vuln_train, args.num_benign_train, seed=42
    )
    print("Stratified sampling — val:")
    val_dataset = stratified_sample(
        valid_split, args.num_vuln_val, args.num_benign_val, seed=43
    )

    # 3. TOKENIZATION
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_and_tokenize(example):
        """Convert a PrimeVul row into a chat-format training example."""
        func_code = example.get("func", example.get("code", ""))
        label = int(example.get("target", example.get("label", 0)))
        label_str = "vulnerable" if label == 1 else "benign"

        sys_msg = (
            "You are a code security auditor. Analyze the provided C/C++ function "
            "and classify it as either 'vulnerable' or 'benign'. Provide a brief "
            "rationale for your classification."
        )
        usr_msg = (
            f"Classify the following function as vulnerable or benign:\n\n"
            f"```c\n{func_code}\n```"
        )
        ast_msg = (
            f"Classification: **{label_str}**\n\n"
            f"This function is classified as {label_str} based on analysis of its "
            f"control flow, memory handling, and input validation patterns."
        )

        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg},
            {"role": "assistant", "content": ast_msg},
        ]

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        tokenized = tokenizer(
            text, truncation=True, max_length=args.max_seq_len, padding=False
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    print("\nTokenizing train split...")
    tok_train = train_dataset.map(
        format_and_tokenize, remove_columns=train_dataset.column_names
    )
    tok_train = tok_train.filter(lambda x: len(x["input_ids"]) > 10)

    print("Tokenizing val split...")
    tok_val = val_dataset.map(
        format_and_tokenize, remove_columns=val_dataset.column_names
    )
    tok_val = tok_val.filter(lambda x: len(x["input_ids"]) > 10)
    print(f"  Tokenized train: {len(tok_train)} | Tokenized val: {len(tok_val)}")

    # 4. LOAD MODEL & LoRA
    print(f"\nLoading base model: {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "gate_proj", "v_proj", "down_proj", "o_proj",
            "k_proj", "q_proj", "up_proj",
        ],
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. TRAIN
    training_args = TrainingArguments(
        output_dir="/content/teacher_primevul_checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        report_to="none",
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)

    trainer = Trainer(
        model=model,
        train_dataset=tok_train,
        eval_dataset=tok_val,
        args=training_args,
        data_collator=data_collator,
    )

    print("\nCommencing Teacher 1 (PrimeVul) fine-tuning...")
    trainer.train()

    # 6. SAVE
    print(f"\nSaving Teacher 1 adapter to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ Teacher 1 (PrimeVul) saved to {args.output_dir}")


if __name__ == "__main__":
    main()
