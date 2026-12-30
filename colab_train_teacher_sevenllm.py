"""
Teacher 2 (SEvenLLM-Instruct — CTI Extraction & Generation) Training Script — Colab Compatible
Trains a Qwen3-4B LoRA adapter on the SEvenLLM/SEvenLLM-Instruct dataset for
cyber-threat-intelligence instruction-following across 28 task types.

Dataset: SEvenLLM/SEvenLLM-Instruct (~91k instruction pairs, bilingual)
Train:   ~15k–18k, stratified ~550–650 per task, English subset only
Val:     ~2k    (~70 per task, same stratification)

Usage (Colab):
    !pip install torch transformers peft datasets accelerate
    !python scripts/colab_train_teacher_sevenllm.py
"""

import os
import torch
import random
import argparse
from collections import defaultdict, Counter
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
        description="Train Teacher 2 (SEvenLLM) LoRA adapter for CTI extraction/generation."
    )
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--dataset_name", type=str, default="Multilingual-Multimodal-NLP/SEVENLLM-Dataset")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/content/drive/MyDrive/Thales_internship/teacher_sevenllm_adapter",
    )
    parser.add_argument("--max_per_task_train", type=int, default=300,
                        help="Cap per task type in train split")
    parser.add_argument("--max_per_task_val", type=int, default=35,
                        help="Cap per task type in val split")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    return parser.parse_args()


def load_sevenllm_dataset_robust(dataset_name: str = "Multilingual-Multimodal-NLP/SEVENLLM-Dataset", split: str = "train"):
    """Loads SEvenLLM dataset, bypassing PyArrow schema mismatch crashes on heterogeneous outputs."""
    import json
    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    repo_id = "Multilingual-Multimodal-NLP/SEVENLLM-Dataset"
    filename = "train.jsonl" if split.lower().startswith("train") else "test.jsonl"

    local_path = None
    local_candidates = [
        filename,
        f"/content/{filename}",
        f"/content/drive/MyDrive/Thales_internship/{filename}",
        os.path.join(dataset_name, filename) if os.path.isdir(dataset_name) else None,
    ]
    for cand in local_candidates:
        if cand and os.path.isfile(cand):
            local_path = cand
            print(f"  [SEvenLLM Loader] Found local copy at '{local_path}'")
            break

    if local_path is None:
        print(f"  [SEvenLLM Loader] Locating/downloading '{filename}' from HF Hub ({repo_id})...")
        try:
            local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
            print(f"  [SEvenLLM Loader] Ready at '{local_path}'")
        except Exception as e:
            print(f"  [SEvenLLM Loader] Notice: hf_hub_download returned ({e}), falling back to direct load...")
            try:
                return load_dataset(repo_id, split=split)
            except Exception:
                raise RuntimeError(f"Unable to download or load '{filename}' from '{repo_id}'.")

    print(f"  [SEvenLLM Loader] Streaming and sanitizing records from '{local_path}'...")
    records = []
    with open(local_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                cat = str(item.get("category", item.get("task", item.get("task_type", ""))))
                instr = str(item.get("instruction", ""))
                inp = str(item.get("input", ""))
                tht = str(item.get("thought", ""))
                out = item.get("output", item.get("response", ""))
                if not isinstance(out, str):
                    out = json.dumps(out, ensure_ascii=False)
                else:
                    out = str(out)

                records.append({
                    "category": cat,
                    "instruction": instr,
                    "input": inp,
                    "thought": tht,
                    "output": out,
                })
            except Exception:
                continue

    print(f"  [SEvenLLM Loader] Successfully loaded {len(records)} clean records.")
    return Dataset.from_list(records)


# ============================================================
# LANGUAGE FILTER & TASK-STRATIFIED SAMPLER
# ============================================================
def is_english(text: str) -> bool:
    """Heuristic: consider a sample English if >70% of chars are ASCII printable."""
    if not text:
        return False
    ascii_count = sum(1 for c in text if ord(c) < 128)
    return (ascii_count / len(text)) > 0.70


def detect_task_type(example: dict) -> str:
    """Extract or infer the task type from the example metadata or instruction text."""
    task = example.get("category", example.get("task", example.get("task_type", "")))
    if task:
        return str(task).strip()
    instruction = example.get("instruction", example.get("input", ""))[:200].lower()
    if "extract" in instruction:
        return "extraction"
    if "classify" in instruction or "categorize" in instruction:
        return "classification"
    if "summarize" in instruction or "summary" in instruction:
        return "summarization"
    if "generate" in instruction:
        return "generation"
    return "general"


def stratified_sample_by_task(dataset, max_per_task: int, seed: int = 42):
    """Stratified sampling: up to max_per_task examples per detected task type, English only."""
    rng = random.Random(seed)

    task_buckets = defaultdict(list)
    for i, ex in enumerate(dataset):
        instruction = ex.get("instruction", "")
        input_text = ex.get("input", "")
        response = ex.get("output", ex.get("response", ""))
        full_prompt = f"{instruction}\n\n{input_text}".strip() if input_text else instruction
        if not is_english(full_prompt) or not is_english(response):
            continue
        task = detect_task_type(ex)
        task_buckets[task].append(i)

    selected = []
    for task, indices in sorted(task_buckets.items()):
        rng.shuffle(indices)
        picked = indices[:max_per_task]
        selected.extend(picked)
        if len(picked) > 0:
            print(f"  Task '{task}': {len(picked)}/{len(indices)} sampled")

    rng.shuffle(selected)
    print(f"  Total selected: {len(selected)} across {len(task_buckets)} task types")
    return dataset.select(selected)


# ============================================================
# MAIN
# ============================================================
def main():
    args = parse_args()
    print("=" * 70)
    print(" Training Teacher 2: SEvenLLM — CTI Extraction & Generation")
    print(f" Base Model     : {args.base_model}")
    print(f" Dataset        : {args.dataset_name}")
    print(f" Output Adapter : {args.output_dir}")
    print(f" Train cap/task : {args.max_per_task_train}")
    print(f" Val cap/task   : {args.max_per_task_val}")
    print("=" * 70)

    # 1. LOAD DATASET
    print("\nLoading SEvenLLM dataset...")
    dataset = load_sevenllm_dataset_robust(args.dataset_name, split="train")
    print(f"  Raw total: {len(dataset)}")

    # 2. TRAIN / VAL SPLIT (80/20 before stratification, then stratify each)
    dataset = dataset.shuffle(seed=42)
    split_point = int(len(dataset) * 0.85)
    train_pool = dataset.select(range(split_point))
    val_pool = dataset.select(range(split_point, len(dataset)))

    print("\nStratified sampling — train:")
    train_dataset = stratified_sample_by_task(train_pool, args.max_per_task_train, seed=42)

    print("\nStratified sampling — val:")
    val_dataset = stratified_sample_by_task(val_pool, args.max_per_task_val, seed=43)

    # 3. TOKENIZATION
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_and_tokenize(example):
        """Convert a SEvenLLM instruction pair into a chat-format training example."""
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        user_prompt = f"{instruction}\n\nContext:\n{input_text}".strip() if input_text else instruction
        response = example.get("output", example.get("response", ""))

        sys_msg = (
            "You are a cyber threat intelligence analyst. Follow the user's "
            "instruction precisely. Extract, classify, or generate structured "
            "outputs from the provided cybersecurity text."
        )

        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": response},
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
        output_dir="/content/teacher_sevenllm_checkpoints",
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

    print("\nCommencing Teacher 2 (SEvenLLM) fine-tuning...")
    trainer.train()

    # 6. SAVE
    print(f"\nSaving Teacher 2 adapter to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ Teacher 2 (SEvenLLM) saved to {args.output_dir}")


if __name__ == "__main__":
    main()
