"""
Teacher 3 (UNSW-NB15 — Network Traffic Classification) Training Script — Colab Compatible
Trains a Qwen3-4B LoRA adapter on the UNSW-NB15 dataset to classify network
flow records into 10 attack categories.

Dataset: rdpahalern/UNSW-NB15 (or local CSV from the official UNSW release)
Train:   ~15k–18k, stratified: keep all rare classes (Worms ~130, Shellcode ~1,133),
         cap big classes (Normal, Generic, Exploits, Fuzzers) at ~2,500–3,000 each
Val:     ~3k, same stratification, ≥100 per class
Serialization: Key-value pairs on separate lines (not inline commas, not JSON)

Usage (Colab):
    !pip install torch transformers peft datasets accelerate
    !python scripts/colab_train_teacher_unsw.py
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
# UNSW-NB15 FEATURE SCHEMA
# ============================================================
# Key features to include in the text serialization.
# We select the most informative features and skip redundant IDs/timestamps.
UNSW_FEATURES = [
    "proto",         # Protocol (TCP, UDP, etc.)
    "service",       # Network service (http, ftp, dns, -, etc.)
    "state",         # Connection state (FIN, CON, etc.)
    "dur",           # Duration of the connection
    "sbytes",        # Source to destination bytes
    "dbytes",        # Destination to source bytes
    "sttl",          # Source to destination TTL
    "dttl",          # Destination to source TTL
    "sloss",         # Source packets retransmitted or dropped
    "dloss",         # Destination packets retransmitted or dropped
    "spkts",         # Source to destination packet count
    "dpkts",         # Destination to source packet count
    "swin",          # Source TCP window size
    "dwin",          # Destination TCP window size
    "stcpb",         # Source TCP base sequence number
    "dtcpb",         # Destination TCP base sequence number
    "smeansz",       # Mean of packet size from source
    "dmeansz",       # Mean of packet size from destination
    "sjit",          # Source jitter
    "djit",          # Destination jitter
    "sinpkt",        # Source inter-packet arrival time
    "dinpkt",        # Destination inter-packet arrival time
    "tcprtt",        # TCP round-trip time
    "synack",        # Time between SYN and SYN-ACK
    "ackdat",        # Time between SYN-ACK and ACK
    "ct_srv_src",    # Count of connections from same service and source
    "ct_srv_dst",    # Count of connections from same service and destination
    "ct_dst_ltm",    # Count of connections to same destination in last 100
    "ct_src_ltm",    # Count of connections from same source in last 100
    "is_ftp_login",  # FTP session with login
    "ct_ftp_cmd",    # Count of FTP commands in session
    "is_sm_ips_ports",  # If source and destination IPs and ports are same
]

# The label column and its 10 categories
LABEL_COLUMN = "attack_cat"
UNSW_CATEGORIES = [
    "Normal", "Fuzzers", "Analysis", "Backdoor", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms",
]

# Per-class caps for stratified training
TRAIN_CLASS_CAPS = {
    "Normal": 1500,
    "Generic": 1500,
    "Exploits": 1500,
    "Fuzzers": 1250,
    "DoS": 1250,
    "Reconnaissance": 1250,
    "Analysis": 1250,
    "Backdoor": 1250,
    "Shellcode": 750,
    "Worms": 250,
}

VAL_CLASS_CAPS = {
    "Normal": 250,
    "Generic": 250,
    "Exploits": 250,
    "Fuzzers": 200,
    "DoS": 200,
    "Reconnaissance": 200,
    "Analysis": 100,
    "Backdoor": 100,
    "Shellcode": 75,
    "Worms": 65,
}


# ============================================================
# CONFIG
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Teacher 3 (UNSW-NB15) LoRA adapter for network traffic classification."
    )
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--dataset_name", type=str, default="lacg030175/UNSW-NB15")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/content/drive/MyDrive/Thales_internship/teacher_unsw_adapter",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    return parser.parse_args()


# ============================================================
# DATASET LOADING WITH AUTO-FALLBACK
# ============================================================
def load_unsw_dataset_robust(dataset_name: str, split: str = "train"):
    """Loads UNSW-NB15 handling typos and config aliases gracefully."""
    # Auto-correct typo from rdpahalern -> lacg030175
    if "rdpahal" in dataset_name.lower():
        print(f"  [Auto-Fix] Translating '{dataset_name}' -> 'lacg030175/UNSW-NB15'")
        dataset_name = "lacg030175/UNSW-NB15"

    attempts = [
        (dataset_name, "standard"),
        (dataset_name, "temporal"),
        (dataset_name, None),
        ("lacg030175/UNSW-NB15", "standard"),
        ("lacg030175/UNSW-NB15", None),
        ("wwydmanski/UNSW-NB15", None),
    ]

    for d_name, cfg in attempts:
        try:
            if cfg:
                ds = load_dataset(d_name, cfg, split=split)
            else:
                ds = load_dataset(d_name, split=split)
            print(f"  [Loaded] Successfully loaded '{d_name}' (config={cfg}, split={split}, rows={len(ds)})")
            return ds
        except Exception:
            continue

    raise RuntimeError(
        f"Unable to load UNSW-NB15 dataset from '{dataset_name}'. "
        f"Please check your internet connection or use 'lacg030175/UNSW-NB15'."
    )


# ============================================================
# SERIALIZATION: TABULAR → TEXT (key-value pairs on separate lines)
# ============================================================
def serialize_flow_record(example: dict) -> str:
    """Convert a tabular flow record into a text representation.
    
    Uses key-value pairs on separate lines, e.g.:
        proto: tcp
        service: http
        state: FIN
        dur: 0.121478
        ...
    """
    lines = []
    for feat in UNSW_FEATURES:
        val = example.get(feat, "")
        if val is None or val == "":
            for k in example.keys():
                if k.lower() == feat.lower() or k.lower() == feat.replace("meansz", "mean").lower():
                    val = example[k]
                    break
        if val is None or val == "":
            val = "N/A"
        lines.append(f"{feat}: {val}")
    return "\n".join(lines)


def canonical_unsw_category(raw_val: str) -> str:
    """Canonicalize attack category names, preventing DoS/Dos and casing mismatch."""
    raw = str(raw_val).strip()
    raw_lower = raw.lower()
    if raw_lower in ("", "0", "none", "normal"):
        return "Normal"
    if "fuzzer" in raw_lower:
        return "Fuzzers"
    if "analys" in raw_lower:
        return "Analysis"
    if "backdoor" in raw_lower:
        return "Backdoor"
    if "dos" in raw_lower:
        return "DoS"
    if "exploit" in raw_lower:
        return "Exploits"
    if "generic" in raw_lower:
        return "Generic"
    if "recon" in raw_lower:
        return "Reconnaissance"
    if "shellcode" in raw_lower:
        return "Shellcode"
    if "worm" in raw_lower:
        return "Worms"
    for cat in UNSW_CATEGORIES:
        if cat.lower() == raw_lower:
            return cat
    return raw.title()


# ============================================================
# STRATIFIED SAMPLER
# ============================================================
def stratified_sample(dataset, class_caps: dict, seed: int = 42):
    """Sample up to class_caps[label] examples per attack category."""
    rng = random.Random(seed)
    buckets = defaultdict(list)

    for i, ex in enumerate(dataset):
        label = canonical_unsw_category(ex.get(LABEL_COLUMN, ex.get("Label", "")))
        if label in class_caps:
            buckets[label].append(i)

    selected = []
    for cat in UNSW_CATEGORIES:
        indices = buckets.get(cat, [])
        rng.shuffle(indices)
        cap = class_caps.get(cat, len(indices))
        picked = indices[:cap]
        selected.extend(picked)
        print(f"  {cat:20s}: {len(picked):5d} / {len(indices):5d} (cap={cap})")

    rng.shuffle(selected)
    print(f"  Total selected: {len(selected)}")
    return dataset.select(selected)


# ============================================================
# MAIN
# ============================================================
def main():
    args = parse_args()
    print("=" * 70)
    print(" Training Teacher 3: UNSW-NB15 — Network Traffic Classification")
    print(f" Base Model     : {args.base_model}")
    print(f" Dataset        : {args.dataset_name}")
    print(f" Output Adapter : {args.output_dir}")
    print("=" * 70)

    # 1. LOAD DATASET
    print("\nLoading UNSW-NB15 dataset...")
    full_dataset = load_unsw_dataset_robust(args.dataset_name, split="train")

    print(f"  Raw total: {len(full_dataset)}")

    # Print class distribution
    label_counts = Counter()
    for ex in full_dataset:
        label = canonical_unsw_category(ex.get(LABEL_COLUMN, ex.get("Label", "")))
        label_counts[label] += 1
    print("  Class distribution:")
    for cat, count in label_counts.most_common():
        print(f"    {cat}: {count}")

    # 2. SPLIT INTO TRAIN / VAL POOLS (stratify after split)
    full_dataset = full_dataset.shuffle(seed=42)
    split_point = int(len(full_dataset) * 0.80)
    train_pool = full_dataset.select(range(split_point))
    val_pool = full_dataset.select(range(split_point, len(full_dataset)))

    print("\nStratified sampling — train:")
    train_dataset = stratified_sample(train_pool, TRAIN_CLASS_CAPS, seed=42)

    print("\nStratified sampling — val:")
    val_dataset = stratified_sample(val_pool, VAL_CLASS_CAPS, seed=43)

    # 3. TOKENIZATION
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_and_tokenize(example):
        """Convert a UNSW-NB15 flow record into a chat-format training example."""
        flow_text = serialize_flow_record(example)
        label = canonical_unsw_category(example.get(LABEL_COLUMN, example.get("Label", "")))

        sys_msg = (
            "You are a network intrusion detection analyst. Analyze the provided "
            "network flow record and classify it into one of these categories: "
            "Normal, Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic, "
            "Reconnaissance, Shellcode, or Worms."
        )
        usr_msg = (
            f"Classify the following network flow record:\n\n{flow_text}"
        )
        ast_msg = (
            f"Classification: **{label}**\n\n"
            f"This network flow is classified as {label} based on the observed "
            f"protocol behavior, packet characteristics, and connection patterns."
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
        output_dir="/content/teacher_unsw_checkpoints",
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

    print("\nCommencing Teacher 3 (UNSW-NB15) fine-tuning...")
    trainer.train()

    # 6. SAVE
    print(f"\nSaving Teacher 3 adapter to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ Teacher 3 (UNSW-NB15) saved to {args.output_dir}")


if __name__ == "__main__":
    main()
