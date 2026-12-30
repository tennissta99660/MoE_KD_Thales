"""
Universal Logit Caching Script — Colab Compatible
Caches top-k teacher logits as safetensors for downstream knowledge distillation.

Supports all three datasets:
  - PrimeVul  (colin/PrimeVul)         — code vulnerability classification
  - SEvenLLM  (SEvenLLM/SEvenLLM-Instruct) — CTI extraction/generation
  - UNSW-NB15 (rdpahalern/UNSW-NB15)   — network traffic classification

Usage (Colab):
    !python scripts/colab_cache_logits_universal.py \\
        --dataset_name "colin/PrimeVul" \\
        --base_model "Qwen/Qwen3-4B-Instruct-2507" \\
        --lora_path "/content/drive/MyDrive/Thales_internship/teacher_primevul_adapter" \\
        --output_dir "/content/drive/MyDrive/Thales_internship/cached_logits_primevul" \\
        --limit 500
"""

import os
import json
import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
from safetensors.torch import save_file
from tqdm import tqdm

try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        drive.mount('/content/drive')
        print("Mounted Google Drive.")
except ImportError:
    pass


# ============================================================
# UNSW-NB15 FEATURE SCHEMA (mirrors colab_train_teacher_unsw.py)
# ============================================================
UNSW_FEATURES = [
    "proto", "service", "state", "dur", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "spkts", "dpkts",
    "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz",
    "sjit", "djit", "sinpkt", "dinpkt", "tcprtt", "synack",
    "ackdat", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm",
    "ct_src_ltm", "is_ftp_login", "ct_ftp_cmd", "is_sm_ips_ports",
]


def serialize_unsw_flow(example: dict) -> str:
    """Serialize a UNSW-NB15 flow record as key-value pairs on separate lines with alias matching."""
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
    categories = ["Normal", "Fuzzers", "Analysis", "Backdoor", "DoS", "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"]
    for cat in categories:
        if cat.lower() == raw_lower:
            return cat
    return raw.title()


def load_sevenllm_dataset_robust(dataset_name: str = "Multilingual-Multimodal-NLP/SEVENLLM-Dataset", split: str = "train"):
    """Loads SEvenLLM dataset, bypassing PyArrow schema mismatch crashes on heterogeneous outputs."""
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
# MODEL LOADING
# ============================================================
def load_teacher(base_model_id: str, lora_path: str | None = None):
    print(f"Loading base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if lora_path and os.path.exists(lora_path):
        print(f"Loading LoRA adapter from: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        print("Merging LoRA weights into base model...")
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


# ============================================================
# DATASET-SPECIFIC FORMATTERS
# ============================================================
def get_formatted_text(example: dict, tokenizer, dataset_name: str) -> str:
    """Format a dataset row into a complete chat-template prompt for logit caching."""
    ds_lower = dataset_name.lower()

    # ---- PrimeVul: Code → binary vulnerability classification ----
    if "primevul" in ds_lower:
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
        text = (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{usr_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{ast_msg}<|im_end|>"
        )
        return text

    # ---- SEvenLLM: Instruction → structured CTI response ----
    if "sevenllm" in ds_lower:
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        user_prompt = f"{instruction}\n\nContext:\n{input_text}".strip() if input_text else instruction
        response = example.get("output", example.get("response", ""))
        if not isinstance(response, str):
            response = json.dumps(response, ensure_ascii=False)
        else:
            response = str(response)

        sys_msg = (
            "You are a cyber threat intelligence analyst. Follow the user's "
            "instruction precisely. Extract, classify, or generate structured "
            "outputs from the provided cybersecurity text."
        )
        text = (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{response}<|im_end|>"
        )
        return text

    # ---- UNSW-NB15: Tabular flow → categorical classification ----
    if "unsw" in ds_lower or "nb15" in ds_lower:
        flow_text = serialize_unsw_flow(example)
        label = canonical_unsw_category(example.get("attack_cat", example.get("Label", "")))

        sys_msg = (
            "You are a network intrusion detection analyst. Analyze the provided "
            "network flow record and classify it into one of these categories: "
            "Normal, Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic, "
            "Reconnaissance, Shellcode, or Worms."
        )
        usr_msg = f"Classify the following network flow record:\n\n{flow_text}"
        ast_msg = (
            f"Classification: **{label}**\n\n"
            f"This network flow is classified as {label} based on the observed "
            f"protocol behavior, packet characteristics, and connection patterns."
        )
        text = (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{usr_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{ast_msg}<|im_end|>"
        )
        return text

    # Fallback: try generic chat template
    if "messages" in example:
        return tokenizer.apply_chat_template(example["messages"], tokenize=False)

    return ""


# ============================================================
# LOGIT CACHING
# ============================================================
def cache_logits_universal(model, tokenizer, dataset_name: str, split: str,
                           output_dir: str, top_k: int = 50,
                           max_seq_len: int = 4096, pilot: bool = False,
                           limit: int = 500):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading dataset {dataset_name} ({split})...")
    if "unsw" in dataset_name.lower():
        if "rdpahal" in dataset_name.lower():
            dataset_name = "lacg030175/UNSW-NB15"
        try:
            dataset = load_dataset(dataset_name, "standard", split=split)
        except Exception:
            try:
                dataset = load_dataset(dataset_name, split=split)
            except Exception:
                dataset = load_dataset("lacg030175/UNSW-NB15", "standard", split=split)
    elif "sevenllm" in dataset_name.lower():
        dataset = load_sevenllm_dataset_robust(dataset_name, split=split)
    else:
        dataset = load_dataset(dataset_name, split=split)

    # Apply stratified limits (random shuffle with seed)
    dataset = dataset.shuffle(seed=42).select(range(min(len(dataset), limit)))

    if pilot:
        print("PILOT MODE: Limiting to 30 examples for performance profiling.")
        dataset = dataset.select(range(min(len(dataset), 30)))

    skipped = 0
    saved = 0
    total_tokens = 0
    start_time = time.time()

    for i, example in enumerate(tqdm(dataset, desc="Caching Logits")):
        file_path = os.path.join(output_dir, f"example_{i:06d}.safetensors")
        if os.path.exists(file_path):
            saved += 1
            continue

        text = get_formatted_text(example, tokenizer, dataset_name)
        if not text:
            skipped += 1
            continue

        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=max_seq_len).to(model.device)
        seq_len = inputs.input_ids.shape[1]

        if seq_len < 2:
            skipped += 1
            continue

        total_tokens += seq_len

        with torch.no_grad():
            outputs = model(**inputs)

        full_logits = outputs.logits.squeeze(0)
        top_k_values, top_k_indices = torch.topk(full_logits, k=top_k, dim=-1)

        tensors_to_save = {
            "logits": top_k_values.to(torch.bfloat16).cpu(),
            "indices": top_k_indices.to(torch.int32).cpu(),
            "input_ids": inputs.input_ids.squeeze(0).to(torch.int32).cpu(),
        }

        save_file(tensors_to_save, file_path)
        saved += 1

    end_time = time.time()
    duration = end_time - start_time

    print(f"\nDone! Saved: {saved}, Skipped: {skipped}")
    if pilot and duration > 0:
        tokens_per_sec = total_tokens / duration
        print(f"\n[PILOT RESULTS]")
        print(f"Total Tokens Processed: {total_tokens}")
        print(f"Time Elapsed: {duration:.2f} seconds")
        print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")

        estimated_full_tokens = (total_tokens / len(dataset)) * limit
        estimated_hours = (estimated_full_tokens / tokens_per_sec) / 3600
        print(f"Estimated time for full {limit}-example batch: {estimated_hours:.2f} GPU-hours")

    meta = {
        "dataset": dataset_name, "split": split,
        "top_k": top_k, "max_seq_len": max_seq_len, "num_examples": saved,
        "base_model": model.config._name_or_path
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True, help="HF Dataset name")
    parser.add_argument("--split", type=str, default="train", help="Dataset split")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--lora_path", type=str, default=None, help="Path to teacher adapter")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save safetensors")
    parser.add_argument("--pilot", action="store_true", help="Run 30 examples for performance profiling")
    parser.add_argument("--limit", type=int, default=500, help="Target N examples for caching")
    args = parser.parse_args()

    model, tokenizer = load_teacher(args.base_model, args.lora_path)
    cache_logits_universal(model, tokenizer, args.dataset_name, args.split,
                           args.output_dir, pilot=args.pilot, limit=args.limit)


if __name__ == "__main__":
    main()
