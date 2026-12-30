"""
Phase 0 Vetting Script — 3-Teacher Configuration
Evaluates each fine-tuned teacher on held-out data before proceeding to
logit caching and distillation.

Teachers:
  teacher_primevul  — Binary classification accuracy on held-out PrimeVul pairs
  teacher_sevenllm  — ROUGE-L + keyword recall on held-out CTI instruction pairs
  teacher_unsw      — Per-class accuracy + macro-F1 on held-out UNSW-NB15 flows

Usage (Colab):
    !python scripts/colab_phase0_vetting.py \\
        --teacher teacher_primevul \\
        --lora_path /path/to/teacher_primevul_adapter \\
        --num_examples 100
"""

import os
import re
import json
import random
import argparse
import torch
from collections import Counter, defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
from tqdm import tqdm

try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        drive.mount('/content/drive')
        print("Mounted Google Drive.")
except ImportError:
    pass


# ============================================================
# UNSW-NB15 feature schema (mirrors colab_train_teacher_unsw.py)
# ============================================================
UNSW_FEATURES = [
    "proto", "service", "state", "dur", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "spkts", "dpkts",
    "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz",
    "sjit", "djit", "sinpkt", "dinpkt", "tcprtt", "synack",
    "ackdat", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm",
    "ct_src_ltm", "is_ftp_login", "ct_ftp_cmd", "is_sm_ips_ports",
]

UNSW_CATEGORIES = [
    "Normal", "Fuzzers", "Analysis", "Backdoor", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms",
]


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


def extract_unsw_prediction(response: str) -> str:
    """Extract predicted category prioritizing explicit Classification header and attack terms."""
    # 1. Look for explicit header: Classification: **<Category>**
    match = re.search(r"classification:\s*\*{0,2}([A-Za-z0-9_-]+)\*{0,2}", response, re.IGNORECASE)
    if match:
        cat = canonical_unsw_category(match.group(1))
        if cat in UNSW_CATEGORIES:
            return cat

    # 2. Check first 200 chars for attack categories first (whole word match)
    first_chunk = response[:200]
    attack_cats = [c for c in UNSW_CATEGORIES if c != "Normal"]
    for cat in attack_cats:
        if re.search(rf"\b{re.escape(cat)}\b", first_chunk, re.IGNORECASE):
            return cat
    if re.search(r"\bnormal\b", first_chunk, re.IGNORECASE):
        return "Normal"

    # 3. Search whole text for attack categories first
    for cat in attack_cats:
        if re.search(rf"\b{re.escape(cat)}\b", response, re.IGNORECASE):
            return cat
    if re.search(r"\bnormal\b", response, re.IGNORECASE):
        return "Normal"

    return "Unknown"


def serialize_unsw_flow(example: dict) -> str:
    """Key-value pairs on separate lines with alias matching."""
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


def load_unsw_dataset_robust(dataset_name: str = "lacg030175/UNSW-NB15", split: str = "test"):
    """Robust loader for UNSW-NB15."""
    if "rdpahal" in dataset_name.lower():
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
                return load_dataset(d_name, cfg, split=split)
            else:
                return load_dataset(d_name, split=split)
        except Exception:
            continue
    raise RuntimeError(f"Unable to load UNSW-NB15 ({split}) from '{dataset_name}'.")


def load_sevenllm_dataset_robust(dataset_name: str = "Multilingual-Multimodal-NLP/SEVENLLM-Dataset", split: str = "train"):
    """Robust loader for SEvenLLM dataset bypassing PyArrow schema mismatch on heterogeneous outputs."""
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
def load_teacher(base_model_id: str, lora_path: str):
    print(f"Loading base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if os.path.exists(lora_path):
        print(f"Loading LoRA adapter from: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        print("Merging LoRA weights into base model...")
        model = model.merge_and_unload()
    else:
        print(f"WARNING: LoRA path {lora_path} not found. Running with BASE MODEL only.")

    model.eval()
    return model, tokenizer


# ============================================================
# ROUGE-L HELPER
# ============================================================
def lcs_length(x, y):
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if x[i-1] == y[j-1] else max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]


def rouge_l(prediction, reference):
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens) if pred_tokens else 0
    recall = lcs / len(ref_tokens) if ref_tokens else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ============================================================
# VETTING: PrimeVul (Binary Classification Accuracy)
# ============================================================
def vet_teacher_primevul(model, tokenizer, num_examples=100, output_file="vetting_primevul.json"):
    print("\n--- Vetting Teacher: PrimeVul (Vulnerability Detection) ---")
    print("Loading PrimeVul validation split...")

    dataset = load_dataset("colin/PrimeVul", split="validation")
    print(f"Total validation examples: {len(dataset)}")

    # Stratified sample: balance vulnerable and benign
    vuln_indices = [i for i, ex in enumerate(dataset) if int(ex.get("target", 0)) == 1]
    benign_indices = [i for i, ex in enumerate(dataset) if int(ex.get("target", 0)) == 0]

    rng = random.Random(42)
    rng.shuffle(vuln_indices)
    rng.shuffle(benign_indices)

    half = num_examples // 2
    selected = vuln_indices[:half] + benign_indices[:half]
    rng.shuffle(selected)

    test_set = dataset.select(selected)
    print(f"Using {len(test_set)} balanced examples for vetting.")

    correct = 0
    results = []

    for i, ex in enumerate(tqdm(test_set)):
        func_code = ex.get("func", ex.get("code", ""))
        label = int(ex.get("target", 0))
        actual = "vulnerable" if label == 1 else "benign"

        user_msg = f"Classify the following function as vulnerable or benign:\n\n```c\n{func_code}\n```"
        messages = [{"role": "user", "content": user_msg}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100, pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().lower()

        # Check if prediction contains the correct label
        predicted = "vulnerable" if "vulnerable" in response else ("benign" if "benign" in response else "unknown")
        is_correct = (predicted == actual)
        if is_correct:
            correct += 1

        results.append({
            "index": selected[i],
            "actual": actual,
            "predicted": predicted,
            "response": response[:200],
            "correct": is_correct,
        })

    accuracy = correct / len(test_set) if test_set else 0
    print(f"\nPrimeVul Vetting Results:")
    print(f"  Classification Accuracy: {accuracy:.2%} ({correct}/{len(test_set)})")

    summary = {
        "teacher": "teacher_primevul",
        "num_examples": len(test_set),
        "accuracy": round(accuracy, 4),
        "predictions": results
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Full results saved to: {output_file}")


# ============================================================
# VETTING: SEvenLLM (ROUGE-L + Keyword Recall)
# ============================================================
def vet_teacher_sevenllm(model, tokenizer, num_examples=100, output_file="vetting_sevenllm.json"):
    print("\n--- Vetting Teacher: SEvenLLM (CTI Extraction) ---")
    print("Loading SEvenLLM dataset...")

    dataset = load_sevenllm_dataset_robust("Multilingual-Multimodal-NLP/SEVENLLM-Dataset", split="train")
    print(f"Total examples: {len(dataset)}")

    # Use the last portion as held-out
    held_out_start = max(0, len(dataset) - 5000)
    held_out = dataset.select(range(held_out_start, len(dataset)))

    # Filter English only
    def is_english(text):
        if not text:
            return False
        ascii_count = sum(1 for c in text if ord(c) < 128)
        return (ascii_count / len(text)) > 0.70

    english_indices = [
        i for i, ex in enumerate(held_out)
        if is_english(f"{ex.get('instruction', '')} {ex.get('input', '')}") and is_english(ex.get("output", ""))
    ]

    rng = random.Random(42)
    rng.shuffle(english_indices)
    selected = english_indices[:num_examples]

    test_set = held_out.select(selected)
    print(f"Using {len(test_set)} English held-out examples for vetting.")

    cti_keywords = [
        "malware", "threat", "vulnerability", "exploit", "attack", "phishing",
        "IOC", "indicator", "CVE", "APT", "ransomware", "backdoor", "trojan",
        "C2", "command and control", "lateral movement", "reconnaissance",
    ]

    token_recalls = []
    cti_evaluated = 0
    cti_recalled = 0
    rouge_scores = []
    results = []

    for i, ex in enumerate(tqdm(test_set)):
        instruction = ex.get("instruction", "")
        input_text = ex.get("input", "")
        user_content = f"{instruction}\n\nContext:\n{input_text}".strip() if input_text else instruction
        ground_truth = ex.get("output", ex.get("response", ""))

        messages = [{"role": "user", "content": user_content}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=300, pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        # ROUGE-L
        rl = rouge_l(response, ground_truth)
        rouge_scores.append(rl)

        # Content word recall against ground truth
        gt_words = set(w.lower() for w in ground_truth.split() if len(w) > 3)
        pred_words = set(w.lower() for w in response.split())
        rec = len(gt_words & pred_words) / len(gt_words) if gt_words else 1.0
        token_recalls.append(rec)

        # CTI keyword recall (evaluated when ground truth contains CTI terms)
        gt_cti = [kw for kw in cti_keywords if kw.lower() in ground_truth.lower()]
        cti_hit = None
        if gt_cti:
            cti_evaluated += 1
            if any(kw.lower() in response.lower() for kw in gt_cti):
                cti_recalled += 1
                cti_hit = True
            else:
                cti_hit = False

        results.append({
            "index": selected[i],
            "instruction": instruction[:200],
            "ground_truth": ground_truth[:300],
            "prediction": response[:300],
            "rouge_l": round(rl, 4),
            "content_recall": round(rec, 4),
            "cti_keyword_hit": cti_hit,
        })

    avg_rouge = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0
    avg_recall = sum(token_recalls) / len(token_recalls) if token_recalls else 0
    cti_acc = (cti_recalled / cti_evaluated) if cti_evaluated > 0 else avg_recall

    print(f"\nSEvenLLM Vetting Results:")
    print(f"  Avg ROUGE-L       : {avg_rouge:.4f} ({avg_rouge*100:.1f}%)")
    print(f"  Content Recall    : {avg_recall:.2%}")
    if cti_evaluated > 0:
        print(f"  CTI Term Recall   : {cti_acc:.2%} ({cti_recalled}/{cti_evaluated})")

    summary = {
        "teacher": "teacher_sevenllm",
        "num_examples": len(test_set),
        "avg_rouge_l": round(avg_rouge, 4),
        "content_recall": round(avg_recall, 4),
        "cti_keyword_recall": round(cti_acc, 4),
        "predictions": results
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Full results saved to: {output_file}")


# ============================================================
# VETTING: UNSW-NB15 (Per-Class Accuracy + Macro-F1)
# ============================================================
def vet_teacher_unsw(model, tokenizer, num_examples=200, output_file="vetting_unsw.json"):
    print("\n--- Vetting Teacher: UNSW-NB15 (Network Traffic Classification) ---")
    print("Loading UNSW-NB15 dataset...")

    dataset = load_unsw_dataset_robust("lacg030175/UNSW-NB15", split="test")
    print(f"Total test examples: {len(dataset)}")

    # Stratified sample across categories
    rng = random.Random(42)
    buckets = defaultdict(list)
    for i, ex in enumerate(dataset):
        label = canonical_unsw_category(ex.get("attack_cat", ex.get("Label", "")))
        if label in UNSW_CATEGORIES:
            buckets[label].append(i)

    per_class = max(num_examples // len(UNSW_CATEGORIES), 10)
    selected = []
    for cat in UNSW_CATEGORIES:
        indices = buckets.get(cat, [])
        rng.shuffle(indices)
        picked = indices[:per_class]
        selected.extend(picked)
        print(f"  {cat}: {len(picked)} sampled")

    rng.shuffle(selected)
    test_set = dataset.select(selected)
    print(f"Using {len(test_set)} stratified examples for vetting.")

    # Track per-class predictions
    class_correct = Counter()
    class_total = Counter()
    results = []

    for i, ex in enumerate(tqdm(test_set)):
        flow_text = serialize_unsw_flow(ex)
        actual = canonical_unsw_category(ex.get("attack_cat", ex.get("Label", "")))

        sys_msg = (
            "You are a network intrusion detection analyst. Analyze the provided "
            "network flow record and classify it into one of these categories: "
            "Normal, Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic, "
            "Reconnaissance, Shellcode, or Worms."
        )
        user_msg = f"Classify the following network flow record:\n\n{flow_text}"
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100, pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        # Extract predicted category using canonical extractor
        predicted = extract_unsw_prediction(response)
        is_correct = (predicted.lower() == actual.lower())
        class_total[actual] += 1
        if is_correct:
            class_correct[actual] += 1

        results.append({
            "index": selected[i],
            "actual": actual,
            "predicted": predicted,
            "response": response[:200],
            "correct": is_correct,
        })

    # Compute per-class accuracy and macro-F1
    print(f"\nUNSW-NB15 Vetting Results:")
    per_class_acc = {}
    f1_scores = []
    for cat in UNSW_CATEGORIES:
        total = class_total.get(cat, 0)
        correct = class_correct.get(cat, 0)
        acc = correct / total if total > 0 else 0.0
        per_class_acc[cat] = acc
        # Simplified F1: treat each class as binary (correct vs not)
        precision = correct / max(sum(1 for r in results if r["predicted"] == cat), 1)
        recall = acc
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        print(f"  {cat:20s}: {acc:.2%} ({correct}/{total}) | F1={f1:.3f}")

    overall_acc = sum(class_correct.values()) / max(sum(class_total.values()), 1)
    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0

    print(f"\n  Overall Accuracy: {overall_acc:.2%}")
    print(f"  Macro-F1:         {macro_f1:.4f}")

    summary = {
        "teacher": "teacher_unsw",
        "num_examples": len(test_set),
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_accuracy": {k: round(v, 4) for k, v in per_class_acc.items()},
        "predictions": results
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Full results saved to: {output_file}")


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--teacher", type=str, required=True,
        choices=["teacher_primevul", "teacher_sevenllm", "teacher_unsw"],
        help="Which teacher to vet"
    )
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--lora_path", type=str, default=None, help="Path to LoRA weights")
    parser.add_argument("--num_examples", type=int, default=100, help="Number of held-out examples to evaluate")
    parser.add_argument("--output_file", type=str, default=None, help="Output JSON file path")
    args = parser.parse_args()

    # Auto-set default paths
    lora_path = args.lora_path
    if not lora_path:
        default_paths = {
            "teacher_primevul": "/content/drive/MyDrive/Thales_internship/teacher_primevul_adapter",
            "teacher_sevenllm": "/content/drive/MyDrive/Thales_internship/teacher_sevenllm_adapter",
            "teacher_unsw": "/content/drive/MyDrive/Thales_internship/teacher_unsw_adapter",
        }
        lora_path = default_paths.get(args.teacher, "")

    output_file = args.output_file or f"vetting_{args.teacher}.json"

    model, tokenizer = load_teacher(args.base_model, lora_path)

    if args.teacher == "teacher_primevul":
        vet_teacher_primevul(model, tokenizer, args.num_examples, output_file)
    elif args.teacher == "teacher_sevenllm":
        vet_teacher_sevenllm(model, tokenizer, args.num_examples, output_file)
    elif args.teacher == "teacher_unsw":
        vet_teacher_unsw(model, tokenizer, args.num_examples, output_file)


if __name__ == "__main__":
    main()
