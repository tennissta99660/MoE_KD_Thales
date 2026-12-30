"""
3-Way MLP Router Training Script — Colab Compatible
Trains a lightweight MLP gating network that routes prompts to the correct
domain-specific LoRA expert based on mean-pooled hidden-state representations.

Experts:
  0 = expert_primevul   (Code vulnerability detection)
  1 = expert_sevenllm   (CTI extraction / generation)
  2 = expert_unsw       (Network traffic classification)

Usage (Colab):
    !python scripts/colab_train_router.py \\
        --t1_logits /path/to/cached_logits_primevul \\
        --t2_logits /path/to/cached_logits_sevenllm \\
        --t3_logits /path/to/cached_logits_unsw \\
        --output_dir /path/to/router_checkpoint
"""

import os
import glob
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file


class MoERouterMLP(nn.Module):
    """
    Lightweight 2-layer MLP gating network that maps pooled prompt representations
    to routing logits over the 3 specialist LoRA experts.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_experts: int = 3, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_experts)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# DOMAIN ANCHOR PROMPT BANKS
# ============================================================
# These establish clean, robust semantic boundaries for each expert domain.
# The router learns to separate these three structurally distinct input
# distributions during training.

VULN_DETECTION_ANCHOR_PROMPTS = [
    # Code vulnerability detection — C/C++ function classification
    "Classify the following function as vulnerable or benign:\n\n```c\nvoid process_input(char *buf) {\n    char local[64];\n    strcpy(local, buf);\n}\n```",
    "Analyze this C function for potential buffer overflow vulnerabilities and classify it as vulnerable or benign.",
    "Is this code vulnerable to a use-after-free bug?\n\n```c\nint *ptr = malloc(sizeof(int));\nfree(ptr);\n*ptr = 42;\n```",
    "Review this C++ function for integer overflow vulnerabilities and provide your classification.",
    "Classify whether this function has a format string vulnerability:\n\n```c\nvoid log_msg(char *user_input) {\n    printf(user_input);\n}\n```",
    "Does this function contain a null pointer dereference vulnerability? Classify as vulnerable or benign.",
    "Analyze this code snippet for SQL injection vulnerabilities in the embedded query construction.",
    "Check this C function for improper input validation that could lead to security issues.",
    "Is this memory allocation pattern vulnerable to a double-free condition?",
    "Classify this function: does it properly validate array bounds before accessing elements?",
    "Review this cryptographic implementation for potential timing side-channel vulnerabilities.",
    "Analyze whether this signal handler implementation contains race condition vulnerabilities.",
    "Does this function have a TOCTOU (time-of-check-to-time-of-use) vulnerability?",
    "Classify this socket handling code for potential denial-of-service vulnerabilities.",
    "Is this file I/O function vulnerable to path traversal attacks?",
]

CTI_EXTRACTION_ANCHOR_PROMPTS = [
    # CTI extraction & generation — structured prose analysis
    "Extract all indicators of compromise (IOCs) from the following threat report, including IP addresses, domains, file hashes, and email addresses.",
    "Classify the following cybersecurity incident description into the appropriate MITRE ATT&CK technique category.",
    "Summarize the key findings from this malware analysis report, focusing on the command-and-control infrastructure.",
    "Extract the threat actor profile from the following APT campaign report, including their TTPs and targeted sectors.",
    "Given the following vulnerability advisory, extract the affected software versions, CVE IDs, and remediation steps.",
    "Classify this phishing email text and identify the social engineering techniques being used.",
    "From the following dark web forum post, extract any mentioned exploit kits, malware families, and targeted platforms.",
    "Analyze this network intrusion report and generate a structured timeline of the attack chain.",
    "Extract all YARA rule indicators from the following malware behavioral analysis report.",
    "Classify the severity and impact of this security advisory based on the described vulnerability details.",
    "Generate a structured threat intelligence brief from the following raw security event logs.",
    "Identify the kill chain stages present in this advanced persistent threat campaign description.",
    "Extract and categorize all mentioned malware families and their relationships from this threat landscape report.",
    "Summarize the defensive recommendations from this incident response report into actionable items.",
    "Classify the following security alert as true positive, false positive, or requires investigation.",
]

NETWORK_IDS_ANCHOR_PROMPTS = [
    # Network traffic classification — tabular flow record analysis
    "Classify the following network flow record:\n\nproto: tcp\nservice: http\nstate: FIN\ndur: 0.121478\nsbytes: 4520\ndbytes: 12890",
    "Analyze this network connection and determine if it is Normal, DoS, Exploits, or Reconnaissance:\n\nproto: udp\nservice: dns\nstate: CON\ndur: 0.000319",
    "Based on the following packet statistics, classify this flow as one of the 10 UNSW-NB15 attack categories:\n\nspkts: 245\ndpkts: 312\nsbytes: 34201\ndbytes: 89432",
    "Classify this network flow record:\n\nproto: tcp\nservice: ftp\nstate: FIN\ndur: 12.453\nsbytes: 1024\ndbytes: 2048\nis_ftp_login: 1\nct_ftp_cmd: 8",
    "Determine if this network traffic pattern represents a Worms attack or normal traffic:\n\nproto: tcp\nservice: -\nstate: INT\nspkts: 1\ndpkts: 0\nsbytes: 54",
    "Classify this flow — is it Shellcode, Backdoor, or Generic?\n\nproto: tcp\nservice: -\nstate: FIN\ndur: 0.001\nsbytes: 278\ndbytes: 0\nsttl: 254\ndttl: 0",
    "Analyze the following network flow features and classify the traffic type:\n\nproto: icmp\nservice: -\nstate: ECO\ndur: 0.0\nsbytes: 42\ndbytes: 42",
    "This flow has unusual jitter patterns. Classify it:\n\nsjit: 0.0045\ndjit: 0.0\nsinpkt: 0.001\ndinpkt: 0.0\ntcprtt: 0.032",
    "Classify the attack category for this connection based on TCP window and sequence data:\n\nswin: 255\ndwin: 0\nstcpb: 3842901\ndtcpb: 0",
    "Is this a Fuzzers attack or Analysis probe?\n\nproto: tcp\nservice: http\nstate: FIN\nspkts: 500\ndpkts: 480\nct_srv_src: 45\nct_srv_dst: 12",
    "Classify this flow record as Normal traffic or an intrusion attempt:\n\nproto: tcp\nservice: smtp\nstate: FIN\ndur: 2.341\nsbytes: 8912\ndbytes: 1204",
    "Analyze these connection statistics for signs of reconnaissance scanning:\n\nct_dst_ltm: 100\nct_src_ltm: 1\nspkts: 1\ndpkts: 0\nsbytes: 40",
]


def extract_anchor_embeddings(model, tokenizer, texts: list[str], label: int, repeat: int = 5):
    """
    Extracts mean-pooled representations for domain anchor prompts.
    Duplicates anchors to give them strong structural weighting alongside dataset files.
    """
    device = next(model.parameters()).device
    embeddings = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            mask_expanded = inputs["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            embeddings.append(mean_pooled.cpu().float())

    single_tensor = torch.cat(embeddings, dim=0)
    repeated_tensor = single_tensor.repeat(repeat, 1)
    labels = torch.tensor([label] * repeated_tensor.shape[0], dtype=torch.long)
    return repeated_tensor, labels


def extract_prompt_embeddings(model, tokenizer, safetensor_dir: str, label: int, max_samples: int = None):
    """
    Extracts input_ids from cached safetensors, passes them through the frozen base model,
    and returns mean-pooled representation vectors along with their domain labels.
    """
    files = sorted(glob.glob(os.path.join(safetensor_dir, "*.safetensors")))
    if not files:
        # Check for nested directory
        nested = glob.glob(os.path.join(safetensor_dir, "**", "*.safetensors"), recursive=True)
        if nested:
            files = sorted(nested)
        else:
            raise FileNotFoundError(f"No safetensors found in {safetensor_dir}")

    if max_samples:
        files = files[:max_samples]

    print(f"[Embeddings] Processing {len(files)} files from {safetensor_dir} (Class {label})...")
    embeddings_list = []
    labels_list = []

    model.eval()
    device = next(model.parameters()).device

    # Batch extraction for fast processing
    batch_size = 16
    for i in range(0, len(files), batch_size):
        batch_files = files[i:i + batch_size]
        batch_input_ids = []

        for f in batch_files:
            try:
                t = load_file(f)
                ids = t["input_ids"].tolist()
                full_text = tokenizer.decode(ids, skip_special_tokens=False)

                # Extract STRICTLY the user query text (between <|im_start|>user and <|im_end|>)
                if "<|im_start|>user" in full_text:
                    user_part = full_text.split("<|im_start|>user")[1]
                    user_query = user_part.split("<|im_end|>")[0].strip()
                elif "<|im_end|>" in full_text:
                    user_query = full_text.split("<|im_end|>")[0].strip()
                else:
                    user_query = full_text[:512].strip()

                if not user_query:
                    continue

                prompt_ids = tokenizer.encode(user_query, add_special_tokens=False)[:512]
                batch_input_ids.append(prompt_ids)
            except Exception as e:
                print(f"[Warning] Failed reading {f}: {e}")

        if not batch_input_ids:
            continue

        # Pad batch
        padded = tokenizer.pad(
            [{"input_ids": ids} for ids in batch_input_ids],
            padding=True,
            return_tensors="pt"
        )
        input_ids = padded["input_ids"].to(device)
        attention_mask = padded["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            last_hidden = outputs.hidden_states[-1]
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask

            embeddings_list.append(mean_pooled.cpu().float())
            labels_list.extend([label] * len(batch_input_ids))

    all_embeddings = torch.cat(embeddings_list, dim=0)
    all_labels = torch.tensor(labels_list, dtype=torch.long)
    return all_embeddings, all_labels


def main():
    parser = argparse.ArgumentParser(description="Train a 3-Way MLP Router for Sequence-level MoE routing.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Student base model backbone")
    parser.add_argument("--t1_logits", type=str, required=True, help="Teacher 1 (PrimeVul) cached logits directory")
    parser.add_argument("--t2_logits", type=str, required=True, help="Teacher 2 (SEvenLLM) cached logits directory")
    parser.add_argument("--t3_logits", type=str, required=True, help="Teacher 3 (UNSW-NB15) cached logits directory")
    parser.add_argument("--output_dir", type=str, default="./router_checkpoint", help="Directory to save router weights and config")
    parser.add_argument("--hidden_dim", type=int, default=256, help="MLP hidden layer dimension")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for MLP training")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW")
    parser.add_argument("--max_samples_per_class", type=int, default=None, help="Optional limit for rapid testing")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_experts = 3

    print(f"==========================================================")
    print(f" Initializing 3-Way MoE Router Training")
    print(f" Base Model : {args.base_model}")
    print(f" Device     : {device}")
    print(f" Output Dir : {args.output_dir}")
    print(f" Experts    : {num_experts}")
    print(f"   0 = expert_primevul  (Code Vulnerability Detection)")
    print(f"   1 = expert_sevenllm  (CTI Extraction / Generation)")
    print(f"   2 = expert_unsw      (Network Traffic Classification)")
    print(f"==========================================================")

    # 1. Load frozen base model & tokenizer to extract representations
    print(f"[Backbone] Loading frozen student backbone to extract embeddings...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False

    hidden_size = backbone.config.hidden_size
    print(f"[Backbone] Extracted backbone hidden dimension: {hidden_size}")

    # 2. Extract pooled representations for each domain
    emb_t1, labels_t1 = extract_prompt_embeddings(backbone, tokenizer, args.t1_logits, label=0, max_samples=args.max_samples_per_class)
    emb_t2, labels_t2 = extract_prompt_embeddings(backbone, tokenizer, args.t2_logits, label=1, max_samples=args.max_samples_per_class)
    emb_t3, labels_t3 = extract_prompt_embeddings(backbone, tokenizer, args.t3_logits, label=2, max_samples=args.max_samples_per_class)

    # 3. Extract domain anchor embeddings for strong semantic boundaries
    print(f"[Anchors] Extracting domain anchor embeddings...")
    emb_anchors_t1, labels_anchors_t1 = extract_anchor_embeddings(backbone, tokenizer, VULN_DETECTION_ANCHOR_PROMPTS, label=0, repeat=8)
    emb_anchors_t2, labels_anchors_t2 = extract_anchor_embeddings(backbone, tokenizer, CTI_EXTRACTION_ANCHOR_PROMPTS, label=1, repeat=8)
    emb_anchors_t3, labels_anchors_t3 = extract_anchor_embeddings(backbone, tokenizer, NETWORK_IDS_ANCHOR_PROMPTS, label=2, repeat=8)

    X = torch.cat([emb_t1, emb_anchors_t1, emb_t2, emb_anchors_t2, emb_t3, emb_anchors_t3], dim=0)
    y = torch.cat([labels_t1, labels_anchors_t1, labels_t2, labels_anchors_t2, labels_t3, labels_anchors_t3], dim=0)
    print(f"[Dataset] Total pooled representations: {X.shape[0]}")

    # Free base model from VRAM
    del backbone
    torch.cuda.empty_cache()

    # 4. Train/Val Split (85% train, 15% validation)
    dataset = TensorDataset(X, y)
    val_size = max(int(0.15 * len(dataset)), 1)
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    # 5. Instantiate MLP Router
    router = MoERouterMLP(input_dim=hidden_size, hidden_dim=args.hidden_dim, num_experts=num_experts).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(router.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"[Train] Training {num_experts}-Way MLP Router for {args.epochs} epochs...")
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        router.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = router(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)

        train_loss = total_loss / total
        train_acc = (correct / total) * 100.0

        # Evaluation
        router.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = router(batch_x)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_x.size(0)

        val_acc = (val_correct / val_total) * 100.0 if val_total > 0 else 100.0
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(router.state_dict(), os.path.join(args.output_dir, "router.pt"))

    # 6. Save metadata & configuration
    config = {
        "input_dim": hidden_size,
        "hidden_dim": args.hidden_dim,
        "num_experts": num_experts,
        "experts": {
            "0": "expert_primevul",
            "1": "expert_sevenllm",
            "2": "expert_unsw",
        },
        "best_val_accuracy": best_val_acc,
        "base_model": args.base_model
    }
    with open(os.path.join(args.output_dir, "router_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"==========================================================")
    print(f" 3-Way Router Training Complete!")
    print(f" Best Validation Accuracy : {best_val_acc:.2f}%")
    print(f" Router Weights Saved to  : {os.path.join(args.output_dir, 'router.pt')}")
    print(f" Router Config Saved to   : {os.path.join(args.output_dir, 'router_config.json')}")
    print(f"==========================================================")


if __name__ == "__main__":
    main()
