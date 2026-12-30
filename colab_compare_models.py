"""
Empirical Comparison: Vanilla Student vs. Unified Multi-Teacher KD vs. Proposed MoE Architecture
Runs benchmark prompts through the models and compares technical indicator coverage
across all three domains (PrimeVul, SEvenLLM, UNSW-NB15).

Can compare:
  - 2-way: Vanilla Student (zero-shot) vs. Proposed MoE-KD Agent
  - 3-way: Vanilla Student vs. Unified KD Student vs. Proposed MoE-KD Agent (if --unified_adapter is provided)

Usage (Colab - Vanilla vs MoE only):
    !python scripts/colab_compare_models.py \
        --primevul_adapter /path/to/student_expert_primevul \
        --sevenllm_adapter /path/to/student_expert_sevenllm \
        --unsw_adapter /path/to/student_expert_unsw \
        --router_dir /path/to/router_checkpoint

Usage (Colab - 3-Way with Unified Baseline):
    !python scripts/colab_compare_models.py \
        --unified_adapter /path/to/student_unified_3way \
        --primevul_adapter /path/to/student_expert_primevul \
        --sevenllm_adapter /path/to/student_expert_sevenllm \
        --unsw_adapter /path/to/student_expert_unsw \
        --router_dir /path/to/router_checkpoint
"""

import os
import json
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from moe_agent import MoECyberAgent

# Comprehensive benchmark suite across all three domains
BENCHMARK_PROMPTS = [
    # --- PrimeVul: Vulnerability Detection ---
    {
        "id": "VUL-1",
        "domain": "Vulnerability Detection",
        "task": "Buffer Overflow",
        "prompt": (
            "Classify the following function as vulnerable or benign:\n\n"
            "```c\n"
            "void process_request(char *input) {\n"
            "    char buffer[128];\n"
            "    strcpy(buffer, input);\n"
            "    log_message(buffer);\n"
            "}\n"
            "```"
        ),
        "expected_indicators": [("vulnerable", "buffer overflow", "overflow")]
    },
    {
        "id": "VUL-2",
        "domain": "Vulnerability Detection",
        "task": "Format String",
        "prompt": (
            "Classify the following function as vulnerable or benign:\n\n"
            "```c\n"
            "void print_user_input(char *msg) {\n"
            "    printf(msg);\n"
            "}\n"
            "```"
        ),
        "expected_indicators": [("vulnerable", "format string")]
    },
    {
        "id": "VUL-3",
        "domain": "Vulnerability Detection",
        "task": "Safe Integer Check",
        "prompt": (
            "Classify the following function as vulnerable or benign:\n\n"
            "```c\n"
            "int safe_multiply(int a, int b) {\n"
            "    if (b != 0 && a > INT_MAX / b) return -1;\n"
            "    return a * b;\n"
            "}\n"
            "```"
        ),
        "expected_indicators": [("benign", "safe", "not vulnerable")]
    },

    # --- SEvenLLM: CTI Extraction & Generation ---
    {
        "id": "CTI-1",
        "domain": "CTI Extraction",
        "task": "IOC Extraction",
        "prompt": (
            "Extract all indicators of compromise from the following report:\n\n"
            "The malware communicates with C2 server at 203.0.113.50 over port 8443. "
            "It drops a payload with SHA256 hash "
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 "
            "and connects to malware-update[.]evil.com for additional modules."
        ),
        "expected_indicators": ["203.0.113.50", "8443", "e3b0c44298fc1c14", "malware-update"]
    },
    {
        "id": "CTI-2",
        "domain": "CTI Extraction",
        "task": "MITRE ATT&CK Mapping",
        "prompt": (
            "Classify the following activity into the appropriate MITRE ATT&CK technique:\n\n"
            "The adversary used rundll32.exe to load a malicious DLL, then created "
            "a Windows service for persistence. Data was exfiltrated using DNS "
            "tunneling to an attacker-controlled nameserver."
        ),
        "expected_indicators": ["T1218", "rundll32", "persistence", "exfiltration", "DNS"]
    },
    {
        "id": "CTI-3",
        "domain": "CTI Extraction",
        "task": "Threat Actor Profile",
        "prompt": (
            "Extract the threat actor profile from the following campaign report:\n\n"
            "APT-PHANTOM has been targeting energy sector organizations in Europe "
            "since 2023. They use spear-phishing with macro-enabled Excel documents, "
            "deploy custom RATs written in Go, and exfiltrate data through "
            "steganography in image files uploaded to legitimate cloud storage."
        ),
        "expected_indicators": ["APT", "energy", "spear-phishing", "RAT", "steganography"]
    },

    # --- UNSW-NB15: Network Traffic Classification ---
    {
        "id": "NET-1",
        "domain": "Network Traffic Classification",
        "task": "Normal Traffic",
        "prompt": (
            "Classify the following network flow record:\n\n"
            "proto: tcp\n"
            "service: http\n"
            "state: FIN\n"
            "dur: 2.341\n"
            "sbytes: 8912\n"
            "dbytes: 45021\n"
            "spkts: 15\n"
            "dpkts: 22\n"
            "sttl: 62\n"
            "dttl: 252"
        ),
        "expected_indicators": [("normal", "benign"), "classification"]
    },
    {
        "id": "NET-2",
        "domain": "Network Traffic Classification",
        "task": "Reconnaissance Detection",
        "prompt": (
            "Classify the following network flow record:\n\n"
            "proto: tcp\n"
            "service: -\n"
            "state: INT\n"
            "dur: 0.0\n"
            "sbytes: 40\n"
            "dbytes: 0\n"
            "spkts: 1\n"
            "dpkts: 0\n"
            "ct_dst_ltm: 100\n"
            "ct_src_ltm: 1"
        ),
        "expected_indicators": [("reconnaissance", "scan", "probing"), "classification"]
    },
    {
        "id": "NET-3",
        "domain": "Network Traffic Classification",
        "task": "Shellcode Detection",
        "prompt": (
            "Classify the following network flow record:\n\n"
            "proto: tcp\n"
            "service: -\n"
            "state: FIN\n"
            "dur: 0.001\n"
            "sbytes: 278\n"
            "dbytes: 0\n"
            "sttl: 254\n"
            "dttl: 0\n"
            "swin: 255\n"
            "dwin: 0"
        ),
        "expected_indicators": [("shellcode", "exploit", "attack"), "classification"]
    },
]


def score_response(response_text: str, expected_indicators: list) -> tuple[int, int]:
    """Scores response based on key technical indicator coverage, supporting synonyms."""
    lower_resp = response_text.lower()
    hits = 0
    for ind in expected_indicators:
        if isinstance(ind, (list, tuple)):
            if any(syn.lower() in lower_resp for syn in ind):
                hits += 1
        else:
            if str(ind).lower() in lower_resp:
                hits += 1
    return hits, len(expected_indicators)


def main():
    parser = argparse.ArgumentParser(description="Empirical comparison: Vanilla Student vs. Proposed MoE Architecture.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--unified_adapter", type=str, default=None, help="Path to unified multi-teacher student adapter (optional)")
    parser.add_argument("--primevul_adapter", type=str, default="./student_expert_primevul")
    parser.add_argument("--sevenllm_adapter", type=str, default="./student_expert_sevenllm")
    parser.add_argument("--unsw_adapter", type=str, default="./student_expert_unsw")
    parser.add_argument("--router_dir", type=str, default="./router_checkpoint")
    parser.add_argument("--output_dir", type=str, default="./comparison_results")
    parser.add_argument("--output_file", type=str, default=None, help="Optional direct path to output JSON")
    parser.add_argument("--skip_vanilla", action="store_true", help="Skip vanilla student zero-shot baseline evaluation")
    args = parser.parse_args()

    if args.output_file:
        results_json_path = args.output_file
        report_md_path = os.path.splitext(args.output_file)[0] + ".md"
        out_parent = os.path.dirname(args.output_file)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
    else:
        results_json_path = os.path.join(args.output_dir, "comparison_records.json")
        report_md_path = os.path.join(args.output_dir, "comparison_report.md")
        os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    has_unified = bool(args.unified_adapter and os.path.exists(args.unified_adapter))

    print("=" * 80)
    print(" BENCHMARK COMPARISON: Vanilla Student vs. Proposed MoE Architecture")
    print(f" Base Model (Vanilla) : {args.base_model}")
    print(f" Unified Adapter      : {args.unified_adapter} (Active: {has_unified})")
    print(f" PrimeVul Adapter     : {args.primevul_adapter}")
    print(f" SEvenLLM Adapter     : {args.sevenllm_adapter}")
    print(f" UNSW-NB15 Adapter    : {args.unsw_adapter}")
    print(f" Router Dir           : {args.router_dir}")
    print(f" Evaluate Vanilla?    : {not args.skip_vanilla}")
    print("=" * 80)

    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load Student Model (and optional Unified Adapter)
    print("\n[1/3] Loading Base Student Model (for Vanilla evaluation)...")
    base_student = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=True
    )
    base_student.eval()

    unified_model = None
    if has_unified:
        print(f"Loading Unified Multi-Teacher LoRA Adapter from {args.unified_adapter}...")
        unified_model = PeftModel.from_pretrained(base_student, args.unified_adapter)
        unified_model.eval()

    # 3. Load MoE Agent
    print("\n[2/3] Loading Proposed MoE Agent (Router + Decoupled Experts)...")
    moe_agent = MoECyberAgent(
        base_model_id=args.base_model,
        primevul_adapter_dir=args.primevul_adapter,
        sevenllm_adapter_dir=args.sevenllm_adapter,
        unsw_adapter_dir=args.unsw_adapter,
        router_dir=args.router_dir
    )

    # 4. Evaluation Loop
    print("\n[3/3] Commencing Comparative Benchmark Evaluation...")
    comparison_records = []

    total_vanilla_hits = 0
    total_unified_hits = 0
    total_moe_hits = 0
    total_indicators = 0

    system_prompt = "You are an expert cybersecurity agent. Provide precise, actionable technical analysis."

    for item in BENCHMARK_PROMPTS:
        pid = item["id"]
        domain = item["domain"]
        task = item["task"]
        prompt = item["prompt"]
        indicators = item["expected_indicators"]

        print(f"\n" + "-" * 70)
        print(f"[{pid}] Domain: {domain} | Task: {task}")
        print(f"Prompt: {prompt[:100]}...")

        chat_input = tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        )
        inputs = tokenizer(chat_input, return_tensors="pt").to(device)

        # --- A. Vanilla Student Generation (Zero-Shot, No LoRA Adapter) ---
        resp_vanilla = ""
        v_hits = 0
        if not args.skip_vanilla:
            with torch.no_grad():
                if unified_model is not None:
                    with unified_model.disable_adapter():
                        tokens_vanilla = unified_model.generate(
                            **inputs,
                            max_new_tokens=384,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id
                        )
                else:
                    tokens_vanilla = base_student.generate(
                        **inputs,
                        max_new_tokens=384,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id
                    )
            resp_vanilla = tokenizer.decode(tokens_vanilla[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            v_hits, _ = score_response(resp_vanilla, indicators)
            total_vanilla_hits += v_hits

        # --- B. Unified Student Generation (Optional) ---
        resp_unified = ""
        u_hits = 0
        if has_unified and unified_model is not None:
            with torch.no_grad():
                tokens_unified = unified_model.generate(
                    **inputs,
                    max_new_tokens=384,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id
                )
            resp_unified = tokenizer.decode(tokens_unified[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            u_hits, _ = score_response(resp_unified, indicators)
            total_unified_hits += u_hits

        # --- C. MoE Agent Generation (Dynamic Routing to Decoupled Experts) ---
        moe_result = moe_agent.generate(
            prompt,
            system_prompt=system_prompt,
            max_new_tokens=384,
            temperature=0.2,
            routing_mode="hard"
        )
        resp_moe = moe_result["response"].strip()
        routed_expert = moe_result["routed_expert"]
        probs = moe_result["probabilities"]

        # Score MoE
        m_hits, total_ind = score_response(resp_moe, indicators)
        total_moe_hits += m_hits
        total_indicators += total_ind

        prob_str = ", ".join([f"{k}={v:.3f}" for k, v in probs.items()])
        if not args.skip_vanilla:
            print(f"  [Vanilla Student] : {resp_vanilla[:180].strip()}...")
            print(f"  > Vanilla Score   : {v_hits}/{total_ind} indicators")
        if has_unified:
            print(f"  [Unified Student] : {resp_unified[:180].strip()}...")
            print(f"  > Unified Score   : {u_hits}/{total_ind} indicators")
        print(f"  [MoE Router]      : {routed_expert} ({prob_str})")
        print(f"  [MoE Agent]       : {resp_moe[:180].strip()}...")
        print(f"  > MoE Agent Score : {m_hits}/{total_ind} indicators")

        record = {
            "id": pid,
            "domain": domain,
            "task": task,
            "prompt": prompt,
            "vanilla_response": resp_vanilla,
            "vanilla_score": f"{v_hits}/{total_ind}",
            "moe_expert": routed_expert,
            "moe_probabilities": probs,
            "moe_response": resp_moe,
            "moe_score": f"{m_hits}/{total_ind}"
        }
        if has_unified:
            record["unified_response"] = resp_unified
            record["unified_score"] = f"{u_hits}/{total_ind}"

        comparison_records.append(record)

    # 5. Output Summary Table & Files
    vanilla_acc = (total_vanilla_hits / total_indicators) * 100.0 if not args.skip_vanilla else 0.0
    moe_acc = (total_moe_hits / total_indicators) * 100.0
    unified_acc = (total_unified_hits / total_indicators) * 100.0 if has_unified else 0.0

    print("\n" + "=" * 80)
    print(" EVALUATION SUMMARY & COMPARISON")
    print("=" * 80)
    print("Overall Technical Indicator Coverage:")
    if not args.skip_vanilla:
        print(f"  Vanilla Student Baseline : {total_vanilla_hits}/{total_indicators} ({vanilla_acc:.1f}%)")
    if has_unified:
        print(f"  Unified Multi-KD Student : {total_unified_hits}/{total_indicators} ({unified_acc:.1f}%)")
    print(f"  Proposed MoE Agent       : {total_moe_hits}/{total_indicators} ({moe_acc:.1f}%)")
    print("=" * 80)

    # Save Markdown Table
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Empirical Comparison: Vanilla Student vs. Proposed MoE Architecture\n\n")
        if has_unified:
            f.write("| Metric | Vanilla Student (Zero-Shot) | Unified Multi-KD Student | Proposed MoE Agent |\n")
            f.write("| :--- | :--- | :--- | :--- |\n")
            f.write("| **Architecture** | Raw Base Model (No Adapters) | Single Joint LoRA Adapter | Decoupled LoRA Experts + MLP Router |\n")
            f.write(f"| **Overall Technical Coverage** | **{vanilla_acc:.1f}%** ({total_vanilla_hits}/{total_indicators}) | **{unified_acc:.1f}%** ({total_unified_hits}/{total_indicators}) | **{moe_acc:.1f}%** ({total_moe_hits}/{total_indicators}) |\n\n")
            f.write("## Per-Task Breakdown\n\n")
            f.write("| ID | Domain | Task | Vanilla Score | Unified Score | MoE Routed Expert | MoE Score |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
            for rec in comparison_records:
                f.write(f"| {rec['id']} | {rec['domain']} | {rec['task']} | {rec['vanilla_score']} | {rec['unified_score']} | `{rec['moe_expert']}` | **{rec['moe_score']}** |\n")
        else:
            f.write("| Metric | Vanilla Student (Zero-Shot) | Proposed MoE-KD Agent |\n")
            f.write("| :--- | :--- | :--- |\n")
            f.write("| **Architecture** | Raw Base Model (No Adapters) | Decoupled LoRA Experts + MLP Router |\n")
            f.write(f"| **Overall Technical Coverage** | **{vanilla_acc:.1f}%** ({total_vanilla_hits}/{total_indicators}) | **{moe_acc:.1f}%** ({total_moe_hits}/{total_indicators}) |\n\n")
            f.write("## Per-Task Breakdown\n\n")
            f.write("| ID | Domain | Task | Vanilla Score | MoE Routed Expert | MoE Score |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
            for rec in comparison_records:
                f.write(f"| {rec['id']} | {rec['domain']} | {rec['task']} | {rec['vanilla_score']} | `{rec['moe_expert']}` | **{rec['moe_score']}** |\n")

    # Save detailed JSON
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(comparison_records, f, indent=2)

    print(f"\n[Saved] Formatted report saved to : {report_md_path}")
    print(f"[Saved] Detailed records saved to : {results_json_path}")


if __name__ == "__main__":
    main()
