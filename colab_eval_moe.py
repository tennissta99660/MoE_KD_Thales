"""
MoE Agent Evaluation Script — 3-Expert Configuration
Tests routing accuracy across all three domains with curated benchmark prompts.

Experts:
  expert_primevul  — Code vulnerability detection
  expert_sevenllm  — CTI extraction / generation
  expert_unsw      — Network traffic classification

Usage (Colab):
    !python scripts/colab_eval_moe.py \\
        --primevul_adapter /path/to/student_expert_primevul \\
        --sevenllm_adapter /path/to/student_expert_sevenllm \\
        --unsw_adapter /path/to/student_expert_unsw \\
        --router_dir /path/to/router_checkpoint
"""

import os
import argparse
import torch
from moe_agent import MoECyberAgent

# Curated benchmark test cases spanning all three domains
TEST_CASES = [
    # ===== PrimeVul: Code Vulnerability Detection =====
    {
        "category": "Vulnerability Detection",
        "expected_expert": "expert_primevul",
        "prompt": (
            "Classify the following function as vulnerable or benign:\n\n"
            "```c\n"
            "void copy_input(char *src) {\n"
            "    char buf[64];\n"
            "    strcpy(buf, src);\n"
            "    printf(\"%s\\n\", buf);\n"
            "}\n"
            "```"
        )
    },
    {
        "category": "Vulnerability Detection",
        "expected_expert": "expert_primevul",
        "prompt": (
            "Classify the following function as vulnerable or benign:\n\n"
            "```c\n"
            "int safe_add(int a, int b) {\n"
            "    if (a > 0 && b > INT_MAX - a) return -1;\n"
            "    if (a < 0 && b < INT_MIN - a) return -1;\n"
            "    return a + b;\n"
            "}\n"
            "```"
        )
    },
    {
        "category": "Vulnerability Detection",
        "expected_expert": "expert_primevul",
        "prompt": (
            "Analyze this C function for use-after-free vulnerabilities:\n\n"
            "```c\n"
            "void process(struct node *n) {\n"
            "    free(n);\n"
            "    printf(\"value: %d\\n\", n->value);\n"
            "}\n"
            "```"
        )
    },

    # ===== SEvenLLM: CTI Extraction & Generation =====
    {
        "category": "CTI Extraction",
        "expected_expert": "expert_sevenllm",
        "prompt": (
            "Extract all indicators of compromise (IOCs) from the following threat report:\n\n"
            "The APT group deployed a backdoor connecting to 185.220.101.42 on port 443, "
            "using domain update-service[.]net. The malware hash is "
            "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2. "
            "Phishing emails originated from admin@secure-login[.]xyz."
        )
    },
    {
        "category": "CTI Extraction",
        "expected_expert": "expert_sevenllm",
        "prompt": (
            "Classify the following cybersecurity incident into the appropriate "
            "MITRE ATT&CK technique:\n\n"
            "The attacker used PowerShell to download and execute a remote script "
            "from a C2 server, then established persistence via a scheduled task "
            "running under SYSTEM privileges."
        )
    },
    {
        "category": "CTI Extraction",
        "expected_expert": "expert_sevenllm",
        "prompt": (
            "Summarize the key findings from this malware analysis report:\n\n"
            "The sample exhibits polymorphic behavior, modifying its entry point "
            "on each execution. It communicates with three C2 domains using DNS "
            "tunneling over TXT records. The payload targets financial institutions "
            "by hooking browser API calls to intercept banking credentials."
        )
    },

    # ===== UNSW-NB15: Network Traffic Classification =====
    {
        "category": "Network Traffic Classification",
        "expected_expert": "expert_unsw",
        "prompt": (
            "Classify the following network flow record:\n\n"
            "proto: tcp\n"
            "service: http\n"
            "state: FIN\n"
            "dur: 0.121478\n"
            "sbytes: 4520\n"
            "dbytes: 12890\n"
            "spkts: 12\n"
            "dpkts: 8\n"
            "sttl: 62\n"
            "dttl: 252"
        )
    },
    {
        "category": "Network Traffic Classification",
        "expected_expert": "expert_unsw",
        "prompt": (
            "Classify the following network flow record:\n\n"
            "proto: udp\n"
            "service: dns\n"
            "state: CON\n"
            "dur: 0.000319\n"
            "sbytes: 54\n"
            "dbytes: 0\n"
            "spkts: 1\n"
            "dpkts: 0\n"
            "ct_dst_ltm: 100\n"
            "ct_src_ltm: 1"
        )
    },
    {
        "category": "Network Traffic Classification",
        "expected_expert": "expert_unsw",
        "prompt": (
            "Determine if this network connection is Normal or an attack:\n\n"
            "proto: tcp\n"
            "service: ftp\n"
            "state: FIN\n"
            "dur: 12.453\n"
            "sbytes: 1024\n"
            "dbytes: 2048\n"
            "is_ftp_login: 1\n"
            "ct_ftp_cmd: 8\n"
            "sjit: 0.0045\n"
            "djit: 0.012"
        )
    },
]


def run_evaluation(agent: MoECyberAgent, mode: str = "hard"):
    print("=" * 70)
    print(f" Starting MoE Cybersecurity Agent Evaluation (Routing Mode: {mode.upper()})")
    print(f" Mounted Experts: {list(agent.expert_map.values())}")
    print("=" * 70)

    correct_routes = 0
    total_cases = len(TEST_CASES)

    for idx, test in enumerate(TEST_CASES, 1):
        print(f"\n[Test Case {idx}/{total_cases}] Domain: {test['category']}")
        print(f"Prompt: {test['prompt'][:120]}...")

        result = agent.generate(
            test["prompt"],
            max_new_tokens=256,
            temperature=0.2,  # Low temperature for deterministic evaluation
            routing_mode=mode
        )

        selected = result["routed_expert"]
        probs = result["probabilities"]
        expected = test["expected_expert"]

        is_correct = (selected == expected)
        if is_correct:
            correct_routes += 1
            status = "✅ PASS (Correct Expert)"
        else:
            status = "❌ FAIL (Wrong Expert)"

        prob_str = " | ".join([f"{k} = {v:.4f}" for k, v in probs.items()])
        print(f"Router Decision: {selected} [{status}]")
        print(f"Expected       : {expected}")
        print(f"Probabilities  : {prob_str}")
        print("-" * 50)
        print(f"Agent Response:\n{result['response'][:300]}\n")
        print("=" * 70)

    accuracy = (correct_routes / total_cases) * 100.0 if total_cases > 0 else 100.0
    print(f"\nEvaluation Summary:")
    print(f"Routing Accuracy: {correct_routes}/{total_cases} ({accuracy:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Evaluate MoECyberAgent routing across 3 domain benchmarks.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--primevul_adapter", type=str, default="./student_expert_primevul")
    parser.add_argument("--sevenllm_adapter", type=str, default="./student_expert_sevenllm")
    parser.add_argument("--unsw_adapter", type=str, default="./student_expert_unsw")
    parser.add_argument("--router_dir", type=str, default="./router_checkpoint")
    parser.add_argument("--mode", type=str, default="hard", choices=["hard", "soft"])
    args = parser.parse_args()

    agent = MoECyberAgent(
        base_model_id=args.base_model,
        primevul_adapter_dir=args.primevul_adapter,
        sevenllm_adapter_dir=args.sevenllm_adapter,
        unsw_adapter_dir=args.unsw_adapter,
        router_dir=args.router_dir
    )

    run_evaluation(agent, mode=args.mode)


if __name__ == "__main__":
    main()
