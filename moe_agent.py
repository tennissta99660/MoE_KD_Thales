"""
Mixture-of-LoRA-Experts (MoLE) Cybersecurity Agent — 3-Expert Configuration
Dynamically routes user tasks to domain-specific LoRA adapters using an MLP router.

Experts:
  expert_primevul  — Code vulnerability detection (PrimeVul)
  expert_sevenllm  — CTI extraction / generation (SEvenLLM)
  expert_unsw      — Network traffic classification (UNSW-NB15)

Usage (Colab):
    !python scripts/moe_agent.py \\
        --primevul_adapter /path/to/student_expert_primevul \\
        --sevenllm_adapter /path/to/student_expert_sevenllm \\
        --unsw_adapter /path/to/student_expert_unsw \\
        --router_dir /path/to/router_checkpoint \\
        --prompt "Is this C function vulnerable to buffer overflow?"
"""

import os
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


class MoERouterMLP(nn.Module):
    """
    Sequence-level MLP gating network matching the trained checkpoint.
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


class MoECyberAgent:
    """
    Unified Mixture-of-LoRA-Experts (MoLE) Cybersecurity Agent.
    Dynamically routes user tasks to one of three domain-specific LoRA adapters:
      - PrimeVul: code vulnerability detection
      - SEvenLLM: CTI extraction & generation
      - UNSW-NB15: network traffic classification
    """
    def __init__(
        self,
        base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        primevul_adapter_dir: str = "./student_expert_primevul",
        sevenllm_adapter_dir: str = "./student_expert_sevenllm",
        unsw_adapter_dir: str = "./student_expert_unsw",
        router_dir: str = "./router_checkpoint",
        device: str = "auto"
    ):
        print(f"[MoECyberAgent] Initializing agent with base: {base_model_id}")
        self.device = "cuda" if (torch.cuda.is_available() and device == "auto") else ("cpu" if device == "auto" else device)

        # 1. Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 2. Load Base Model
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            device_map="auto" if self.device == "cuda" else None,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True
        )

        # 3. Mount 3 LoRA Expert Adapters
        print(f"[MoECyberAgent] Mounting Expert 1 (PrimeVul) from: {primevul_adapter_dir}")
        self.model = PeftModel.from_pretrained(base_model, primevul_adapter_dir, adapter_name="expert_primevul")

        print(f"[MoECyberAgent] Mounting Expert 2 (SEvenLLM) from: {sevenllm_adapter_dir}")
        self.model.load_adapter(sevenllm_adapter_dir, adapter_name="expert_sevenllm")

        print(f"[MoECyberAgent] Mounting Expert 3 (UNSW-NB15) from: {unsw_adapter_dir}")
        self.model.load_adapter(unsw_adapter_dir, adapter_name="expert_unsw")

        # 4. Load MLP Router Gating Network
        router_config_path = os.path.join(router_dir, "router_config.json")
        router_weights_path = os.path.join(router_dir, "router.pt")

        if not os.path.exists(router_config_path) or not os.path.exists(router_weights_path):
            raise FileNotFoundError(f"Router files not found in {router_dir}. Expected router_config.json and router.pt")

        with open(router_config_path, "r") as f:
            self.router_config = json.load(f)

        self.expert_map = {int(k): v for k, v in self.router_config["experts"].items()}
        input_dim = self.router_config["input_dim"]
        hidden_dim = self.router_config.get("hidden_dim", 256)
        num_experts = self.router_config.get("num_experts", 3)

        self.router = MoERouterMLP(input_dim=input_dim, hidden_dim=hidden_dim, num_experts=num_experts)
        self.router.load_state_dict(torch.load(router_weights_path, map_location=self.device))
        self.router.to(self.device)
        self.router.eval()
        print(f"[MoECyberAgent] Successfully initialized with 3 experts and ready.")

    def extract_prompt_representation(self, prompt_text: str) -> torch.Tensor:
        """
        Extracts mean-pooled hidden state representation from the pure user query.
        No system prompt is added so this matches the exact training distribution of the router.
        """
        # If the input was already chat-formatted, extract just the user turn
        if "<|im_start|>user" in prompt_text:
            query = prompt_text.split("<|im_start|>user")[1].split("<|im_end|>")[0].strip()
        else:
            query = prompt_text.strip()

        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=512)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            with self.model.disable_adapter():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True
                )
            last_hidden = outputs.hidden_states[-1]
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask

        return mean_pooled.float()

    def route(self, prompt_text: str):
        """
        Passes the prompt through the MLP router and returns expert routing probabilities.
        """
        rep = self.extract_prompt_representation(prompt_text)
        with torch.no_grad():
            logits = self.router(rep)
            probs = F.softmax(logits, dim=-1).squeeze(0)

        expert_probs = {self.expert_map[i]: float(probs[i]) for i in range(len(self.expert_map))}
        selected_idx = int(torch.argmax(probs).item())
        selected_expert = self.expert_map[selected_idx]

        return selected_expert, expert_probs

    def generate(
        self,
        prompt_text: str,
        system_prompt: str = "You are an expert cybersecurity agent. Provide precise, actionable technical analysis.",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        routing_mode: str = "hard"
    ):
        """
        Generates response using dynamic sequence-level routing.
        - routing_mode='hard': Sets adapter to the top-1 winning expert.
        - routing_mode='soft': Blends all adapter weights using router softmax probabilities.
        """
        selected_expert, expert_probs = self.route(prompt_text)

        if routing_mode == "hard":
            # Hard routing: Activate the winning adapter
            self.model.set_adapter(selected_expert)
        elif routing_mode == "soft":
            # Soft routing: Weighted blend of all mounted adapters
            adapter_names = [self.expert_map[i] for i in range(len(self.expert_map))]
            weights = [expert_probs[name] for name in adapter_names]
            try:
                # PEFT weighted combination across available experts
                self.model.add_weighted_adapter(
                    adapters=adapter_names,
                    weights=weights,
                    adapter_name="blended_moe",
                    combination_type="linear"
                )
                self.model.set_adapter("blended_moe")
            except Exception as e:
                # Fallback to hard routing if weighted combination is unsupported
                self.model.set_adapter(selected_expert)
        else:
            self.model.set_adapter(selected_expert)

        if "<|im_start|>" not in prompt_text:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text}
            ]
            formatted_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            formatted_text = prompt_text

        inputs = self.tokenizer(formatted_text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_tokens = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 1.0,
                do_sample=(temperature > 0),
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id
            )

        new_tokens = output_tokens[0][inputs["input_ids"].shape[1]:]
        response_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        return {
            "routed_expert": selected_expert,
            "probabilities": expert_probs,
            "routing_mode": routing_mode,
            "response": response_text
        }


def main():
    parser = argparse.ArgumentParser(description="Test MoECyberAgent inference with dynamic 3-way routing.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--primevul_adapter", type=str, default="./student_expert_primevul")
    parser.add_argument("--sevenllm_adapter", type=str, default="./student_expert_sevenllm")
    parser.add_argument("--unsw_adapter", type=str, default="./student_expert_unsw")
    parser.add_argument("--router_dir", type=str, default="./router_checkpoint")
    parser.add_argument("--prompt", type=str, default="Is this C function vulnerable to a buffer overflow?")
    parser.add_argument("--mode", type=str, default="hard", choices=["hard", "soft"])
    parser.add_argument("--system_prompt", type=str, default=None, help="Optional system prompt")
    args = parser.parse_args()

    agent = MoECyberAgent(
        base_model_id=args.base_model,
        primevul_adapter_dir=args.primevul_adapter,
        sevenllm_adapter_dir=args.sevenllm_adapter,
        unsw_adapter_dir=args.unsw_adapter,
        router_dir=args.router_dir
    )

    print(f"\n--- Testing Prompt Routing ---")
    print(f"Prompt: {args.prompt}")
    gen_kwargs = {"routing_mode": args.mode}
    if args.system_prompt:
        gen_kwargs["system_prompt"] = args.system_prompt

    result = agent.generate(args.prompt, **gen_kwargs)
    print(f"Routed Expert : {result['routed_expert']}")
    print(f"Probabilities : {result['probabilities']}")
    print(f"\nResponse:\n{result['response']}")


if __name__ == "__main__":
    main()
