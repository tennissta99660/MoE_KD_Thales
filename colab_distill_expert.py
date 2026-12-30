"""
Decoupled Expert Distillation Script — Colab Compatible
Distills a single domain teacher into an isolated student LoRA expert.

Experts:
  - expert_primevul  (PrimeVul — code vulnerability detection)
  - expert_sevenllm  (SEvenLLM — CTI extraction / generation)
  - expert_unsw      (UNSW-NB15 — network traffic classification)

Usage (Colab):
    !python scripts/colab_distill_expert.py \\
        --logits_dir /path/to/cached_logits_primevul \\
        --output_dir /path/to/student_expert_primevul \\
        --expert_name expert_primevul
"""

import os
import glob
import argparse
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from safetensors.torch import load_file


def load_student_model(base_model_id: str, lora_r: int = 16, lora_alpha: int = 32):
    """
    Loads the student base model in BF16 and initializes a fresh LoRA adapter
    for the specific domain expert.
    """
    print(f"[Init] Loading student base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer


class DistillationDataCollator:
    """
    Pads input_ids and aligns cached teacher top-k logits and indices for batching.
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        
    def __call__(self, features):
        batch = self.tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding=True,
            return_tensors="pt"
        )
        batch["labels"] = batch["input_ids"].clone()
        batch["labels"][batch["attention_mask"] == 0] = -100
        
        teacher_logits = []
        teacher_indices = []
        max_len = batch["input_ids"].shape[1]
        
        for f in features:
            try:
                safetensor_data = load_file(f["logit_path"])
                # safetensor_data['logits']: (seq_len, top_k)
                # safetensor_data['indices']: (seq_len, top_k)
                seq_len = safetensor_data['logits'].shape[0]
                pad_len = max_len - seq_len
                
                if pad_len > 0:
                    pad_logits = torch.zeros((pad_len, safetensor_data['logits'].shape[1]), dtype=safetensor_data['logits'].dtype)
                    padded_logits = torch.cat([safetensor_data['logits'], pad_logits], dim=0)
                    
                    pad_indices = torch.zeros((pad_len, safetensor_data['indices'].shape[1]), dtype=safetensor_data['indices'].dtype)
                    padded_indices = torch.cat([safetensor_data['indices'], pad_indices], dim=0)
                else:
                    padded_logits = safetensor_data['logits'][:max_len]
                    padded_indices = safetensor_data['indices'][:max_len]
                    
            except Exception as e:
                print(f"[Warning] Failed to load {f['logit_path']}: {e}")
                padded_logits = torch.zeros((max_len, 50), dtype=torch.bfloat16)
                padded_indices = torch.zeros((max_len, 50), dtype=torch.int32)
                
            teacher_logits.append(padded_logits)
            teacher_indices.append(padded_indices)
            
        batch["teacher_logits"] = torch.stack(teacher_logits)
        batch["teacher_indices"] = torch.stack(teacher_indices)
        
        return batch


class DistillationTrainer(Trainer):
    """
    Subclasses Trainer to compute CE loss + KL divergence against cached teacher logits.
    """
    def __init__(self, alpha=0.5, temperature=2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.temperature = temperature
        
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        teacher_logits_topk = inputs.pop("teacher_logits").to(model.device)
        teacher_indices = inputs.pop("teacher_indices").to(model.device)
        labels = inputs.pop("labels", None)
        
        # Forward pass through student model
        outputs = model(**inputs)
        student_logits = outputs.logits
        
        # 1. Ground Truth Cross-Entropy Loss
        loss_fct = torch.nn.CrossEntropyLoss()
        shift_logits = student_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        ce_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        # 2. Knowledge Distillation Loss (KL Divergence over teacher's top-k distribution)
        student_logits_at_topk = torch.gather(student_logits, dim=-1, index=teacher_indices.to(torch.int64))
        
        student_log_probs = F.log_softmax(student_logits_at_topk / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits_topk / self.temperature, dim=-1)
        
        shift_student_log_probs = student_log_probs[..., :-1, :].contiguous()
        shift_teacher_probs = teacher_probs[..., :-1, :].contiguous()
        
        mask = (shift_labels != -100)
        
        kl_loss = F.kl_div(
            shift_student_log_probs[mask], 
            shift_teacher_probs[mask], 
            reduction="batchmean"
        ) * (self.temperature ** 2)
        
        # 3. Blended Loss
        total_loss = self.alpha * ce_loss + (1 - self.alpha) * kl_loss
        
        return (total_loss, outputs) if return_outputs else total_loss


def build_expert_dataset(logits_dir: str):
    """
    Discovers all safetensors in the directory and extracts their stored input_ids.
    """
    safetensor_files = sorted(glob.glob(os.path.join(logits_dir, "*.safetensors")))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {logits_dir}")
        
    print(f"[Data] Found {len(safetensor_files)} cached teacher logit files in {logits_dir}")
    data = []
    for file_path in safetensor_files:
        try:
            tensors = load_file(file_path)
            input_ids = tensors['input_ids'].tolist()
            attention_mask = [1] * len(input_ids)
            
            data.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "logit_path": file_path
            })
        except Exception as e:
            print(f"[Warning] Skipping {file_path}: {e}")
            
    return Dataset.from_list(data)


def main():
    parser = argparse.ArgumentParser(description="Distill a domain teacher into an isolated Student LoRA Expert.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Student backbone model")
    parser.add_argument("--logits_dir", type=str, required=True, help="Path to cached teacher safetensors directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the distilled LoRA adapter")
    parser.add_argument("--expert_name", type=str, default="expert_adapter", help="Descriptive name of the expert (e.g., expert_primevul, expert_sevenllm, expert_unsw)")
    parser.add_argument("--alpha", type=float, default=0.5, help="CE vs KL weight (0.0=only KL, 1.0=only CE)")
    parser.add_argument("--temperature", type=float, default=2.0, help="Softmax temperature for KD")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank r")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha scaling factor")
    args = parser.parse_args()

    print(f"==========================================================")
    print(f" Starting Decoupled Distillation for Expert: {args.expert_name}")
    print(f" Base Model : {args.base_model}")
    print(f" Logits Dir : {args.logits_dir}")
    print(f" Output Dir : {args.output_dir}")
    print(f" Alpha      : {args.alpha} | Temperature: {args.temperature}")
    print(f"==========================================================")

    model, tokenizer = load_student_model(args.base_model, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    dataset = build_expert_dataset(args.logits_dir)
    collator = DistillationDataCollator(tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=30,
        learning_rate=args.lr,
        logging_steps=5,
        num_train_epochs=args.epochs,
        save_strategy="epoch",
        bf16=True,
        remove_unused_columns=False,
        report_to="none"
    )

    trainer = DistillationTrainer(
        alpha=args.alpha,
        temperature=args.temperature,
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    print(f"[Train] Commencing expert distillation...")
    trainer.train()

    print(f"[Done] Saving decoupled LoRA adapter to: {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Successfully finished training expert: {args.expert_name}")


if __name__ == "__main__":
    main()
