"""
Multi-Teacher Unified Knowledge Distillation Baseline — Colab Compatible
Trains a single unified LoRA adapter on the student backbone by distilling
knowledge from all 3 teacher experts simultaneously (the "gradient conflict" baseline).

Teachers:
  T1 = PrimeVul   (code vulnerability detection)
  T2 = SEvenLLM   (CTI extraction / generation)
  T3 = UNSW-NB15  (network traffic classification)

Usage (Colab):
    !python scripts/colab_train_student.py \\
        --t1_logits /path/to/cached_logits_primevul \\
        --t2_logits /path/to/cached_logits_sevenllm \\
        --t3_logits /path/to/cached_logits_unsw \\
        --output_dir ./student_multi_teacher_3way
"""

import os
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
from datasets import Dataset, concatenate_datasets
from safetensors.torch import load_file

def load_student_model(base_model_id: str):
    print(f"Loading student base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # Configure QLoRA / LoRA for student
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


class DistillationDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        # We expect features to be a list of dicts containing 'input_ids', 'attention_mask', and 'logit_path'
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
                # safetensor_data['logits'] shape: (seq_len, top_k)
                # safetensor_data['indices'] shape: (seq_len, top_k)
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
                # Fallback if a safetensor is corrupted (zeros out the distribution impact)
                print(f"Warning: failed to load {f['logit_path']}: {e}")
                # We expect top_k = 50 based on caching script
                padded_logits = torch.zeros((max_len, 50), dtype=torch.bfloat16)
                padded_indices = torch.zeros((max_len, 50), dtype=torch.int32)

            teacher_logits.append(padded_logits)
            teacher_indices.append(padded_indices)

        batch["teacher_logits"] = torch.stack(teacher_logits)
        batch["teacher_indices"] = torch.stack(teacher_indices)

        return batch


class DistillationTrainer(Trainer):
    def __init__(self, alpha=0.5, temperature=2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.temperature = temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Extract teacher targets from batch
        teacher_logits_topk = inputs.pop("teacher_logits").to(model.device)
        teacher_indices = inputs.pop("teacher_indices").to(model.device)
        labels = inputs.pop("labels", None)

        # Forward pass
        outputs = model(**inputs)
        student_logits = outputs.logits

        # 1. Standard Cross-Entropy Loss
        loss_fct = torch.nn.CrossEntropyLoss()
        shift_logits = student_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        ce_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        # 2. KL Divergence Loss
        # Gather student logits ONLY at the top-K indices produced by the teacher
        student_logits_at_topk = torch.gather(student_logits, dim=-1, index=teacher_indices.to(torch.int64))

        # Apply temperature and softmax
        student_log_probs = F.log_softmax(student_logits_at_topk / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits_topk / self.temperature, dim=-1)

        # Shift for next token prediction
        shift_student_log_probs = student_log_probs[..., :-1, :].contiguous()
        shift_teacher_probs = teacher_probs[..., :-1, :].contiguous()

        # Mask out padded tokens
        mask = (shift_labels != -100)

        # F.kl_div(input, target) where input is log-probs and target is probs
        kl_loss = F.kl_div(
            shift_student_log_probs[mask],
            shift_teacher_probs[mask],
            reduction="batchmean"
        ) * (self.temperature ** 2)

        # 3. Combined Loss
        loss = self.alpha * ce_loss + (1 - self.alpha) * kl_loss

        return (loss, outputs) if return_outputs else loss


def build_dataset_from_cache(logit_dir: str, tokenizer):
    """
    Reconstructs the huggingface dataset directly from the safetensors metadata.
    Since caching already tokenized the inputs, we can just load the input_ids!
    """
    import glob
    safetensor_files = sorted(glob.glob(os.path.join(logit_dir, "*.safetensors")))

    data = []
    print(f"Loading {len(safetensor_files)} cached examples from {logit_dir}...")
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
            print(f"Skipping {file_path}: {e}")

    return Dataset.from_list(data)


def main():
    parser = argparse.ArgumentParser(description="Multi-Teacher Knowledge Distillation Baseline (3-Teacher → Single Unified Student LoRA)")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Student model backbone")
    parser.add_argument("--t1_logits", type=str, required=True, help="Teacher 1 (PrimeVul) cached logits directory")
    parser.add_argument("--t2_logits", type=str, required=True, help="Teacher 2 (SEvenLLM) cached logits directory")
    parser.add_argument("--t3_logits", type=str, required=True, help="Teacher 3 (UNSW-NB15) cached logits directory")
    parser.add_argument("--output_dir", type=str, default="./student_multi_teacher_3way", help="Directory to save unified student adapter")
    parser.add_argument("--epochs", type=int, default=1, help="Number of distillation training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device train batch size")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--alpha", type=float, default=0.5, help="CE vs KL weight (0.0=only KL, 1.0=only CE)")
    parser.add_argument("--temperature", type=float, default=2.0, help="Softmax temperature for KD")
    args = parser.parse_args()

    print("=" * 75)
    print(" STARTING 3-TEACHER UNIFIED KNOWLEDGE DISTILLATION")
    print(f" Student Backbone : {args.base_model}")
    print(f" Teacher 1 (T1)   : {args.t1_logits} (PrimeVul — Vulnerability Detection)")
    print(f" Teacher 2 (T2)   : {args.t2_logits} (SEvenLLM — CTI Extraction)")
    print(f" Teacher 3 (T3)   : {args.t3_logits} (UNSW-NB15 — Network IDS)")
    print(f" Output Dir       : {args.output_dir}")
    print(f" Epochs           : {args.epochs}")
    print(f" Batch / Accum    : {args.batch_size} / {args.grad_accum} (Effective Batch = {args.batch_size * args.grad_accum})")
    print(f" Alpha / Temp     : {args.alpha} / {args.temperature}")
    print("=" * 75)

    model, tokenizer = load_student_model(args.base_model)

    # 1. Load cached teacher datasets
    print(f"\n[1/3] Loading Teacher 1 (PrimeVul) cached logits from: {args.t1_logits}")
    t1_dataset = build_dataset_from_cache(args.t1_logits, tokenizer)

    print(f"[2/3] Loading Teacher 2 (SEvenLLM) cached logits from: {args.t2_logits}")
    t2_dataset = build_dataset_from_cache(args.t2_logits, tokenizer)

    print(f"[3/3] Loading Teacher 3 (UNSW-NB15) cached logits from: {args.t3_logits}")
    t3_dataset = build_dataset_from_cache(args.t3_logits, tokenizer)

    # 2. Interleave / Mix all domains so the student attempts to learn all simultaneously
    combined_dataset = concatenate_datasets([t1_dataset, t2_dataset, t3_dataset]).shuffle(seed=42)
    print(f"\n[Dataset] Total combined 3-Teacher training examples: {len(combined_dataset)}")
    print(f"  - Teacher 1 (PrimeVul)  : {len(t1_dataset)} examples")
    print(f"  - Teacher 2 (SEvenLLM)  : {len(t2_dataset)} examples")
    print(f"  - Teacher 3 (UNSW-NB15) : {len(t3_dataset)} examples")

    collator = DistillationDataCollator(tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=50,
        learning_rate=args.lr,
        logging_steps=5,
        num_train_epochs=args.epochs,
        save_strategy="epoch",
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        remove_unused_columns=False,
        report_to="none"
    )

    trainer = DistillationTrainer(
        alpha=args.alpha,
        temperature=args.temperature,
        model=model,
        args=training_args,
        train_dataset=combined_dataset,
        data_collator=collator,
    )

    print(f"\n[Train] Commencing joint 3-teacher distillation training for {args.epochs} epochs...")
    trainer.train()

    print(f"\n[Done] Training complete. Saving 3-Teacher baseline adapter to: {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Successfully saved unified student baseline!")


if __name__ == "__main__":
    main()
