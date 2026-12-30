import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class CyberAgentStub:
    """
    A lightweight wrapper around the vanilla student model (Qwen/Qwen2.5-1.5B-Instruct)
    designed to be evaluated zero-shot without fine-tuning or distillation.
    
    This acts as the Phase 1 vanilla baseline.
    """
    def __init__(self, model_id="Qwen/Qwen2.5-1.5B-Instruct", device="cuda"):
        print(f"Initializing Vanilla Evaluation Stub with base model: {model_id}")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto" if self.device == "cuda" else None,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True,
        )
        self.model.eval()
        print("Vanilla student stub initialization complete.")

    def generate_response(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.1) -> str:
        """
        Standard generation interface for zero-shot vanilla student benchmarking.
        """
        messages = [
            {"role": "system", "content": "You are an expert cybersecurity agent. Provide precise, actionable technical analysis."},
            {"role": "user", "content": prompt}
        ]
        
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=(temperature > 0),
                pad_token_id=self.tokenizer.pad_token_id
            )
            
        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response.strip()

# =====================================================================
# Example usage for Google Colab testing:
# =====================================================================
if __name__ == "__main__":
    agent = CyberAgentStub()
    
    test_prompt = "Classify the following C function as vulnerable or benign:\n\nvoid copy(char *s) { char b[64]; strcpy(b, s); }"
    print(f"\n[USER]: {test_prompt}")
    
    response = agent.generate_response(test_prompt)
    print(f"\n[AGENT]:\n{response}")
