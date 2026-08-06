from typing import Any, Dict
from .base import BaseModelWrapper

class HuggingFaceWrapper(BaseModelWrapper):
    """
    Wrapper for models loaded natively via Hugging Face Transformers.
    Ideal for fine-tuning or local in-memory inference.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        """Loads the model and tokenizer into memory using transformers."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")

        repo_id = self.config.get("repo_id")
        if not repo_id:
            raise ValueError("repo_id must be provided in config for HuggingFace models")

        # Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        
        # Build load parameters based on config
        load_kwargs = {
            "device_map": self.config.get("device_map", "auto"),
        }
        
        # Handle quantization if specified
        if "quantization" in self.config:
            try:
                from transformers import BitsAndBytesConfig
                import torch
                quant_config = self.config["quantization"]
                
                # Map string dtype to torch dtype
                compute_dtype = quant_config.get("bnb_4bit_compute_dtype", "float16")
                torch_dtype = getattr(torch, compute_dtype, torch.float16)
                
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=quant_config.get("load_in_4bit", False),
                    load_in_8bit=quant_config.get("load_in_8bit", False),
                    bnb_4bit_quant_type=quant_config.get("bnb_4bit_quant_type", "fp4"),
                    bnb_4bit_use_double_quant=quant_config.get("bnb_4bit_use_double_quant", False),
                    bnb_4bit_compute_dtype=torch_dtype,
                )
                load_kwargs["quantization_config"] = bnb_config
            except ImportError:
                print("Warning: bitsandbytes or torch not installed, ignoring quantization.")

        # Load Model
        self.model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)

    def generate(self, prompt: str, **kwargs) -> str:
        """Generates text using the loaded transformers model."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded before calling generate(). Call load() first.")

        # Merge config inference params with runtime kwargs
        inference_params = self.config.get("inference_params", {})
        merged_params = {**inference_params, **kwargs}
        
        # Prepare inputs
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        # Generate
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=merged_params.get("max_new_tokens", 256),
            temperature=merged_params.get("temperature", 0.7),
            top_p=merged_params.get("top_p", 0.9),
            do_sample=merged_params.get("do_sample", True),
            repetition_penalty=merged_params.get("repetition_penalty", 1.0)
        )
        
        # Decode output, skip the prompt tokens
        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
