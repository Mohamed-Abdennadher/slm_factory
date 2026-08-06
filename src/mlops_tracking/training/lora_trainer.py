"""
training/lora_trainer.py
------------------------
Configures PEFT (LoRA) and the Hugging Face Trainer for SLM finetuning.

Goal: Wrap the boilerplate of setting up Quantization (4-bit), LoRA adapters,
and the SFTTrainer into a single clean function.

Used by: finetuning_pipeline.py
"""
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

def setup_lora_trainer(
    model_id: str,
    output_dir: str,
    train_dataset,
    lora_params: dict,
    training_params: dict,
    quantization_params: dict,
) -> SFTTrainer:
    """
    Loads the base model in 4-bit, applies LoRA, and prepares the Trainer.
    """
    # 1. Setup Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # 2. Setup Quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quantization_params.get("load_in_4bit", True),
        bnb_4bit_quant_type=quantization_params.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=quantization_params.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=getattr(torch, quantization_params.get("bnb_4bit_compute_dtype", "bfloat16")),
    )
    
    # 3. Load Base Model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=getattr(torch, training_params.get("torch_dtype", "bfloat16")),
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    
    # 4. Apply LoRA Adapter
    peft_config = LoraConfig(
        r=lora_params.get("r", 16),
        lora_alpha=lora_params.get("lora_alpha", 32),
        lora_dropout=lora_params.get("lora_dropout", 0.05),
        target_modules=lora_params.get("target_modules", ["q_proj", "v_proj"]),
        bias=lora_params.get("bias", "none"),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    
    # 5. Training Arguments
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=training_params.get("batch_size", 4),
        gradient_accumulation_steps=training_params.get("gradient_accumulation_steps", 4),
        learning_rate=float(training_params.get("learning_rate", 2e-4)),
        logging_steps=training_params.get("logging_steps", 10),
        max_steps=training_params.get("max_steps", 100),
        save_steps=training_params.get("save_steps", 50),
        fp16=False,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to=["mlflow"], # Automatically logs to active MLflow run
    )
    
    # 6. SFT Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=training_params.get("max_seq_length", 1024),
        tokenizer=tokenizer,
        args=args,
    )
    
    return trainer
