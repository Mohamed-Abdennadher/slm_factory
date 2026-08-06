"""
pipelines/finetuning_pipeline.py
--------------------------------
Main entry point for LoRA fine-tuning runs.

Goal: Ties everything together. Loads configs, starts the MLflow run,
prepares the dataset, trains the model, and logs everything.

Usage:
    python pipelines/finetuning_pipeline.py --model_key qwen2_5_3b_instruct
"""
import argparse
import os

from mlops_tracking import (
    get_logger,
    get_model_config,
    setup_mlflow,
    start_run,
    log_params_flat,
)
from mlops_tracking.datasets.dataset_builder import load_and_prepare_dataset
from mlops_tracking.training.lora_trainer import setup_lora_trainer

log = get_logger(__name__)

def main(model_key: str, data_path: str):
    log.info("Starting Finetuning Pipeline for %s", model_key)
    
    # 1. Load Configurations
    model_cfg = get_model_config(model_key, category="generation_models")
    
    # We define some training params here or pull them from config. 
    # For simplicity, we define a dictionary of default training hyperparameters.
    training_params = {
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "max_steps": 100,
        "max_seq_length": 512,
        "torch_dtype": model_cfg.get("torch_dtype", "bfloat16")
    }

    # 2. Setup MLflow 
    setup_mlflow("lora_finetuning")
    
    run_name = f"finetune_{model_key}"
    extra_tags = {"model_key": model_key, "dataset": os.path.basename(data_path)}
    
    with start_run(task="lora_finetuning", run_name=run_name, extra_tags=extra_tags) as run:
        log.info("MLflow run active. Logging parameters...")
        
        # Log all configuration blocks
        log_params_flat({"lora_params": model_cfg.get("lora_params", {})})
        log_params_flat({"quantization": model_cfg.get("quantization", {})})
        log_params_flat({"training_params": training_params})
        
        # 3. Load & Prepare Dataset
        log.info("Preparing dataset from %s...", data_path)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["repo_id"], trust_remote_code=True)
        train_dataset = load_and_prepare_dataset(data_path, tokenizer, split="train")
        
        # 4. Setup Trainer
        output_dir = f"outputs/lora_{model_key}"
        log.info("Setting up SFTTrainer (output_dir=%s)...", output_dir)
        trainer = setup_lora_trainer(
            model_id=model_cfg["repo_id"],
            output_dir=output_dir,
            train_dataset=train_dataset,
            lora_params=model_cfg.get("lora_params", {}),
            training_params=training_params,
            quantization_params=model_cfg.get("quantization", {}),
        )
        
        # 5. Train
        log.info("Starting training...")
        trainer.train()
        
        # 6. Save Adapter
        log.info("Training complete! Saving LoRA adapters...")
        trainer.model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        log.info("Pipeline finished successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", type=str, default="qwen2_5_1_5b_instruct", help="Model key from models.yaml")
    # For now, pointing to a dummy JSONL. You will need to provide your real dataset path here!
    parser.add_argument("--data_path", type=str, default="data/raw/finetune_sample.jsonl", help="Path to JSONL data")
    args = parser.parse_args()
    
    main(args.model_key, args.data_path)
