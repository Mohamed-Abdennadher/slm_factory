"""
datasets/dataset_builder.py
---------------------------
Prepares JSONL datasets for LoRA finetuning using Hugging Face datasets.

Goal: Load a dataset and apply the correct chat template (e.g., Llama 3 or Qwen)
so the model learns the correct prompt structure during training.

Used by: finetuning_pipeline.py
"""
import copy
from datasets import load_dataset, Dataset
from transformers import PreTrainedTokenizerBase

def format_chat_template(example: dict, tokenizer: PreTrainedTokenizerBase) -> dict:
    """
    Applies the tokenizer's chat_template to the instruction and response.
    Expects example to have 'instruction' and 'output' (and optionally 'input' context).
    """
    messages = []
    
    # System prompt can be added if needed, but we stick to user/assistant
    user_content = example.get("instruction", "")
    if example.get("input"):
        user_content += f"\n\nContext:\n{example['input']}"
        
    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": example.get("output", "")})
    
    # Apply template, generating the formatted string
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    
    return {"text": text}

def load_and_prepare_dataset(
    data_path: str,
    tokenizer: PreTrainedTokenizerBase,
    split: str = "train"
) -> Dataset:
    """
    Loads a JSONL dataset and formats it with the tokenizer's chat template.
    The returned dataset will have a 'text' column for causal LM training.
    """
    dataset = load_dataset("json", data_files={split: data_path}, split=split)
    
    # Map the formatting function over the dataset
    formatted_dataset = dataset.map(
        lambda x: format_chat_template(x, tokenizer),
        num_proc=4,
        remove_columns=dataset.column_names
    )
    return formatted_dataset
