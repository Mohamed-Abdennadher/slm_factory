import json
import os
import sys
import torch
from llama_cpp import Llama

# ==========================================
# 1. WINDOWS DLL FIX
# ==========================================
cuda_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
if os.path.exists(cuda_path):
    os.add_dll_directory(cuda_path)
    os.environ["PATH"] = cuda_path + os.pathsep + os.environ["PATH"]

# ==========================================
# 2. SETUP PATHS & MODEL
# ==========================================
MODEL_PATH = r"D:\llamacpp\models\qwen2.5-coder-3b.gguf"

print("--- Initializing Qwen 2.5 Coder 3B on RTX 3050 ---")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_gpu_layers=-1, 
    n_batch=512,
    verbose=False
)

# ==========================================
# 3. PROMPT & GENERATION
# ==========================================

SYSTEM_PROMPT = """You are a Python data visualization expert. 
Provide ONLY the Python code. Do NOT use markdown code fences like ```python. 
Start directly with 'import'."""

def generate_visualization_code(json_data: dict | str) -> str:
    if isinstance(json_data, dict):
        data_str = json.dumps(json_data, indent=2)
    else:
        data_str = json_data
        
    prompt = f"Data:\n{data_str}\n\nWrite the matplotlib code to visualize this. Start with import."
    
    # --- THE FIX IS HERE ---
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        max_tokens=1500,
        temperature=0.1,
        # 1. We removed the "```" stop tokens that were killing the start of the code.
        # 2. We add a frequency penalty to keep it from looping.
        frequency_penalty=0.5, 
    )
    
    code = response["choices"][0]["message"]["content"]
    
    # 3. If the model STILL uses fences, we clean them here instead of using 'stop'
    code = code.replace("```python", "").replace("```", "").strip()
        
    return code

# ==========================================
# 4. TEST SCENARIO
# ==========================================

if __name__ == "__main__":
    sample_db_data = {
    "title": "Cloud Infrastructure Cost Breakdown",
    "data": [
        {"service": "Compute (EC2)", "cost": 4500},
        {"service": "Storage (S3)", "cost": 1200},
        {"service": "Database (RDS)", "cost": 2300},
        {"service": "Networking", "cost": 800},
        {"service": "Security", "cost": 500}
    ]
}
    
    print("\n[Generating Visualization Code...]")
    generated_code = generate_visualization_code(sample_db_data)
    
    if not generated_code:
        print("ERROR: Model produced no output.")
    else:
        print("\n" + "="*50)
        print("OUTPUT PYTHON CODE:")
        print("="*50)
        print(generated_code)
        print("="*50)