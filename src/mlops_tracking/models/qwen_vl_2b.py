import os
import base64
import io
import sys
from PIL import Image
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler

# 1. WINDOWS DLL FIX (Crucial for your RTX 3050)
cuda_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
if os.path.exists(cuda_path):
    os.add_dll_directory(cuda_path)
    os.environ["PATH"] = cuda_path + os.pathsep + os.environ["PATH"]

# 2. SETUP PATHS
model_path = r"D:\llamacpp\models\qwen2-vl-2b.gguf"
mmproj_path = r"D:\llamacpp\models\qwen2-vl-mmproj.gguf"
image_path = r"C:\Users\Mohamed\Pictures\Screenshots\Screenshot 2026-07-13 082512.png"

# 3. INITIALIZE THE MODEL (This creates the 'llm' variable)
print("--- Initializing Model ---")
chat_handler = Llava15ChatHandler(clip_model_path=mmproj_path, verbose=False)

# We define 'llm' here globally so functions can see it
llm = Llama(
    model_path=model_path,
    chat_handler=chat_handler,
    n_ctx=4096,
    n_gpu_layers=-1, 
    n_batch=512,
    verbose=False
)

# 4. HELPERS
def prepare_image(path):
    img = Image.open(path).convert("RGB")
    # Using 896 to ensure the model sees small numbers clearly
    max_dim = 896 
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_str}"

# 5. EXTRACTION FUNCTION
def run_json_extraction(img_p):
    data_url = prepare_image(img_p)
    
    # We guide the model by starting the JSON list and first object
    prompt = """Extract the chart data into a JSON list.
JSON Format: [{"category": "string", "value": number}]
JSON Output:
[
  {""" 

    print("Analyzing... (High Res Mode)")
    
    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }
        ],
        max_tokens=1024,
        temperature=0,          # Greedy for data accuracy
        repeat_penalty=1.5,     # Prevents the "Montants investis" loop
        stop=["]", "USER:"]     # Stop as soon as the JSON list closes
    )
    
    content = response["choices"][0]["message"]["content"]
    
    # Re-wrap the result into valid JSON
    return "[ \n  {" + content + ("]" if not content.strip().endswith("]") else "")

# 6. EXECUTION
if __name__ == "__main__":
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
    else:
        result = run_json_extraction(image_path)
        print("\n--- FINAL JSON OUTPUT ---")
        print(result)