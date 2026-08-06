import os
import yaml
import gc
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
import sys

# Ensure the src directory is in the path for module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


from pydantic.api_req_res import GenerateRequest, GenerateResponse
from models.factory import ModelFactory
from models.base import BaseModelWrapper

app = FastAPI(
    title="SLM Generation API", 
    description="API to generate text using various SLMs configured in configs/models.yaml"
)

# Load models config
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "models.yaml")

def load_config() -> dict:
    if not os.path.exists(CONFIG_PATH):
        print(f"Warning: Configuration file not found at {CONFIG_PATH}")
        return {}
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

# Global store for configs and loaded models
config_data = load_config()
generation_models_config = config_data.get("generation_models", {})

# Cache for loaded models to avoid loading them multiple times
# Note: Loading multiple HuggingFace models could exceed available VRAM
loaded_models: Dict[str, BaseModelWrapper] = {}



@app.get("/models", response_model=List[str])
async def list_models():
    """Returns a list of available model keys defined in the configuration."""
    return list(generation_models_config.keys())

@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """
    Generate text using a specified model.
    The model will be loaded into memory/connected to on the first request.
    """
    model_name = request.model_name
    
    if model_name not in generation_models_config:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found in configuration.")
    
    # Lazy load the model on first request
    if model_name not in loaded_models:
        model_cfg = generation_models_config[model_name]
        try:
            model = ModelFactory.get_model(model_cfg)
            model.load()
            loaded_models[model_name] = model
            print(f"Successfully loaded model: {model_name}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model '{model_name}': {str(e)}")
            
    model = loaded_models[model_name]
    
    try:
        # Override inference params if provided in the request
        kwargs = request.inference_params or {}
        
        # Inject schema into prompt if provided
        final_prompt = request.prompt
        if request.json_schema:
            schema_str = json.dumps(request.json_schema, indent=2)
            final_prompt = f"""You must respond ONLY with a valid JSON object that strictly obeys the following JSON schema:
```json
{schema_str}
```
Do not include any markdown formatting, explanations, or text outside the JSON object.

{request.prompt}"""

        generated_text = model.generate(prompt=final_prompt, **kwargs)
        
        # Validate structured output
        if request.json_schema:
            try:
                import jsonschema
                
                # Clean up potential markdown code blocks
                clean_text = generated_text.strip()
                if clean_text.startswith("```json"):
                    clean_text = clean_text[7:]
                elif clean_text.startswith("```"):
                    clean_text = clean_text[3:]
                if clean_text.endswith("```"):
                    clean_text = clean_text[:-3]
                clean_text = clean_text.strip()
                
                parsed_json = json.loads(clean_text)
                jsonschema.validate(instance=parsed_json, schema=request.json_schema)
                
                # Format back as a validated string
                generated_text = json.dumps(parsed_json)
                
            except ImportError:
                print("Warning: jsonschema package not installed. Skipping schema validation.")
            except json.JSONDecodeError as e:
                raise HTTPException(status_code=500, detail=f"Model failed to generate valid JSON: {str(e)}\nRaw output: {generated_text}")
            except Exception as e:
                # Catch jsonschema.exceptions.ValidationError safely
                raise HTTPException(status_code=500, detail=f"Model output failed schema validation: {str(e)}\nRaw output: {generated_text}")
        
        return GenerateResponse(
            model_name=model_name,
            generated_text=generated_text
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating text: {str(e)}")

@app.post("/clear_gpu")
async def clear_gpu():
    """
    Clears all loaded models from memory and empties the CUDA cache to free up VRAM.
    """
    # 1. Clear the dictionary of loaded models
    loaded_models.clear()
    
    # 2. Run Python's garbage collector to free unreferenced objects
    gc.collect()
    
    # 3. Empty the PyTorch CUDA cache (if torch is available)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            return {"message": "Models unloaded and GPU memory cleared successfully."}
        else:
            return {"message": "Models unloaded. CUDA is not available on this system."}
    except ImportError:
        return {"message": "Models unloaded. PyTorch is not installed, so CUDA cache was not explicitly cleared."}
