from pydantic import BaseModel, Field
from typing import Optional, Dict, Any



class GenerateRequest(BaseModel):
    model_name: str = Field(..., description="The key of the model from configs/models.yaml (e.g., 'qwen2_5_coder_3b_gguf')")
    prompt: str = Field(..., description="The input prompt to send to the model")
    inference_params: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Optional overrides for inference parameters (temperature, max_tokens, etc.)"
    )
    json_schema: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional JSON Schema. If provided, the prompt is modified to request JSON and output is validated against this schema."
    )

class GenerateResponse(BaseModel):
    model_name: str
    generated_text: str