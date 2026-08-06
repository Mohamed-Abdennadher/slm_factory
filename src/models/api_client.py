from typing import Any, Dict
from .base import BaseModelWrapper

class APIServerWrapper(BaseModelWrapper):
    """
    Wrapper for models hosted behind an OpenAI-compatible API server 
    (like llama.cpp server, vLLM, or Ollama).
    Ideal for inference, evals, and separating compute from application logic.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.client = None
        self.model_name = self.config.get("model_name", "default")

    def load(self) -> None:
        """Verifies the connection to the API server."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")

        base_url = self.config.get("base_url", "http://localhost:8000/v1")
        # Local servers usually don't need a real API key, but the client requires one to be set
        api_key = self.config.get("api_key", "sk-local-dev") 

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        
        # Verify connection by attempting to list models
        try:
            self.client.models.list()
        except Exception as e:
            raise ConnectionError(f"Could not connect to API server at {base_url}. Error: {str(e)}")

    def generate(self, prompt: str, **kwargs) -> str:
        """Generates text by making a request to the API server."""
        if self.client is None:
            raise RuntimeError("API client not initialized. Call load() first.")

        # Merge config inference params with runtime kwargs
        inference_params = self.config.get("inference_params", {})
        merged_params = {**inference_params, **kwargs}
        
        # Standard OpenAI completion parameters mapping
        completion_params = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
        }
        
        # Add optional params if they exist
        if "max_new_tokens" in merged_params:
            completion_params["max_tokens"] = merged_params["max_new_tokens"]
        if "max_tokens" in merged_params:
            completion_params["max_tokens"] = merged_params["max_tokens"]
        if "temperature" in merged_params:
            completion_params["temperature"] = merged_params["temperature"]
        if "top_p" in merged_params:
            completion_params["top_p"] = merged_params["top_p"]
        if "frequency_penalty" in merged_params:
            completion_params["frequency_penalty"] = merged_params["frequency_penalty"]
        if "presence_penalty" in merged_params:
            completion_params["presence_penalty"] = merged_params["presence_penalty"]
        if "stop_sequences" in merged_params:
            completion_params["stop"] = merged_params["stop_sequences"]

        # Custom params supported by local servers (llama.cpp, vLLM) 
        # but not part of the standard OpenAI schema need to go in extra_body
        extra_body = {}
        if "top_k" in merged_params:
            extra_body["top_k"] = merged_params["top_k"]
            
        if extra_body:
            completion_params["extra_body"] = extra_body

        response = self.client.chat.completions.create(**completion_params)
        
        if hasattr(response, "usage") and response.usage:
            self.last_usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        else:
            self.last_usage = None
            
        return response.choices[0].message.content
