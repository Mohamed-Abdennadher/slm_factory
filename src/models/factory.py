from typing import Any, Dict
from .base import BaseModelWrapper
from .huggingface import HuggingFaceWrapper
from .api_client import APIServerWrapper

class ModelFactory:
    """
    Factory for instantiating the correct model wrapper based on configuration.
    """
    @staticmethod
    def get_model(config: Dict[str, Any]) -> BaseModelWrapper:
        """
        Creates and returns a model wrapper instance based on the 'backend' key in the config.
        
        Args:
            config: Model configuration dictionary (usually from models.yaml).
                    Must contain a 'backend' key (e.g., 'huggingface' or 'api_server').
                    
        Returns:
            An instantiated (but un-loaded) BaseModelWrapper subclass.
        """
        backend = config.get("backend")
        
        if not backend:
            # Default to HuggingFace if no backend is specified, for backwards compatibility
            backend = "huggingface"
            
        if backend == "huggingface":
            return HuggingFaceWrapper(config)
        elif backend == "api_server":
            return APIServerWrapper(config)
        else:
            raise ValueError(f"Unsupported backend: '{backend}'. Supported backends are: 'huggingface', 'api_server'.")
