from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

class BaseModelWrapper(ABC):
    """
    Abstract base class for all model wrappers.
    Defines the standard interface for interacting with models regardless of backend.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def load(self) -> None:
        """Loads the model into memory or verifies connection to a server."""
        pass

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generates text from a given prompt.
        
        Args:
            prompt: The input text.
            **kwargs: Additional generation parameters (temperature, max_tokens, etc.)
            
        Returns:
            The generated string.
        """
        pass
