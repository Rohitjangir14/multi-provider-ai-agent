"""Base provider interface."""
from abc import ABC, abstractmethod
import asyncio
from typing import Dict, Any, Optional, List, Union, Literal, TypedDict

# Type definitions for better type hints
class Message(TypedDict):
    """A message in a chat conversation."""
    role: Literal["system", "user", "assistant"]
    content: str

class ProviderResponse(TypedDict):
    """Standardized response format from providers."""
    content: str
    model: str
    provider: str
    usage: Dict[str, int]
    raw_response: Dict[str, Any]

class BaseProvider(ABC):
    """Abstract base class for all AI providers."""
    
    def __init__(self, **kwargs):
        """Initialize the provider with common settings.
        
        Args:
            **kwargs: Provider-specific configuration
        """
        self.config = kwargs
    
    @abstractmethod
    def generate(
        self, 
        prompt: str, 
        **kwargs
    ) -> ProviderResponse:
        """Generate a response from the provider.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional arguments including:
                - model: Model to use
                - temperature: Sampling temperature (0-1)
                - max_tokens: Maximum number of tokens to generate
                - system_prompt: Optional system prompt
                - chat_history: Optional list of previous messages
                
        Returns:
            Dictionary containing the response and metadata
        """
        pass
    
    async def generate_async(
        self, 
        prompt: str, 
        **kwargs
    ) -> ProviderResponse:
        """Asynchronously generate a response.
        
        By default, this just calls the synchronous version.
        Providers can override this for true async support.
        """
        return await asyncio.to_thread(self.generate, prompt, **kwargs)
    
    def get_available_models(self) -> List[str]:
        """Get a list of available models from this provider.
        
        Returns:
            List of model names
        """
        return []
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with model information
        """
        return {"name": model_name, "provider": self.__class__.__name__}
    
    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        """Count the number of tokens in the given text.
        
        Args:
            text: Input text
            model: Optional model name for tokenization rules
            
        Returns:
            Number of tokens
        """
        # Default implementation returns an approximation
        # Providers should override this for accurate counts
        return len(text.split()) // 4  # Rough approximation
    
    def format_chat_history(
        self, 
        history: List[Dict[str, str]]
    ) -> List[Message]:
        """Format chat history for the provider's API.
        
        Args:
            history: List of message dicts with 'role' and 'content' keys
            
        Returns:
            Formatted messages for the provider
        """
        return [
            {"role": msg.get("role", "user"), "content": msg.get("content", "")}
            for msg in history
        ]
    
    @property
    def name(self) -> str:
        """Return the name of the provider."""
        return self.__class__.__name__.replace('Provider', '').lower()
    
    def _prepare_messages(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        chat_history: Optional[list] = None
    ) -> list:
        """Prepare messages in the format expected by chat models.
        
        Args:
            prompt: The user's prompt
            system_prompt: Optional system prompt
            chat_history: Optional chat history
            
        Returns:
            List of message dictionaries
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
            
        if chat_history:
            messages.extend(chat_history)
            
        messages.append({"role": "user", "content": prompt})
        return messages
