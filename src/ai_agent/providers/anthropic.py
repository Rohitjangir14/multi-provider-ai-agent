"""Anthropic provider implementation."""
from typing import Dict, Any, Optional, List
import anthropic

from .base import BaseProvider
from ..exceptions import ProviderError
from ..config import settings

class AnthropicProvider(BaseProvider):
    """Provider for Anthropic's Claude models."""
    
    def __init__(self, **kwargs):
        """Initialize the Anthropic provider."""
        super().__init__(**kwargs)
        self.api_key = settings.get_provider_api_key("anthropic")
        if not self.api_key:
            raise ProviderError("Anthropic API key not found in environment variables")
            
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.default_model = kwargs.get("model", "claude-3-opus-20240229")
    
    def generate(
        self, 
        prompt: str, 
        **kwargs
    ) -> Dict[str, Any]:
        """Generate a response using Anthropic's API.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional arguments including:
                - model: Model to use (default: claude-3-opus-20240229)
                - temperature: Sampling temperature (0-1)
                - max_tokens: Maximum number of tokens to generate
                - system_prompt: Optional system prompt
                - chat_history: Optional chat history
                
        Returns:
            Dictionary containing the response and metadata
        """
        try:
            model = kwargs.get("model", self.default_model)
            temperature = float(kwargs.get("temperature", 0.7))
            max_tokens = int(kwargs.get("max_tokens", 2000))
            
            # Prepare messages
            messages = []
            
            # Add system prompt if provided
            if "system_prompt" in kwargs:
                messages.append({"role": "user", "content": kwargs["system_prompt"]})
                messages.append({"role": "assistant", "content": "Understood."})
            
            # Add chat history if provided
            if "chat_history" in kwargs:
                messages.extend(kwargs["chat_history"])
            
            # Add the current user message
            messages.append({"role": "user", "content": prompt})
            
            # Call the API
            response = self.client.messages.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **{k: v for k, v in kwargs.items() 
                   if k in ['top_p', 'top_k', 'stop_sequences']}
            )
            
            # Extract the response content
            content = ""
            if response.content and len(response.content) > 0:
                content = response.content[0].text
            
            return {
                "content": content,
                "model": model,
                "provider": "anthropic",
                "usage": {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                "raw_response": response.model_dump()
            }
            
        except Exception as e:
            raise ProviderError(f"Anthropic API error: {str(e)}")
