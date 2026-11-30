"""Groq provider implementation."""
from typing import Dict, Any, Optional, List
import groq

from .base import BaseProvider
from ..exceptions import ProviderError
from ..config import settings

class GroqProvider(BaseProvider):
    """Provider for Groq's API with support for various models."""
    
    def __init__(self, **kwargs):
        """Initialize the Groq provider."""
        super().__init__(**kwargs)
        self.api_key = settings.get_provider_api_key("groq")
        if not self.api_key:
            raise ProviderError("Groq API key not found in environment variables")
            
        self.client = groq.Client(api_key=self.api_key)
        self.default_model = kwargs.get("model", "mixtral-8x7b-32768")
    
    def generate(
        self, 
        prompt: str, 
        **kwargs
    ) -> Dict[str, Any]:
        """Generate a response using Groq's API.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional arguments including:
                - model: Model to use (default: mixtral-8x7b-32768)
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
                messages.append({"role": "system", "content": kwargs["system_prompt"]})
            
            # Add chat history if provided
            if "chat_history" in kwargs:
                messages.extend(kwargs["chat_history"])
            
            # Add the current user message
            messages.append({"role": "user", "content": prompt})
            
            # Call the API
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **{k: v for k, v in kwargs.items() 
                   if k in ['top_p', 'stop']}
            )
            
            # Extract the response content
            content = response.choices[0].message.content
            
            return {
                "content": content,
                "model": model,
                "provider": "groq",
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
                "raw_response": response.model_dump()
            }
            
        except Exception as e:
            raise ProviderError(f"Groq API error: {str(e)}")
