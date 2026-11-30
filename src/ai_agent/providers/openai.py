"""OpenAI provider implementation."""
from typing import Dict, Any, Optional, List, Union
import tiktoken
from openai import OpenAI, AsyncOpenAI

from .base import BaseProvider, Message, ProviderResponse
from ..exceptions import ProviderError
from ..config import settings

class OpenAIProvider(BaseProvider):
    """Provider for OpenAI's API with support for chat completions and more."""
    
    # Available models and their context windows
    MODELS = {
        "gpt-4-turbo-preview": {"max_tokens": 128000, "input_cost": 0.01, "output_cost": 0.03},
        "gpt-4": {"max_tokens": 8192, "input_cost": 0.03, "output_cost": 0.06},
        "gpt-3.5-turbo": {"max_tokens": 4096, "input_cost": 0.0005, "output_cost": 0.0015},
    }
    
    def __init__(self, **kwargs):
        """Initialize the OpenAI provider."""
        super().__init__(**kwargs)
        self.api_key = settings.get_provider_api_key("openai")
        if not self.api_key:
            raise ProviderError("OpenAI API key not found in environment variables")
            
        self.client = OpenAI(api_key=self.api_key)
        self.async_client = AsyncOpenAI(api_key=self.api_key)
        self.default_model = kwargs.get("model", "gpt-4-turbo-preview")
        
        # Initialize tokenizer for the default model
        try:
            self.tokenizer = tiktoken.encoding_for_model(self.default_model)
        except KeyError:
            # Fallback to cl100k_base which works with most models
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    def get_available_models(self) -> List[str]:
        """Get a list of available OpenAI models."""
        return list(self.MODELS.keys())
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model."""
        if model_name in self.MODELS:
            return {
                "name": model_name,
                "provider": "openai",
                **self.MODELS[model_name]
            }
        return super().get_model_info(model_name)
    
    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        """Count the number of tokens in the given text."""
        try:
            if model and model != self.default_model:
                enc = tiktoken.encoding_for_model(model)
                return len(enc.encode(text))
            return len(self.tokenizer.encode(text))
        except Exception:
            # Fallback to base implementation
            return super().count_tokens(text, model)
    
    def _prepare_messages(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """Prepare messages for the OpenAI API."""
        messages = []
        
        # Add system prompt if provided
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        # Add chat history if provided
        if chat_history:
            messages.extend(self.format_chat_history(chat_history))
        
        # Add the current user message
        if prompt:
            messages.append({"role": "user", "content": prompt})
            
        return messages
    
    def generate(
        self, 
        prompt: str, 
        **kwargs
    ) -> Dict[str, Any]:
        """Generate a response using OpenAI's API.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional arguments including:
                - model: Model to use (default: gpt-4-turbo-preview)
                - temperature: Sampling temperature (0-2)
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
            messages = self._prepare_messages(
                prompt=prompt,
                system_prompt=kwargs.get("system_prompt"),
                chat_history=kwargs.get("chat_history")
            )
            
            # Call the API
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **{k: v for k, v in kwargs.items() 
                   if k in ['top_p', 'frequency_penalty', 'presence_penalty', 'stop']}
            )
            
            # Extract the response content
            content = response.choices[0].message.content or ""
            
            return {
                "content": content,
                "model": model,
                "provider": "openai",
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
                "raw_response": response.model_dump()
            }
            
        except Exception as e:
            raise ProviderError(f"OpenAI API error: {str(e)}")
    
    async def generate_async(
        self, 
        prompt: str, 
        **kwargs
    ) -> Dict[str, Any]:
        """Asynchronously generate a response using OpenAI's API."""
        try:
            model = kwargs.get("model", self.default_model)
            temperature = float(kwargs.get("temperature", 0.7))
            max_tokens = int(kwargs.get("max_tokens", 2000))
            
            # Prepare messages
            messages = self._prepare_messages(
                prompt=prompt,
                system_prompt=kwargs.get("system_prompt"),
                chat_history=kwargs.get("chat_history")
            )
            
            # Call the API asynchronously
            response = await self.async_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **{k: v for k, v in kwargs.items() 
                   if k in ['top_p', 'frequency_penalty', 'presence_penalty', 'stop']}
            )
            
            # Extract the response content
            content = response.choices[0].message.content or ""
            
            return {
                "content": content,
                "model": model,
                "provider": "openai",
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
                "raw_response": response.model_dump()
            }
            
        except Exception as e:
            raise ProviderError(f"OpenAI API async error: {str(e)}")
