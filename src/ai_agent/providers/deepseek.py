"""DeepSeek provider implementation."""
from typing import Dict, Any, Optional, List
import aiohttp
import json
import time

from .base import BaseProvider, Message, ProviderResponse
from ..exceptions import ProviderError
from ..config import settings

class DeepSeekProvider(BaseProvider):
    """Provider for DeepSeek's API with support for chat completions and streaming."""
    
    BASE_URL = "https://api.deepseek.com/v1"
    
    # Available DeepSeek models and their specifications
    MODELS = {
        "deepseek-chat": {"max_tokens": 32000, "supports_streaming": True},
        "deepseek-coder": {"max_tokens": 16000, "supports_streaming": True},
    }
    
    def __init__(self, **kwargs):
        """Initialize the DeepSeek provider."""
        super().__init__(**kwargs)
        self.api_key = settings.get_provider_api_key("deepseek")
        if not self.api_key:
            raise ProviderError("DeepSeek API key not found in environment variables")
            
        self.default_model = kwargs.get("model", "deepseek-chat")
        self.session = None  # Will be initialized on first use
        self.async_session = None
        self._last_request_time = 0
        self._rate_limit_delay = 0.1  # 100ms between requests
    
    def get_available_models(self) -> List[str]:
        """Get a list of available DeepSeek models."""
        return list(self.MODELS.keys())
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model."""
        if model_name in self.MODELS:
            return {
                "name": model_name,
                "provider": "deepseek",
                **self.MODELS[model_name]
            }
        return super().get_model_info(model_name)
    
    def _ensure_session(self):
        """Ensure we have a requests session."""
        if self.session is None:
            import requests
            self.session = requests.Session()
            self.session.headers.update({
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json"
            })
    
    async def _ensure_async_session(self):
        """Ensure we have an aiohttp session."""
        if self.async_session is None or self.async_session.closed:
            self.async_session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json"
                },
                timeout=aiohttp.ClientTimeout(total=300)  # 5 minute timeout
            )
    
    def _rate_limit(self):
        """Enforce rate limiting."""
        now = time.time()
        time_since_last = now - self._last_request_time
        if time_since_last < self._rate_limit_delay:
            time.sleep(self._rate_limit_delay - time_since_last)
        self._last_request_time = time.time()
    
    def _make_request(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make a synchronous request to the DeepSeek API with rate limiting."""
        self._ensure_session()
        self._rate_limit()
        
        url = f"{self.BASE_URL}/{endpoint.lstrip('/')}"
        
        try:
            response = self.session.post(
                url,
                json=payload,
                timeout=60  # 60 second timeout
            )
            response.raise_for_status()
            return response.json()
            
        except Exception as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_data = e.response.json()
                    error_msg = error_data.get('error', {}).get('message', str(e))
                except:
                    error_msg = e.response.text or str(e)
            raise ProviderError(f"DeepSeek API request failed: {error_msg}")
    
    async def _make_async_request(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make an asynchronous request to the DeepSeek API with rate limiting."""
        await self._ensure_async_session()
        
        # Simple rate limiting for async
        now = time.time()
        time_since_last = now - self._last_request_time
        if time_since_last < self._rate_limit_delay:
            await asyncio.sleep(self._rate_limit_delay - time_since_last)
        self._last_request_time = time.time()
        
        url = f"{self.BASE_URL}/{endpoint.lstrip('/')}"
        
        try:
            async with self.async_session.post(url, json=payload) as response:
                response.raise_for_status()
                return await response.json()
                
        except Exception as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_data = await e.response.json()
                    error_msg = error_data.get('error', {}).get('message', str(e))
                except:
                    error_msg = await e.response.text() or str(e)
            raise ProviderError(f"DeepSeek API async request failed: {error_msg}")
    
    def _prepare_messages(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """Prepare messages for the DeepSeek API."""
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
        """Generate a response using DeepSeek's API.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional arguments including:
                - model: Model to use (default: deepseek-chat)
                - temperature: Sampling temperature (0-1)
                - max_tokens: Maximum number of tokens to generate
                - system_prompt: Optional system prompt
                - chat_history: Optional chat history
                
        Returns:
            Dictionary containing the response and metadata
        """
        try:
            model = kwargs.get("model", self.default_model)
            if model not in self.MODELS:
                raise ProviderError(f"Unsupported model: {model}")
                
            temperature = float(kwargs.get("temperature", 0.7))
            max_tokens = min(
                int(kwargs.get("max_tokens", 2000)),
                self.MODELS[model]["max_tokens"]
            )
            
            # Prepare messages
            messages = self._prepare_messages(
                prompt=prompt,
                system_prompt=kwargs.get("system_prompt"),
                chat_history=kwargs.get("chat_history")
            )
            
            # Prepare the request payload
            payload = {
                "model": model,
                "provider": "deepseek",
                "usage": response_data.get("usage", {}),
                "raw_response": response_data
            }
            
        except Exception as e:
            raise ProviderError(f"DeepSeek API error: {str(e)}")
