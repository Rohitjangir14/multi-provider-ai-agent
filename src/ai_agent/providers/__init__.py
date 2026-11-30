"""Provider factory for creating and managing AI providers."""
from typing import Any, Dict, List, Type, Union
from importlib import import_module
import logging

from .base import BaseProvider
from ..exceptions import ProviderError

logger = logging.getLogger(__name__)

class ProviderFactory:
    """Factory class for creating and managing AI providers."""
    
    # Built-in providers mapping
    PROVIDERS: Dict[str, Union[str, Type[BaseProvider]]] = {
        'openai': 'ai_agent.providers.openai.OpenAIProvider',
        'deepseek': 'ai_agent.providers.deepseek.DeepSeekProvider',
        'anthropic': 'ai_agent.providers.anthropic.AnthropicProvider',
        'groq': 'ai_agent.providers.groq.GroqProvider',
    }
    
    @classmethod
    def register_provider(
        cls, 
        name: str, 
        provider_class: Type[BaseProvider]
    ) -> None:
        """Register a new provider.
        
        Args:
            name: Short name for the provider (e.g., 'openai')
            provider_class: The provider class to register
            
        Raises:
            ValueError: If provider name is already registered
        """
        if name in cls.PROVIDERS:
            raise ValueError(f"Provider '{name}' is already registered")
            
        if not isinstance(provider_class, type) or not issubclass(provider_class, BaseProvider):
            raise TypeError(f"Provider {name} must be a subclass of BaseProvider")
        cls.PROVIDERS[name] = provider_class
        logger.info(f"Registered provider: {name} -> {cls.PROVIDERS[name]}")
    
    @classmethod
    def get_provider_class(
        cls, 
        name: str
    ) -> Type[BaseProvider]:
        """Get a provider class by name.
        
        Args:
            name: Name of the provider
            
        Returns:
            The provider class
            
        Raises:
            ProviderError: If the provider is not found or cannot be loaded
        """
        if name not in cls.PROVIDERS:
            raise ProviderError(f"Provider '{name}' not found. Available providers: {', '.join(cls.PROVIDERS.keys())}")
        
        registration = cls.PROVIDERS[name]
        if not isinstance(registration, str):
            return registration
        module_path, class_name = registration.rsplit('.', 1)
        
        try:
            module = import_module(module_path)
            provider_class = getattr(module, class_name)
            
            if not issubclass(provider_class, BaseProvider):
                raise TypeError(f"Provider {name} must be a subclass of BaseProvider")
                
            return provider_class
            
        except (ImportError, AttributeError) as e:
            raise ProviderError(f"Failed to load provider '{name}': {str(e)}")
    
    @classmethod
    def create(
        cls, 
        name: str, 
        **kwargs
    ) -> BaseProvider:
        """Create a provider instance.
        
        Args:
            name: Name of the provider to create
            **kwargs: Arguments to pass to the provider's constructor
            
        Returns:
            An instance of the provider
            
        Raises:
            ProviderError: If the provider cannot be created
        """
        try:
            provider_class = cls.get_provider_class(name)
            return provider_class(**kwargs)
        except Exception as e:
            raise ProviderError(f"Failed to create provider '{name}': {str(e)}")
    
    @classmethod
    def get_available_providers(cls) -> List[str]:
        """Get a list of available provider names.
        
        Returns:
            List of provider names that can be instantiated
        """
        available = []
        for name in cls.PROVIDERS:
            try:
                cls.get_provider_class(name)
                available.append(name)
            except Exception as e:
                logger.debug(f"Provider '{name}' is not available: {str(e)}")
        return available
    
    @classmethod
    def get_provider_info(cls, name: str) -> Dict[str, Any]:
        """Get information about a provider.
        
        Args:
            name: Name of the provider
            
        Returns:
            Dictionary with provider information
        """
        try:
            provider_class = cls.get_provider_class(name)
            return {
                'name': name,
                'class': provider_class.__name__,
                'module': provider_class.__module__,
                'available': True,
                'models': getattr(provider_class, 'get_available_models', lambda: [])()
            }
        except Exception as e:
            return {
                'name': name,
                'available': False,
                'error': str(e)
            }

# Create aliases for backward compatibility
get_provider = ProviderFactory.create
get_provider_class = ProviderFactory.get_provider_class
register_provider = ProviderFactory.register_provider
get_available_providers = ProviderFactory.get_available_providers
get_provider_info = ProviderFactory.get_provider_info
