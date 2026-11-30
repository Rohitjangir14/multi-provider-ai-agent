"""Configuration settings for the AI Agent."""
import os
import json
import logging
from typing import Dict, List, Optional, Any, Union, Tuple, Set
from pathlib import Path
from dataclasses import dataclass, field, asdict
from enum import Enum
import platform
import tempfile

from dotenv import load_dotenv
from pydantic.v1 import BaseModel, BaseSettings, Field, validator

from .exceptions import ConfigurationError

logger = logging.getLogger(__name__)

class ProviderConfig(BaseModel):
    """Configuration for an AI provider."""
    name: str = Field(..., description="Name of the provider (e.g., 'openai', 'anthropic')")
    api_key: Optional[str] = Field(None, description="API key for the provider")
    enabled: bool = Field(True, description="Whether the provider is enabled")
    priority: int = Field(0, description="Priority for fallback (lower number = higher priority)")
    models: List[str] = Field(default_factory=list, description="List of available models")
    config: Dict[str, Any] = Field(default_factory=dict, description="Provider-specific configuration")
    
    class Config:
        extra = "ignore"
        validate_assignment = True
    
    @validator('api_key', pre=True, always=True)
    def validate_api_key(cls, v, values):
        """Validate API key and try to get from environment if not provided."""
        if v is not None:
            return v
            
        # Try to get from environment
        provider_name = values.get('name', '').upper()
        if not provider_name:
            return None
            
        env_var = f"{provider_name}_API_KEY"
        return os.getenv(env_var)


class KnowledgeBaseConfig(BaseModel):
    """Configuration for the knowledge base."""
    enabled: bool = Field(True, description="Whether the knowledge base is enabled")
    path: Optional[Path] = Field(None, description="Path to store the knowledge base")
    chunk_size: int = Field(1000, description="Default chunk size for text splitting")
    chunk_overlap: int = Field(200, description="Overlap between chunks")
    embedding_model: str = Field("text-embedding-3-small", description="Default embedding model")
    max_tokens: int = Field(8192, description="Maximum tokens per chunk")
    persist: bool = Field(True, description="Whether to persist the knowledge base to disk")
    
    class Config:
        arbitrary_types_allowed = True
        json_encoders = {
            Path: str
        }
    
    @validator('path')
    def validate_path(cls, v):
        """Ensure the knowledge base path exists."""
        if v is None:
            return None
        v = Path(v).expanduser().absolute()
        v.mkdir(parents=True, exist_ok=True)
        return v


class CacheConfig(BaseModel):
    """Configuration for caching."""
    enabled: bool = Field(True, description="Whether caching is enabled")
    path: Optional[Path] = Field(None, description="Path to store cache files")
    ttl: int = Field(3600, description="Default time-to-live for cache entries (seconds)")
    max_size: int = Field(1024 * 1024 * 1024, description="Maximum cache size in bytes")
    
    class Config:
        arbitrary_types_allowed = True
        json_encoders = {
            Path: str
        }
    
    @validator('path')
    def validate_path(cls, v):
        """Ensure the cache path exists."""
        if v is None:
            return None
        v = Path(v).expanduser().absolute()
        v.mkdir(parents=True, exist_ok=True)
        return v


class LoggingConfig(BaseModel):
    """Configuration for logging."""
    level: str = Field("INFO", description="Logging level")
    path: Optional[Path] = Field(None, description="Path to log file (if None, logs to stderr)")
    format: str = Field(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format string"
    )
    max_size: int = Field(10 * 1024 * 1024, description="Maximum log file size in bytes")
    backup_count: int = Field(5, description="Number of backup log files to keep")
    
    class Config:
        arbitrary_types_allowed = True
        json_encoders = {
            Path: str
        }
    
    @validator('level')
    def validate_level(cls, v):
        """Validate logging level."""
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Invalid log level: {v}")
        return v
    
    @validator('path')
    def validate_path(cls, v):
        """Ensure log directory exists."""
        if v is not None:
            v = Path(v).expanduser().absolute()
            v.parent.mkdir(parents=True, exist_ok=True)
        return v


class Settings(BaseSettings):
    """Global settings for the AI Agent."""
    
    # Core settings
    debug: bool = Field(False, description="Enable debug mode")
    environment: str = Field("development", description="Runtime environment (development, staging, production)")
    
    # Provider configurations
    providers: Dict[str, ProviderConfig] = Field(
        default_factory=dict,
        description="Configuration for AI providers"
    )
    
    # Default providers to use (in order of priority)
    default_providers: List[str] = Field(
        default_factory=lambda: ["openai"],
        description="List of default provider names in order of priority"
    )
    
    # Knowledge base configuration
    knowledge_base: KnowledgeBaseConfig = Field(
        default_factory=KnowledgeBaseConfig,
        description="Knowledge base configuration"
    )
    
    # Cache configuration
    cache: CacheConfig = Field(
        default_factory=CacheConfig,
        description="Cache configuration"
    )
    
    # Logging configuration
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Logging configuration"
    )
    
    # Request settings
    request_timeout: int = Field(60, description="Default request timeout in seconds")
    max_retries: int = Field(3, description="Maximum number of retries for failed requests")
    
    # Paths
    config_dir: Path = Field(default_factory=lambda: Path.home() / ".config" / "ai_agent")
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".local" / "share" / "ai_agent")
    temp_dir: Path = Field(default_factory=lambda: Path(tempfile.gettempdir()) / "ai_agent")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        env_nested_delimiter = "__"
        case_sensitive = False
        env_prefix = "AI_AGENT_"
        arbitrary_types_allowed = True
        json_encoders = {
            Path: str
        }
    
    def __init__(self, **data):
        """Initialize settings with default paths and load from environment."""
        super().__init__(**data)
        
        # Ensure directories exist
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Set default paths if not configured
        if not hasattr(self, 'knowledge_base') or not self.knowledge_base.path:
            self.knowledge_base.path = self.data_dir / "knowledge"
        
        if not hasattr(self, 'cache') or not self.cache.path:
            self.cache.path = self.data_dir / "cache"
        
        # Ensure knowledge base and cache directories exist
        self.knowledge_base.path.mkdir(parents=True, exist_ok=True)
        self.cache.path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_env(cls, env_file: Optional[Union[str, Path]] = None) -> 'Settings':
        """Load settings from environment variables and .env file."""
        if env_file is not None:
            load_dotenv(env_file)
        else:
            load_dotenv()
        
        return cls()
    
    def save(self, path: Optional[Path] = None) -> None:
        """Save settings to a JSON file."""
        if path is None:
            path = self.config_dir / "settings.json"
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            provider_secrets = {name: {'api_key'} for name in self.providers}
            f.write(self.json(indent=2, ensure_ascii=False, exclude={'providers': provider_secrets}))
    
    @classmethod
    def load(cls, path: Optional[Path] = None) -> 'Settings':
        """Load settings from a JSON file."""
        if path is None:
            path = Path.home() / ".config" / "ai_agent" / "settings.json"
        
        if not path.exists():
            return cls()
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return cls(**data)
    
    def get_provider(self, name: str) -> Optional[ProviderConfig]:
        """Get provider configuration by name."""
        return self.providers.get(name.lower())
    
    def get_provider_api_key(self, name: str) -> Optional[str]:
        """Get API key for a provider."""
        provider = self.get_provider(name)
        return (provider.api_key if provider else None) or os.getenv(f"{name.upper()}_API_KEY")
    
    def get_enabled_providers(self) -> List[ProviderConfig]:
        """Get list of enabled providers sorted by priority."""
        return sorted(
            [p for p in self.providers.values() if p.enabled],
            key=lambda x: x.priority
        )


# Initialize settings from environment variables on import
settings = Settings.from_env()
