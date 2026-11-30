"""Custom exceptions for the AI Agent."""

class AIAgentError(Exception):
    """Base exception for AI Agent errors."""
    pass

class ProviderError(AIAgentError):
    """Error related to AI providers."""
    pass

class ConfigurationError(AIAgentError):
    """Error in configuration."""
    pass

class KnowledgeBaseError(AIAgentError):
    """Error related to the knowledge base."""
    pass
