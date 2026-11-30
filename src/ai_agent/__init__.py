"""
AI Agent - An intelligent assistant that consults multiple AI services.
"""

from .agent import AIAgent
from .config import settings
from .exceptions import AIAgentError

__version__ = "0.1.0"
__all__ = ["AIAgent", "settings", "AIAgentError"]


