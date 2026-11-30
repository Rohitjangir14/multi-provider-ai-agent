"""Utility functions for the AI Agent."""
from typing import Any, Dict, List, Optional, Union, Callable, Awaitable, TypeVar, Type
import asyncio
import json
import logging
import time
import hashlib
import re
from pathlib import Path

from .exceptions import AIAgentError

logger = logging.getLogger(__name__)

T = TypeVar('T')

def retry(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    exceptions: Union[Type[Exception], tuple[Type[Exception], ...]] = Exception
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator for retrying a function with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries in seconds
        backoff_factor: Factor by which the delay should increase on each retry
        exceptions: Exception(s) to catch and retry on
        
    Returns:
        Decorated function with retry logic
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        def wrapper(*args, **kwargs) -> T:
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        break
                        
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    
                    time.sleep(delay)
                    delay = min(delay * backoff_factor, max_delay)
            
            raise AIAgentError(
                f"Failed after {max_retries} attempts. Last error: {str(last_exception)}"
            ) from last_exception
            
        return wrapper
    return decorator


async def async_retry(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    exceptions: Union[Type[Exception], tuple[Type[Exception], ...]] = Exception
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """Async version of the retry decorator with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries in seconds
        backoff_factor: Factor by which the delay should increase on each retry
        exceptions: Exception(s) to catch and retry on
        
    Returns:
        Decorated async function with retry logic
    """
    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        async def wrapper(*args, **kwargs) -> T:
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        break
                        
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    
                    await asyncio.sleep(delay)
                    delay = min(delay * backoff_factor, max_delay)
            
            raise AIAgentError(
                f"Failed after {max_retries} attempts. Last error: {str(last_exception)}"
            ) from last_exception
            
        return wrapper
    return decorator


def generate_id(
    content: str,
    prefix: str = "",
    length: int = 12
) -> str:
    """Generate a deterministic ID from content.
    
    Args:
        content: Content to generate ID from
        prefix: Optional prefix for the ID
        length: Length of the hash to include (max 32 for md5)
        
    Returns:
        Generated ID string
    """
    length = min(max(4, length), 32)  # Ensure length is between 4 and 32
    content_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
    return f"{prefix}{content_hash[:length]}" if prefix else content_hash[:length]


def validate_json(
    data: Union[str, bytes, bytearray],
    schema: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Validate and parse JSON data.
    
    Args:
        data: JSON string or bytes to validate
        schema: Optional JSON schema to validate against
        
    Returns:
        Parsed JSON data as a dictionary
        
    Raises:
        AIAgentError: If JSON is invalid or doesn't match schema
    """
    try:
        if isinstance(data, (bytes, bytearray)):
            data = data.decode('utf-8')
        parsed = json.loads(data)
        
        if schema:
            # Simple schema validation (for more complex validation, consider using jsonschema)
            if not isinstance(parsed, dict):
                raise ValueError("Expected a JSON object")
                
            for key, expected_type in schema.items():
                if key not in parsed:
                    raise ValueError(f"Missing required field: {key}")
                if not isinstance(parsed[key], expected_type):
                    raise ValueError(
                        f"Field '{key}' should be of type {expected_type.__name__}, "
                        f"got {type(parsed[key]).__name__}"
                    )
        
        return parsed
        
    except json.JSONDecodeError as e:
        raise AIAgentError(f"Invalid JSON: {str(e)}")
    except ValueError as e:
        raise AIAgentError(f"Validation error: {str(e)}")


def sanitize_filename(filename: str) -> str:
    """Sanitize a string to be used as a filename.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    # Remove any characters that are not alphanumeric, spaces, dots, or hyphens
    sanitized = re.sub(r'[^\w\s.-]', '', filename)
    # Replace spaces with underscores
    sanitized = re.sub(r'\s+', '_', sanitized)
    # Remove leading/trailing spaces, dots, or hyphens
    sanitized = sanitized.strip('_.- ')
    # Handle empty filenames
    if not sanitized:
        sanitized = f"file_{int(time.time())}"
    return sanitized


async def run_in_thread(
    func: Callable[..., T],
    *args: Any,
    **kwargs: Any
) -> T:
    """Run a synchronous function in a thread pool.
    
    Args:
        func: Synchronous function to run
        *args: Positional arguments to pass to the function
        **kwargs: Keyword arguments to pass to the function
        
    Returns:
        The result of the function call
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: func(*args, **kwargs)
    )


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Path to the directory
        
    Returns:
        Path object for the directory
    """
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_size(obj: Any) -> int:
    """Recursively calculate the size of an object in bytes.
    
    Args:
        obj: Object to calculate size for
        
    Returns:
        Approximate size in bytes
    """
    size = 0
    
    if isinstance(obj, dict):
        size += sum(get_size(k) + get_size(v) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        size += sum(get_size(x) for x in obj)
    elif isinstance(obj, (str, bytes, bytearray)):
        size += len(obj)
    elif hasattr(obj, '__dict__'):
        size += get_size(obj.__dict__)
    elif hasattr(obj, '__slots__'):
        size += sum(get_size(getattr(obj, s)) for s in obj.__slots__ if hasattr(obj, s))
    else:
        size += 1  # Approximate size for other objects
        
    return size
