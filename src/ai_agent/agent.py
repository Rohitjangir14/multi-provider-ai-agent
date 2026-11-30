"""Core AI Agent implementation."""
from typing import Dict, List, Optional, Any, Union, Type, Callable, Awaitable
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import logging
import json
import time
from functools import partial

from .providers import ProviderFactory, BaseProvider
from .knowledge import KnowledgeBase
from .config import settings
from .exceptions import ProviderError, KnowledgeBaseError, AIAgentError

logger = logging.getLogger(__name__)

class AIAgent:
    """Main AI Agent class that coordinates between different AI providers."""
    
    def __init__(
        self,
        providers: Optional[Union[str, List[str]]] = None,
        knowledge_base_path: Optional[Union[str, Path]] = None,
        max_workers: int = 5,
        **provider_kwargs
    ):
        """Initialize the AI Agent.
        
        Args:
            providers: Provider name or list of provider names to use (e.g., 'openai' or ['openai', 'deepseek']).
                      If None, uses all available providers.
            knowledge_base_path: Path to the knowledge base directory. If None, uses default from settings.
            max_workers: Maximum number of concurrent requests to AI providers.
            **provider_kwargs: Additional arguments to pass to provider constructors.
        """
        self.providers: Dict[str, BaseProvider] = {}
        self.max_workers = max_workers
        self.provider_kwargs = provider_kwargs or {}
        
        # Performance metrics
        self.metrics = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'total_tokens': 0,
            'provider_stats': {}
        }

        self._init_providers(providers)
        kb_path = Path(knowledge_base_path) if knowledge_base_path else settings.knowledge_base.path
        self.knowledge_base = KnowledgeBase(kb_path) if kb_path and settings.knowledge_base.enabled else None

    def _init_providers(self, provider_names: Optional[Union[str, List[str]]] = None) -> None:
        """Initialize the specified AI providers.
        
        Args:
            provider_names: Provider name or list of provider names. If None, uses all available.
        """
        if provider_names is None:
            provider_names = ProviderFactory.get_available_providers()
        elif isinstance(provider_names, str):
            provider_names = [provider_names]
            
        for name in provider_names:
            try:
                provider = ProviderFactory.create(name, **self.provider_kwargs)
                self.providers[name] = provider
                self.metrics['provider_stats'][name] = {
                    'requests': 0,
                    'successes': 0,
                    'failures': 0,
                    'tokens_used': 0,
                    'last_used': None
                }
                logger.info(f"Initialized provider: {name}")
            except Exception as e:
                logger.error(f"Failed to initialize provider {name}: {str(e)}")
    
    def _update_metrics(
        self,
        provider_name: str,
        success: bool,
        tokens_used: int = 0
    ) -> None:
        """Update performance metrics for a provider.
        
        Args:
            provider_name: Name of the provider
            success: Whether the request was successful
            tokens_used: Number of tokens used in the request
        """
        self.metrics['total_requests'] += 1
        
        if provider_name not in self.metrics['provider_stats']:
            self.metrics['provider_stats'][provider_name] = {
                'requests': 0,
                'successes': 0,
                'failures': 0,
                'tokens_used': 0,
                'last_used': None
            }
        
        stats = self.metrics['provider_stats'][provider_name]
        stats['requests'] += 1
        
        if success:
            self.metrics['successful_requests'] += 1
            stats['successes'] += 1
            stats['tokens_used'] += tokens_used
            self.metrics['total_tokens'] += tokens_used
        else:
            self.metrics['failed_requests'] += 1
            stats['failures'] += 1
            
        stats['last_used'] = time.time()
    
    async def _execute_provider_request(
        self,
        provider_name: str,
        provider: BaseProvider,
        prompt: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Execute a single provider request with error handling and metrics."""
        try:
            # Check if provider supports async
            if hasattr(provider, 'generate_async'):
                result = await provider.generate_async(prompt, **kwargs)
            else:
                # Fall back to synchronous execution
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: provider.generate(prompt, **kwargs)
                )
            
            # Update metrics
            tokens_used = result.get('usage', {}).get('total_tokens', 0) if isinstance(result, dict) else 0
            self._update_metrics(provider_name, True, tokens_used)
            
            return {
                'provider': provider_name,
                'success': True,
                'response': result,
                'tokens_used': tokens_used,
                'error': None
            }
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error from {provider_name}: {error_msg}", exc_info=True)
            self._update_metrics(provider_name, False)
            
            return {
                'provider': provider_name,
                'success': False,
                'response': None,
                'tokens_used': 0,
                'error': error_msg
            }
    
    async def ask_async(
        self,
        prompt: str,
        providers: Optional[Union[str, List[str]]] = None,
        timeout: Optional[float] = 60.0,
        **kwargs
    ) -> Dict[str, Any]:
        """Ask multiple AI providers asynchronously and return their responses.
        
        Args:
            prompt: The prompt to send to the AI providers
            providers: Provider name or list of provider names to query.
                      If None, uses all initialized providers.
            timeout: Maximum time to wait for all providers to respond (in seconds).
            **kwargs: Additional arguments to pass to the providers
            
        Returns:
            Dictionary containing:
            - results: Mapping of provider names to their responses
            - metadata: Additional metadata about the request
        """
        # Determine which providers to use
        if providers is None:
            providers_to_query = list(self.providers.keys())
        elif isinstance(providers, str):
            providers_to_query = [p.strip() for p in providers.split(',')]
        else:
            providers_to_query = list(providers)
        
        # Filter out unavailable providers
        available_providers = {
            name: self.providers[name] 
            for name in providers_to_query 
            if name in self.providers
        }
        
        if not available_providers:
            raise AIAgentError("No available providers to process the request")
        
        # Add context from knowledge base if available
        context = self._get_knowledge_context(prompt)
        if context:
            if 'system_prompt' not in kwargs:
                kwargs['system_prompt'] = context
            elif isinstance(kwargs['system_prompt'], str):
                kwargs['system_prompt'] = f"{context}\n\n{kwargs['system_prompt']}"
        
        # Prepare tasks
        tasks = [
            self._execute_provider_request(name, provider, prompt, **kwargs)
            for name, provider in available_providers.items()
        ]
        
        # Execute tasks concurrently with timeout
        try:
            done, pending = await asyncio.wait(
                [asyncio.create_task(t) for t in tasks],
                timeout=timeout,
                return_when=asyncio.ALL_COMPLETED
            )
            
            # Process results
            results = {}
            for task in done:
                try:
                    result = await task
                    results[result['provider']] = {
                        'success': result['success'],
                        'response': result['response'],
                        'tokens_used': result['tokens_used'],
                        'error': result['error']
                    }
                except Exception as e:
                    logger.error(f"Error processing provider result: {str(e)}")
            
            # Cancel any pending tasks
            for task in pending:
                task.cancel()
                
            return {
                'results': results,
                'metadata': {
                    'total_providers': len(available_providers),
                    'successful_responses': sum(1 for r in results.values() if r['success']),
                    'failed_responses': sum(1 for r in results.values() if not r['success']),
                    'timestamp': time.time()
                }
            }
            
        except asyncio.TimeoutError:
            raise AIAgentError(f"Request timed out after {timeout} seconds")
        except Exception as e:
            raise AIAgentError(f"Error during async request: {str(e)}")
    
    def _get_knowledge_context(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.5,
    ) -> Optional[str]:
        """Get relevant context from knowledge base for a query.
        
        Args:
            query: The query to get context for
            top_k: Number of relevant knowledge items to include
            threshold: Minimum similarity score for including knowledge
            
        Returns:
            Formatted context string or None if no relevant knowledge found
        """
        if not self.knowledge_base:
            return None
            
        try:
            results = self.knowledge_base.search(
                query=query,
                top_k=top_k,
                threshold=threshold,
            )
            
            if not results:
                return None
                
            context_parts = ["# Relevant Knowledge:\n"]
            for i, item in enumerate(results, 1):
                source = item.get('source', 'unknown')
                content = item.get('content', '').strip()
                if content:
                    context_parts.append(f"## Source: {source}\n{content}\n")
            
            return "\n".join(context_parts) if len(context_parts) > 1 else None
            
        except Exception as e:
            logger.warning(f"Error retrieving knowledge context: {str(e)}")
            return None
    
    def ask(
        self,
        prompt: str,
        providers: Optional[Union[str, List[str]]] = None,
        timeout: Optional[float] = 60.0,
        **kwargs
    ) -> Dict[str, Any]:
        """Synchronous version of ask_async.
        
        Args:
            prompt: The prompt to send to the AI providers
            providers: Provider name or list of provider names to query.
                      If None, uses all initialized providers.
            timeout: Maximum time to wait for all providers to respond (in seconds).
            **kwargs: Additional arguments to pass to the providers
            
        Returns:
            Dictionary containing provider responses and metadata
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ask_async(prompt, providers, timeout, **kwargs))
        raise AIAgentError("Use await ask_async() inside a running event loop.")
    
    def remember(
        self,
        content: Union[str, List[str]],
        source: str = "user",
        metadata: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        **kwargs
    ) -> Union[str, List[str]]:
        """Save information to the knowledge base.
        
        Args:
            content: Content to remember (string or list of strings)
            source: Source of the information
            metadata: Additional metadata (single dict or list of dicts matching content)
            **kwargs: Additional arguments for knowledge base
            
        Returns:
            ID or list of IDs of the saved knowledge items
            
        Raises:
            AIAgentError: If knowledge base is not initialized
            KnowledgeBaseError: If there's an error saving to the knowledge base
        """
        if not self.knowledge_base:
            raise AIAgentError("Knowledge base is not initialized")
            
        is_batch = isinstance(content, list)
        contents = content if is_batch else [content]
        
        # Prepare metadata
        if metadata is None:
            metadatas = [{}] * len(contents)
        elif isinstance(metadata, dict):
            metadatas = [metadata] * len(contents)
        else:
            if len(metadata) != len(contents):
                raise ValueError("Length of metadata must match length of content")
            metadatas = metadata
            
        try:
            results = []
            for i, (content_item, item_metadata) in enumerate(zip(contents, metadatas)):
                if not content_item.strip():
                    results.append("")
                    continue
                    
                # Add source and timestamp to metadata
                item_metadata = item_metadata.copy() if item_metadata else {}
                item_metadata.update({
                    'source': source,
                    'timestamp': time.time(),
                    **{k: v for k, v in kwargs.items() if k not in item_metadata}
                })
                
                item_id = self.knowledge_base.add(
                    content=content_item,
                    metadata=item_metadata
                )
                results.append(item_id)
                
            return results if is_batch else results[0]
            
        except Exception as e:
            raise KnowledgeBaseError(f"Failed to save to knowledge base: {str(e)}")
    
    def search_knowledge(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.5,
        include_embeddings: bool = False,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search the knowledge base for relevant information.
        
        Args:
            query: Search query
            top_k: Maximum number of results to return
            threshold: Minimum similarity score (0-1)
            include_embeddings: Whether to include embeddings in results
            **kwargs: Additional search parameters
            
        Returns:
            List of matching knowledge items with scores
            
        Raises:
            AIAgentError: If knowledge base is not initialized
            KnowledgeBaseError: If there's an error searching the knowledge base
        """
        if not self.knowledge_base:
            raise AIAgentError("Knowledge base is not initialized")
            
        try:
            results = self.knowledge_base.search(
                query=query,
                top_k=top_k,
                threshold=threshold,
                include_embeddings=include_embeddings,
                **kwargs
            )
            
            # Add additional metadata
            for result in results:
                result['retrieved_at'] = time.time()
                
            return results
            
        except Exception as e:
            raise KnowledgeBaseError(f"Failed to search knowledge base: {str(e)}")
    
    def clear_knowledge(self, ids: Optional[Union[str, List[str]]] = None) -> None:
        """Clear knowledge from the knowledge base.
        
        Args:
            ids: ID or list of IDs to remove. If None, clears all knowledge.
            
        Raises:
            AIAgentError: If knowledge base is not initialized
            KnowledgeBaseError: If there's an error clearing the knowledge base
        """
        if not self.knowledge_base:
            raise AIAgentError("Knowledge base is not initialized")
            
        try:
            if ids is None:
                self.knowledge_base.clear()
                logger.info("Cleared all knowledge from the knowledge base")
            else:
                ids_list = [ids] if isinstance(ids, str) else ids
                for item_id in ids_list:
                    self.knowledge_base.delete(item_id)
                logger.info(f"Removed {len(ids_list)} items from the knowledge base")
                
        except Exception as e:
            raise KnowledgeBaseError(f"Failed to clear knowledge base: {str(e)}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get performance metrics for the agent.
        
        Returns:
            Dictionary containing various performance metrics
        """
        return {
            'total_requests': self.metrics['total_requests'],
            'successful_requests': self.metrics['successful_requests'],
            'failed_requests': self.metrics['failed_requests'],
            'total_tokens': self.metrics['total_tokens'],
            'providers': {
                name: stats.copy() for name, stats in self.metrics['provider_stats'].items()
            },
            'knowledge_base_size': len(self.knowledge_base.knowledge) if self.knowledge_base else 0,
            'uptime': time.time() - self._start_time if hasattr(self, '_start_time') else 0
        }
    
    def reset_metrics(self) -> None:
        """Reset all performance metrics."""
        self.metrics = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'total_tokens': 0,
            'provider_stats': {}
        }
        logger.info("Reset all performance metrics")
    
    def get_available_providers(self) -> List[str]:
        """Get a list of available provider names.
        
        Returns:
            List of available provider names
        """
        return list(self.providers.keys())
    
    def get_provider_info(self, name: str) -> Dict[str, Any]:
        """Get information about a specific provider.
        
        Args:
            name: Name of the provider
            
        Returns:
            Dictionary containing provider information
            
        Raises:
            AIAgentError: If the provider is not found
        """
        if name not in self.providers:
            raise AIAgentError(f"Provider '{name}' not found. Available providers: {', '.join(self.providers.keys())}")
            
        provider = self.providers[name]
        return {
            'name': name,
            'class': provider.__class__.__name__,
            'models': getattr(provider, 'get_available_models', lambda: [])(),
            'capabilities': {
                'async': hasattr(provider, 'generate_async'),
                'streaming': hasattr(provider, 'stream_generate'),
                'embeddings': hasattr(provider, 'get_embeddings')
            }
        }
