"""Knowledge base for the AI Agent."""
import json
import os
import logging
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

class KnowledgeBase:
    """Manages the agent's knowledge using vector embeddings."""
    
    def __init__(self, storage_path: Union[str, Path]):
        """Initialize the knowledge base.
        
        Args:
            storage_path: Directory to store knowledge base files
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.embedding_dim = 384
        
        # In-memory storage for quick access
        self.knowledge: Dict[str, Dict[str, Any]] = {}
        self.embeddings: Dict[str, NDArray[np.float32]] = {}
        self.embedding_matrix: Optional[NDArray[np.float32]] = None
        self.knowledge_ids: List[str] = []
        
        # Load existing knowledge if available
        self._load_knowledge()
    
    def _embedding_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        return self.model

    def _load_knowledge(self) -> None:
        """Load knowledge from storage."""
        knowledge_file = self.storage_path / "knowledge.json"
        embeddings_file = self.storage_path / "embeddings.npy"
        
        try:
            # Load knowledge items
            if knowledge_file.exists():
                with open(knowledge_file, 'r', encoding='utf-8') as f:
                    self.knowledge = json.load(f)
                logger.info(f"Loaded {len(self.knowledge)} knowledge items from storage")
            
            # Load embeddings if they exist and we have knowledge items
            if embeddings_file.exists() and self.knowledge:
                try:
                    loaded_embeddings = np.load(embeddings_file, allow_pickle=False)
                    self.knowledge_ids = list(self.knowledge.keys())
                    
                    # Validate embeddings shape
                    if len(loaded_embeddings.shape) != 2 or loaded_embeddings.shape[1] != self.embedding_dim:
                        raise ValueError(f"Invalid embeddings shape: {loaded_embeddings.shape}")
                        
                    if len(self.knowledge_ids) == loaded_embeddings.shape[0]:
                        self.embedding_matrix = loaded_embeddings.astype(np.float32)
                        logger.info(f"Loaded embeddings for {len(self.knowledge_ids)} items")
                    else:
                        logger.warning("Mismatch between knowledge and embeddings. Rebuilding embeddings...")
                        self._rebuild_embeddings()
                        
                except (ValueError, IOError) as e:
                    logger.error(f"Error loading embeddings: {str(e)}. Rebuilding...")
                    self._rebuild_embeddings()
                    
        except Exception as e:
            logger.error(f"Error loading knowledge base: {str(e)}")
            # Initialize empty structures if loading fails
            self.knowledge = {}
            self.embedding_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)
            self.knowledge_ids = []
    
    def _save_knowledge(self) -> None:
        """Save knowledge to storage with atomic writes."""
        if not self.storage_path.exists():
            self.storage_path.mkdir(parents=True, exist_ok=True)
            
        knowledge_file = self.storage_path / "knowledge.json"
        embeddings_file = self.storage_path / "embeddings.npy"
        
        # Create backup of existing files if they exist
        backup_knowledge = None
        backup_embeddings = None
        
        try:
            # Create temporary files for atomic writes
            temp_knowledge = knowledge_file.with_suffix('.tmp')
            temp_embeddings = embeddings_file.with_suffix('.tmp')
            
            # Save knowledge as JSON
            with open(temp_knowledge, 'w', encoding='utf-8') as f:
                json.dump(self.knowledge, f, ensure_ascii=False, indent=2, default=str)
            
            # Save embeddings as numpy array if they exist
            if self.embedding_matrix is not None:
                np.save(temp_embeddings, self.embedding_matrix, allow_pickle=False)
            
            # Create backups of existing files
            if knowledge_file.exists():
                backup_knowledge = knowledge_file.with_suffix('.json.bak')
                if backup_knowledge.exists():
                    backup_knowledge.unlink()
                knowledge_file.rename(backup_knowledge)
            
            if embeddings_file.exists():
                backup_embeddings = embeddings_file.with_suffix('.npy.bak')
                if backup_embeddings.exists():
                    backup_embeddings.unlink()
                embeddings_file.rename(backup_embeddings)
            
            # Atomic rename of temp files to final names
            temp_knowledge.rename(knowledge_file)
            if self.embedding_matrix is not None:
                temp_embeddings.rename(embeddings_file)
            
            # Clean up backup files if everything succeeded
            if backup_knowledge and backup_knowledge.exists():
                backup_knowledge.unlink()
            if backup_embeddings and backup_embeddings.exists():
                backup_embeddings.unlink()
                
        except Exception as e:
            logger.error(f"Error saving knowledge base: {str(e)}")
            
            # Attempt to restore from backup if possible
            try:
                if backup_knowledge and backup_knowledge.exists():
                    if knowledge_file.exists():
                        knowledge_file.unlink()
                    backup_knowledge.rename(knowledge_file)
                
                if backup_embeddings and backup_embeddings.exists():
                    if embeddings_file.exists():
                        embeddings_file.unlink()
                    backup_embeddings.rename(embeddings_file)
                    
                logger.info("Restored knowledge base from backup")
            except Exception as restore_error:
                logger.error(f"Failed to restore from backup: {str(restore_error)}")
                # If we can't restore, the next load will detect this and rebuild if necessary
                
            # Re-raise the original error
            raise
    
    def _rebuild_embeddings(self) -> None:
        """Rebuild all embeddings from knowledge items."""
        if not self.knowledge:
            self.embedding_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)
            self.knowledge_ids = []
            logger.info("No knowledge items to embed")
            return
            
        try:
            # Process in batches to handle large knowledge bases
            batch_size = 32
            texts = []
            self.knowledge_ids = []
            
            # Prepare batches
            for item_id, item in self.knowledge.items():
                if 'content' in item and isinstance(item['content'], str):
                    texts.append(item['content'])
                    self.knowledge_ids.append(item_id)
            
            if not texts:
                self.embedding_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)
                logger.warning("No valid content found in knowledge items")
                return
            
            # Generate embeddings in batches
            all_embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                try:
                    batch_embeddings = self._embedding_model().encode(
                        batch,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                        normalize_embeddings=True
                    )
                    all_embeddings.append(batch_embeddings.astype(np.float32))
                    logger.debug(f"Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
                except Exception as batch_error:
                    logger.error(f"Error processing batch {i//batch_size + 1}: {str(batch_error)}")
                    # Continue with next batch even if one fails
                    continue
            
            if not all_embeddings:
                raise ValueError("Failed to generate any embeddings")
                
            # Combine all batch embeddings
            self.embedding_matrix = np.vstack(all_embeddings)
            
            # Ensure we have the correct number of embeddings
            if len(self.knowledge_ids) != len(self.embedding_matrix):
                logger.warning(f"Mismatch in number of items: {len(self.knowledge_ids)} vs {len(self.embedding_matrix)} embeddings")
                # Truncate to the smaller size to maintain consistency
                min_length = min(len(self.knowledge_ids), len(self.embedding_matrix))
                self.knowledge_ids = self.knowledge_ids[:min_length]
                self.embedding_matrix = self.embedding_matrix[:min_length]
                
            logger.info(f"Rebuilt embeddings for {len(self.knowledge_ids)} items")
            self._save_knowledge()
            
        except Exception as e:
            logger.error(f"Error rebuilding embeddings: {str(e)}")
            # Reset to empty state on error
            self.embedding_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)
            self.knowledge_ids = []
            raise
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a text."""
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")
            
        try:
            # Pre-process text (remove extra whitespace, etc.)
            processed_text = ' '.join(text.strip().split())
            
            # Generate embedding with normalization
            embedding = self._embedding_model().encode(
                [processed_text],
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True
            )[0].astype(np.float32)
            
            # Validate embedding
            if not isinstance(embedding, np.ndarray) or embedding.shape[0] != self.embedding_dim:
                raise ValueError(f"Invalid embedding shape: {embedding.shape}")
                
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            # Return a zero vector as fallback
            return np.zeros(self.embedding_dim, dtype=np.float32)
    
    def add(
        self,
        content: str,
        source: str = "user",
        metadata: Optional[Dict[str, Any]] = None,
        skip_duplicates: bool = True,
        min_similarity: float = 0.95
    ) -> str:
        """Add new knowledge to the knowledge base.
        
        Args:
            content: The knowledge content (text)
            source: Source of the knowledge
            metadata: Additional metadata
            skip_duplicates: Whether to skip duplicate content
            min_similarity: Minimum similarity score to consider as duplicate (0-1)
            
        Returns:
            str: ID of the added or existing knowledge item
        """
        # Input validation
        if not content or not isinstance(content, str):
            raise ValueError("Content must be a non-empty string")
            
        if not source or not isinstance(source, str):
            raise ValueError("Source must be a non-empty string")
            
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Metadata must be a dictionary or None")
            
        # Clean and preprocess content
        content = ' '.join(content.strip().split())
        
        # Check for duplicates if enabled
        if skip_duplicates and self.knowledge:
            # First check for exact matches
            for item_id, item in self.knowledge.items():
                if item.get('content') == content:
                    logger.info(f"Skipping duplicate content (exact match): {item_id}")
                    return item_id
            
            # Then check for semantic similarity
            if len(self.knowledge) > 0 and self.embedding_matrix is not None:
                query_embedding = self._get_embedding(content).reshape(1, -1)
                similarities = cosine_similarity(
                    query_embedding, 
                    self.embedding_matrix
                )[0]
                
                max_similarity = np.max(similarities) if len(similarities) > 0 else 0
                if max_similarity >= min_similarity:
                    most_similar_idx = np.argmax(similarities)
                    item_id = self.knowledge_ids[most_similar_idx]
                    logger.info(
                        f"Skipping similar content (similarity: {max_similarity:.2f}): {item_id}"
                    )
                    return item_id
        
        try:
            # Generate a unique ID with timestamp and random component
            import time
            import uuid
            timestamp = int(time.time())
            random_suffix = str(uuid.uuid4())[:8]
            item_id = f"{timestamp}_{random_suffix}"
            
            # Create knowledge item with enhanced metadata
            item = {
                'id': item_id,
                'content': content,
                'source': source,
                'timestamp': time.time(),
                'metadata': {
                    'version': 1,
                    'last_updated': time.time(),
                    **(metadata or {})
                }
            }
            
            # Get embedding for the new item
            embedding = self._get_embedding(content)
            
            # Update in-memory structures
            self.knowledge[item_id] = item
            
            # Update embeddings matrix
            if self.embedding_matrix is None:
                self.embedding_matrix = embedding.reshape(1, -1).astype(np.float32)
            else:
                self.embedding_matrix = np.vstack([
                    self.embedding_matrix, 
                    embedding.reshape(1, -1)
                ]).astype(np.float32)
            
            # Update knowledge IDs
            self.knowledge_ids.append(item_id)
            
            # Save to disk
            self._save_knowledge()
            
            logger.info(f"Added knowledge item: {item_id} (source: {source})")
            return item_id
            
        except Exception as e:
            # Rollback on error
            if 'item_id' in locals() and item_id in self.knowledge:
                del self.knowledge[item_id]
            if self.embedding_matrix is not None and len(self.embedding_matrix) > len(self.knowledge):
                self.embedding_matrix = self.embedding_matrix[:-1]
            if 'item_id' in locals() and item_id in self.knowledge_ids:
                self.knowledge_ids.remove(item_id)
                
            logger.error(f"Failed to add knowledge: {str(e)}")
            raise
    
    def search(
        self, 
        query: str, 
        top_k: int = 5,
        threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Search the knowledge base for relevant information.
        
        Args:
            query: The search query
            top_k: Maximum number of results to return
            threshold: Minimum similarity score (0-1)
            
        Returns:
            List of matching knowledge items with similarity scores
        """
        if not query or not isinstance(query, str):
            raise ValueError("Query must be a non-empty string")
            
        if not self.knowledge or self.embedding_matrix is None:
            return []
            
        try:
            # Get query embedding
            query_embedding = self._get_embedding(query).reshape(1, -1)
            
            # Calculate similarities
            similarities = cosine_similarity(
                query_embedding, 
                self.embedding_matrix
            )[0]
            
            # Get top-k results
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            # Format results
            results = []
            for idx in top_indices:
                if similarities[idx] >= threshold:
                    item_id = self.knowledge_ids[idx]
                    item = self.knowledge[item_id].copy()
                    item['similarity'] = float(similarities[idx])
                    results.append(item)
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching knowledge base: {str(e)}")
            return []
    
    def get(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Get a knowledge item by ID."""
        return self.knowledge.get(item_id)
    
    def delete(self, item_id: str) -> bool:
        """Delete a knowledge item by ID."""
        if item_id in self.knowledge:
            try:
                # Find the index of the item to delete
                idx = self.knowledge_ids.index(item_id)
                
                # Remove from knowledge and IDs
                del self.knowledge[item_id]
                del self.knowledge_ids[idx]
                
                # Update embeddings matrix if it exists
                if self.embedding_matrix is not None:
                    self.embedding_matrix = np.delete(self.embedding_matrix, idx, axis=0)
                
                # Save changes
                self._save_knowledge()
                logger.info(f"Deleted knowledge item: {item_id}")
                return True
                
            except (ValueError, IndexError) as e:
                logger.warning(f"Error deleting item {item_id}: {str(e)}")
                return False
        return False
    
    def clear(self) -> None:
        """Clear all knowledge from the knowledge base."""
        self.knowledge = {}
        self.embeddings = {}
        self.embedding_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)
        self.knowledge_ids = []
        self._save_knowledge()
        logger.info("Knowledge base cleared")
