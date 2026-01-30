"""
Cached OpenAI Embeddings Wrapper
Provides transparent caching for OpenAI embeddings to reduce API costs
"""

from typing import List, Optional, Any, Dict
import logging
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain.embeddings.base import Embeddings
from embedding_cache import EmbeddingCache, create_embedding_cache
import hashlib


class CachedOpenAIEmbeddings(Embeddings):
    """
    OpenAI Embeddings wrapper with transparent caching
    
    This class provides a drop-in replacement for OpenAIEmbeddings
    that automatically caches embeddings to reduce API costs and improve performance.
    """
    
    def __init__(
        self,
        model: str = "text-embedding-ada-002",
        cache_type: str = "file",  # "memory" or "file"
        cache_dir: str = ".embedding_cache",
        max_cache_size: int = 5000,
        embedding_cost_per_token: float = 0.0001,  # OpenAI pricing
        enable_cache_logging: bool = True,
        **openai_kwargs
    ):
        """
        Initialize cached OpenAI embeddings
        
        Args:
            model: OpenAI embedding model name
            cache_type: "memory" or "file" cache backend
            cache_dir: Directory for file cache
            max_cache_size: Maximum number of cached embeddings
            embedding_cost_per_token: Cost per token for cost tracking
            enable_cache_logging: Enable cache hit/miss logging
            **openai_kwargs: Additional arguments for OpenAI embeddings
        """
        self.model = model
        self.openai_embeddings = OpenAIEmbeddings(model=model, **openai_kwargs)
        
        # Initialize cache
        self.cache = create_embedding_cache(
            cache_type=cache_type,
            cache_dir=cache_dir,
            max_size=max_cache_size,
            embedding_cost_per_token=embedding_cost_per_token,
            enable_logging=enable_cache_logging
        )
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Track batch operations
        self._batch_stats = {"cached": 0, "generated": 0}
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for consistent caching"""
        # Remove extra whitespace and normalize
        return " ".join(text.split()).strip()
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents with caching
        
        Args:
            texts: List of document texts to embed
            
        Returns:
            List of embedding vectors
        """
        self.logger.info(f"🔢 Embedding batch of {len(texts)} documents")
        
        embeddings = []
        texts_to_generate = []
        generation_indices = []
        
        # Reset batch stats
        self._batch_stats = {"cached": 0, "generated": 0}
        
        # Check cache for each text
        for i, text in enumerate(texts):
            normalized_text = self._normalize_text(text)
            
            # Try to get from cache
            cached_embedding = self.cache.get_embedding(
                normalized_text, 
                source_type="document",
                source_id=f"doc_{i}"
            )
            
            if cached_embedding is not None:
                embeddings.append(cached_embedding)
                self._batch_stats["cached"] += 1
            else:
                # Mark for generation
                embeddings.append(None)  # Placeholder
                texts_to_generate.append(normalized_text)
                generation_indices.append(i)
                self._batch_stats["generated"] += 1
        
        # Generate embeddings for cache misses
        if texts_to_generate:
            self.logger.info(
                f"🔄 Generating {len(texts_to_generate)} new embeddings "
                f"(cache hits: {self._batch_stats['cached']}, "
                f"cache misses: {self._batch_stats['generated']})"
            )
            
            try:
                # Generate embeddings using OpenAI API
                new_embeddings = self.openai_embeddings.embed_documents(texts_to_generate)
                
                # Store new embeddings in cache and update results
                for j, embedding in enumerate(new_embeddings):
                    original_index = generation_indices[j]
                    text = texts_to_generate[j]
                    
                    # Store in cache
                    self.cache.store_embedding(
                        text,
                        embedding,
                        source_type="document",
                        source_id=f"doc_{original_index}"
                    )
                    
                    # Update results
                    embeddings[original_index] = embedding
                    
            except Exception as e:
                self.logger.error(f"❌ Failed to generate embeddings: {e}")
                raise e
        
        # Log batch completion
        stats = self.cache.get_stats()
        self.logger.info(
            f"✅ Batch completed: {self._batch_stats['cached']} cached, "
            f"{self._batch_stats['generated']} generated. "
            f"Overall hit rate: {stats.hit_rate:.1f}%, "
            f"Total saved: ${stats.total_cost_saved:.4f}"
        )
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query with caching
        
        Args:
            text: Query text to embed
            
        Returns:
            Embedding vector
        """
        normalized_text = self._normalize_text(text)
        
        # Try to get from cache first
        cached_embedding = self.cache.get_embedding(
            normalized_text,
            source_type="query",
            source_id=hashlib.md5(normalized_text.encode()).hexdigest()[:8]
        )
        
        if cached_embedding is not None:
            return cached_embedding
        
        # Generate new embedding
        self.logger.info("🔄 Generating new query embedding")
        try:
            embedding = self.openai_embeddings.embed_query(normalized_text)
            
            # Store in cache
            self.cache.store_embedding(
                normalized_text,
                embedding,
                source_type="query",
                source_id=hashlib.md5(normalized_text.encode()).hexdigest()[:8]
            )
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"❌ Failed to generate query embedding: {e}")
            raise e
    
    def embed_text_chunks(
        self, 
        chunks: List[str], 
        source_url: Optional[str] = None,
        source_file: Optional[str] = None
    ) -> List[List[float]]:
        """
        Embed text chunks with source-aware caching
        
        Args:
            chunks: List of text chunks to embed
            source_url: Source URL if chunks are from web
            source_file: Source file if chunks are from file
            
        Returns:
            List of embedding vectors
        """
        source_type = "chunk"
        if source_url:
            source_type = "url_chunk"
        elif source_file:
            source_type = "file_chunk"
        
        self.logger.info(
            f"🔢 Embedding {len(chunks)} chunks from {source_type}"
        )
        
        embeddings = []
        texts_to_generate = []
        generation_indices = []
        
        # Check cache for each chunk
        for i, chunk in enumerate(chunks):
            normalized_chunk = self._normalize_text(chunk)
            
            # Create source-specific cache key
            source_id = f"{source_type}_{i}"
            if source_url:
                source_id = f"url_{hashlib.md5(source_url.encode()).hexdigest()[:8]}_chunk_{i}"
            elif source_file:
                source_id = f"file_{hashlib.md5(source_file.encode()).hexdigest()[:8]}_chunk_{i}"
            
            # Try to get from cache
            cached_embedding = self.cache.get_embedding(
                normalized_chunk,
                source_type=source_type,
                source_id=source_id
            )
            
            if cached_embedding is not None:
                embeddings.append(cached_embedding)
            else:
                embeddings.append(None)  # Placeholder
                texts_to_generate.append(normalized_chunk)
                generation_indices.append((i, source_id))
        
        # Generate embeddings for cache misses
        if texts_to_generate:
            self.logger.info(f"🔄 Generating {len(texts_to_generate)} new chunk embeddings")
            
            try:
                new_embeddings = self.openai_embeddings.embed_documents(texts_to_generate)
                
                # Store new embeddings in cache
                for j, embedding in enumerate(new_embeddings):
                    original_index, source_id = generation_indices[j]
                    text = texts_to_generate[j]
                    
                    # Store in cache
                    self.cache.store_embedding(
                        text,
                        embedding,
                        source_type=source_type,
                        source_id=source_id
                    )
                    
                    # Update results
                    embeddings[original_index] = embedding
                    
            except Exception as e:
                self.logger.error(f"❌ Failed to generate chunk embeddings: {e}")
                raise e
        
        return embeddings
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get current cache statistics"""
        return self.cache.export_stats()
    
    def clear_cache(self) -> None:
        """Clear all cached embeddings"""
        self.cache.clear_cache()
        self.logger.info("🗑️ Embedding cache cleared")
    
    def cleanup_old_cache(self, max_age_days: int = 30) -> int:
        """
        Remove old cache entries
        
        Args:
            max_age_days: Maximum age of entries to keep
            
        Returns:
            Number of entries removed
        """
        return self.cache.cleanup_old_entries(max_age_days)


# Convenience function for backward compatibility
def create_cached_embeddings(
    model: str = "text-embedding-ada-002",
    cache_type: str = "file",
    max_cache_size: int = 5000,
    **kwargs
) -> CachedOpenAIEmbeddings:
    """
    Create cached OpenAI embeddings instance
    
    Args:
        model: OpenAI embedding model name
        cache_type: "memory" or "file" cache backend
        max_cache_size: Maximum number of cached embeddings
        **kwargs: Additional arguments for embeddings
        
    Returns:
        Configured CachedOpenAIEmbeddings instance
    """
    return CachedOpenAIEmbeddings(
        model=model,
        cache_type=cache_type,
        max_cache_size=max_cache_size,
        **kwargs
    )


if __name__ == "__main__":
    # Example usage
    import os
    
    # Set OpenAI API key (example)
    # os.environ["OPENAI_API_KEY"] = "your-api-key"
    
    # Create cached embeddings
    cached_embeddings = create_cached_embeddings(
        model="text-embedding-ada-002",
        cache_type="memory",  # Use memory cache for testing
        max_cache_size=100
    )
    
    # Test documents
    docs = [
        "This is the first document about AI.",
        "This is the second document about machine learning.",
        "This is the first document about AI.",  # Duplicate - should be cached
    ]
    
    print("Testing document embeddings...")
    embeddings = cached_embeddings.embed_documents(docs)
    print(f"Generated {len(embeddings)} embeddings")
    
    # Test query
    print("Testing query embedding...")
    query_embedding = cached_embeddings.embed_query("What is AI?")
    print(f"Query embedding length: {len(query_embedding)}")
    
    # Check cache stats
    stats = cached_embeddings.get_cache_stats()
    print(f"Cache stats: {stats}")