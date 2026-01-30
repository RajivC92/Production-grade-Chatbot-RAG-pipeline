"""
Embedding Cache Module
Provides caching layer for embeddings to reduce API costs and improve performance
"""

import hashlib
import json
import pickle
import os
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
import threading
from dataclasses import dataclass, asdict


@dataclass
class CacheStats:
    """Statistics for cache performance monitoring"""
    hits: int = 0
    misses: int = 0
    total_requests: int = 0
    cache_size: int = 0
    total_cost_saved: float = 0.0  # Estimated cost savings
    last_cleanup: Optional[datetime] = None

    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate percentage"""
        if self.total_requests == 0:
            return 0.0
        return (self.hits / self.total_requests) * 100

    @property
    def miss_rate(self) -> float:
        """Calculate cache miss rate percentage"""
        return 100 - self.hit_rate


@dataclass
class CacheEntry:
    """Individual cache entry with metadata"""
    embedding: List[float]
    timestamp: datetime
    access_count: int = 0
    content_hash: str = ""
    source_type: str = "unknown"  # document, url, query, chunk
    cost_saved: float = 0.0


class CacheBackend(ABC):
    """Abstract base class for cache backends"""
    
    @abstractmethod
    def get(self, key: str) -> Optional[CacheEntry]:
        """Retrieve entry from cache"""
        pass
    
    @abstractmethod
    def set(self, key: str, entry: CacheEntry) -> None:
        """Store entry in cache"""
        pass
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete entry from cache"""
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all cache entries"""
        pass
    
    @abstractmethod
    def keys(self) -> List[str]:
        """Get all cache keys"""
        pass
    
    @abstractmethod
    def size(self) -> int:
        """Get cache size (number of entries)"""
        pass


class MemoryCache(CacheBackend):
    """In-memory cache backend using dictionary"""
    
    def __init__(self, max_size: int = 1000):
        self._cache: Dict[str, CacheEntry] = {}
        self.max_size = max_size
        self._lock = threading.RLock()
    
    def get(self, key: str) -> Optional[CacheEntry]:
        with self._lock:
            entry = self._cache.get(key)
            if entry:
                entry.access_count += 1
            return entry
    
    def set(self, key: str, entry: CacheEntry) -> None:
        with self._lock:
            # Implement LRU eviction if cache is full
            if len(self._cache) >= self.max_size and key not in self._cache:
                self._evict_lru()
            self._cache[key] = entry
    
    def delete(self, key: str) -> bool:
        with self._lock:
            return self._cache.pop(key, None) is not None
    
    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
    
    def keys(self) -> List[str]:
        with self._lock:
            return list(self._cache.keys())
    
    def size(self) -> int:
        with self._lock:
            return len(self._cache)
    
    def _evict_lru(self) -> None:
        """Evict least recently used entries"""
        if not self._cache:
            return
        
        # Sort by access count and timestamp (LRU strategy)
        sorted_items = sorted(
            self._cache.items(),
            key=lambda x: (x[1].access_count, x[1].timestamp)
        )
        
        # Remove oldest 10% of entries
        num_to_remove = max(1, len(sorted_items) // 10)
        for i in range(num_to_remove):
            key, _ = sorted_items[i]
            del self._cache[key]


class FileCache(CacheBackend):
    """File-based cache backend using pickle"""
    
    def __init__(self, cache_dir: str = ".embedding_cache", max_size: int = 5000):
        self.cache_dir = cache_dir
        self.max_size = max_size
        self._lock = threading.RLock()
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        self._index_file = os.path.join(cache_dir, "cache_index.json")
        self._load_index()
    
    def _load_index(self) -> None:
        """Load cache index from file"""
        try:
            if os.path.exists(self._index_file):
                with open(self._index_file, 'r') as f:
                    self._index = json.load(f)
            else:
                self._index = {}
        except Exception:
            self._index = {}
    
    def _save_index(self) -> None:
        """Save cache index to file"""
        try:
            with open(self._index_file, 'w') as f:
                json.dump(self._index, f)
        except Exception as e:
            logging.warning(f"Failed to save cache index: {e}")
    
    def _get_file_path(self, key: str) -> str:
        """Get file path for cache key"""
        safe_key = hashlib.md5(key.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{safe_key}.pkl")
    
    def get(self, key: str) -> Optional[CacheEntry]:
        with self._lock:
            if key not in self._index:
                return None
            
            file_path = self._get_file_path(key)
            try:
                with open(file_path, 'rb') as f:
                    entry = pickle.load(f)
                entry.access_count += 1
                
                # Update index
                self._index[key]['access_count'] = entry.access_count
                self._save_index()
                
                return entry
            except Exception:
                # Remove corrupted entry
                self._index.pop(key, None)
                self._save_index()
                return None
    
    def set(self, key: str, entry: CacheEntry) -> None:
        with self._lock:
            # Implement size limit
            if len(self._index) >= self.max_size and key not in self._index:
                self._cleanup_old_entries()
            
            file_path = self._get_file_path(key)
            try:
                with open(file_path, 'wb') as f:
                    pickle.dump(entry, f)
                
                # Update index
                self._index[key] = {
                    'timestamp': entry.timestamp.isoformat(),
                    'access_count': entry.access_count,
                    'source_type': entry.source_type,
                    'cost_saved': entry.cost_saved
                }
                self._save_index()
            except Exception as e:
                logging.warning(f"Failed to save cache entry: {e}")
    
    def delete(self, key: str) -> bool:
        with self._lock:
            if key not in self._index:
                return False
            
            file_path = self._get_file_path(key)
            try:
                os.remove(file_path)
            except FileNotFoundError:
                pass
            
            self._index.pop(key, None)
            self._save_index()
            return True
    
    def clear(self) -> None:
        with self._lock:
            # Remove all cache files
            for key in list(self._index.keys()):
                file_path = self._get_file_path(key)
                try:
                    os.remove(file_path)
                except FileNotFoundError:
                    pass
            
            self._index.clear()
            self._save_index()
    
    def keys(self) -> List[str]:
        with self._lock:
            return list(self._index.keys())
    
    def size(self) -> int:
        with self._lock:
            return len(self._index)
    
    def _cleanup_old_entries(self) -> None:
        """Remove old entries to make space"""
        # Sort by access count and timestamp
        sorted_keys = sorted(
            self._index.keys(),
            key=lambda k: (
                self._index[k]['access_count'],
                self._index[k]['timestamp']
            )
        )
        
        # Remove oldest 20% of entries
        num_to_remove = max(1, len(sorted_keys) // 5)
        for i in range(num_to_remove):
            self.delete(sorted_keys[i])


class EmbeddingCache:
    """Main embedding cache interface with cost tracking"""
    
    def __init__(
        self,
        backend: Optional[CacheBackend] = None,
        embedding_cost_per_token: float = 0.0001,  # OpenAI pricing
        enable_logging: bool = True
    ):
        self.backend = backend or MemoryCache()
        self.embedding_cost_per_token = embedding_cost_per_token
        self.stats = CacheStats()
        
        # Setup logging
        if enable_logging:
            logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Thread-safe stats update
        self._stats_lock = threading.RLock()
    
    def _generate_key(self, text: str, source_type: str = "unknown") -> str:
        """Generate cache key from text content"""
        content = f"{source_type}:{text}".encode('utf-8')
        return hashlib.sha256(content).hexdigest()
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for cost calculation"""
        # Simple estimation: ~4 characters per token for English
        return max(1, len(text) // 4)
    
    def _calculate_cost_saved(self, text: str) -> float:
        """Calculate cost saved by cache hit"""
        tokens = self._estimate_tokens(text)
        return tokens * self.embedding_cost_per_token
    
    def get_embedding(
        self,
        text: str,
        source_type: str = "unknown",
        source_id: str = ""
    ) -> Optional[List[float]]:
        """
        Get cached embedding for text
        
        Args:
            text: Text content to get embedding for
            source_type: Type of source (document, url, query, chunk)
            source_id: Identifier for the source
            
        Returns:
            Cached embedding vector or None if not found
        """
        key = self._generate_key(text, source_type)
        
        with self._stats_lock:
            self.stats.total_requests += 1
        
        entry = self.backend.get(key)
        
        if entry:
            # Cache hit
            with self._stats_lock:
                self.stats.hits += 1
                cost_saved = self._calculate_cost_saved(text)
                self.stats.total_cost_saved += cost_saved
                entry.cost_saved += cost_saved
            
            self.logger.info(
                f"🎯 Cache HIT for {source_type}: "
                f"saved ~${cost_saved:.4f} "
                f"(hit_rate: {self.stats.hit_rate:.1f}%)"
            )
            
            return entry.embedding
        else:
            # Cache miss
            with self._stats_lock:
                self.stats.misses += 1
            
            self.logger.info(
                f"❌ Cache MISS for {source_type}: "
                f"will generate embedding "
                f"(hit_rate: {self.stats.hit_rate:.1f}%)"
            )
            
            return None
    
    def store_embedding(
        self,
        text: str,
        embedding: List[float],
        source_type: str = "unknown",
        source_id: str = ""
    ) -> None:
        """
        Store embedding in cache
        
        Args:
            text: Original text content
            embedding: Generated embedding vector
            source_type: Type of source (document, url, query, chunk)
            source_id: Identifier for the source
        """
        key = self._generate_key(text, source_type)
        content_hash = hashlib.md5(text.encode()).hexdigest()
        
        entry = CacheEntry(
            embedding=embedding,
            timestamp=datetime.now(),
            content_hash=content_hash,
            source_type=source_type,
            cost_saved=0.0
        )
        
        self.backend.set(key, entry)
        
        with self._stats_lock:
            self.stats.cache_size = self.backend.size()
        
        self.logger.info(
            f"💾 Stored embedding for {source_type}: "
            f"cache_size={self.stats.cache_size}"
        )
    
    def get_or_generate_embedding(
        self,
        text: str,
        embedding_function,
        source_type: str = "unknown",
        source_id: str = ""
    ) -> List[float]:
        """
        Get cached embedding or generate new one
        
        Args:
            text: Text to get embedding for
            embedding_function: Function to generate embedding if not cached
            source_type: Type of source (document, url, query, chunk)
            source_id: Identifier for the source
            
        Returns:
            Embedding vector (from cache or newly generated)
        """
        # Try to get from cache first
        cached_embedding = self.get_embedding(text, source_type, source_id)
        if cached_embedding is not None:
            return cached_embedding
        
        # Generate new embedding
        self.logger.info(f"🔄 Generating new embedding for {source_type}")
        embedding = embedding_function(text)
        
        # Store in cache for future use
        self.store_embedding(text, embedding, source_type, source_id)
        
        return embedding
    
    def get_stats(self) -> CacheStats:
        """Get cache statistics"""
        with self._stats_lock:
            self.stats.cache_size = self.backend.size()
            return self.stats
    
    def clear_cache(self) -> None:
        """Clear all cache entries"""
        self.backend.clear()
        with self._stats_lock:
            self.stats = CacheStats()
        self.logger.info("🗑️ Cache cleared")
    
    def cleanup_old_entries(self, max_age_days: int = 30) -> int:
        """
        Remove entries older than specified days
        
        Args:
            max_age_days: Maximum age of entries to keep
            
        Returns:
            Number of entries removed
        """
        cutoff_date = datetime.now() - timedelta(days=max_age_days)
        removed_count = 0
        
        for key in self.backend.keys():
            entry = self.backend.get(key)
            if entry and entry.timestamp < cutoff_date:
                self.backend.delete(key)
                removed_count += 1
        
        with self._stats_lock:
            self.stats.last_cleanup = datetime.now()
            self.stats.cache_size = self.backend.size()
        
        self.logger.info(f"🧹 Cleanup completed: removed {removed_count} old entries")
        return removed_count
    
    def export_stats(self) -> Dict[str, Any]:
        """Export cache statistics as dictionary"""
        stats = self.get_stats()
        return {
            "cache_stats": asdict(stats),
            "backend_type": type(self.backend).__name__,
            "embedding_cost_per_token": self.embedding_cost_per_token
        }


# Factory function for easy cache creation
def create_embedding_cache(
    cache_type: str = "memory",
    cache_dir: str = ".embedding_cache",
    max_size: int = 1000,
    embedding_cost_per_token: float = 0.0001,
    enable_logging: bool = True
) -> EmbeddingCache:
    """
    Factory function to create embedding cache with specified backend
    
    Args:
        cache_type: "memory" or "file"
        cache_dir: Directory for file cache (if using file backend)
        max_size: Maximum cache size
        embedding_cost_per_token: Cost per token for cost calculation
        enable_logging: Enable cache logging
        
    Returns:
        Configured EmbeddingCache instance
    """
    if cache_type.lower() == "file":
        backend = FileCache(cache_dir=cache_dir, max_size=max_size)
    else:
        backend = MemoryCache(max_size=max_size)
    
    return EmbeddingCache(
        backend=backend,
        embedding_cost_per_token=embedding_cost_per_token,
        enable_logging=enable_logging
    )


if __name__ == "__main__":
    # Example usage and testing
    cache = create_embedding_cache(cache_type="memory")
    
    # Simulate embedding function
    def fake_embed(text: str) -> List[float]:
        import random
        return [random.random() for _ in range(1536)]  # OpenAI embedding size
    
    # Test caching
    text1 = "This is a test document"
    text2 = "This is another test document"
    
    # First access - should be cache miss
    embedding1 = cache.get_or_generate_embedding(text1, fake_embed, "document", "doc1")
    print(f"Generated embedding length: {len(embedding1)}")
    
    # Second access - should be cache hit
    embedding1_cached = cache.get_or_generate_embedding(text1, fake_embed, "document", "doc1")
    print(f"Same embedding: {embedding1 == embedding1_cached}")
    
    # Different text - should be cache miss
    embedding2 = cache.get_or_generate_embedding(text2, fake_embed, "document", "doc2")
    
    # Print stats
    stats = cache.get_stats()
    print(f"Cache stats: {cache.export_stats()}")