"""
Enhanced RAG Retrieval Module
Production-grade retrieval with configurable Top-K and re-ranking capabilities
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st


@dataclass
class RetrievalResult:
    """Enhanced retrieval result with scores and metadata"""
    chunk_content: str
    score: float
    metadata: Dict[str, Any]
    chunk_id: str
    source: str


@dataclass
class RetrievalConfig:
    """Configuration for enhanced retrieval"""
    initial_k: int = 10  # Initial retrieval count (should be > final_k)
    final_k: int = 5     # Final number of chunks after re-ranking
    max_k: int = 20      # Maximum allowed k value
    min_k: int = 1       # Minimum allowed k value
    similarity_threshold: float = 0.0  # Minimum similarity threshold
    rerank_enabled: bool = True  # Enable/disable re-ranking


class EnhancedRetriever:
    """
    Production-grade retriever with configurable Top-K and re-ranking capabilities
    """
    
    def __init__(self, vectorstore, embeddings_model, config: RetrievalConfig = None):
        self.vectorstore = vectorstore
        self.embeddings_model = embeddings_model
        self.config = config or RetrievalConfig()
        
        # Validate configuration
        self._validate_config()
    
    def _validate_config(self):
        """Validate retrieval configuration"""
        if self.config.final_k > self.config.initial_k:
            self.config.initial_k = min(self.config.final_k * 2, self.config.max_k)
        
        if self.config.final_k > self.config.max_k:
            self.config.final_k = self.config.max_k
            
        if self.config.final_k < self.config.min_k:
            self.config.final_k = self.config.min_k
    
    def update_config(self, **kwargs):
        """Update retrieval configuration dynamically"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        self._validate_config()
    
    def retrieve_and_rerank(self, query: str) -> List[RetrievalResult]:
        """
        Enhanced retrieval with re-ranking
        
        Args:
            query: Search query string
            
        Returns:
            List of RetrievalResult objects with scores and metadata
        """
        try:
            # Step 1: Initial retrieval with higher k
            initial_docs = self.vectorstore.similarity_search_with_score(
                query, 
                k=self.config.initial_k
            )
            
            if not initial_docs:
                return []
            
            # Step 2: Prepare for re-ranking if enabled
            if self.config.rerank_enabled and len(initial_docs) > self.config.final_k:
                return self._rerank_documents(query, initial_docs)
            else:
                return self._format_results_without_rerank(initial_docs)
                
        except Exception as e:
            st.error(f"Retrieval error: {str(e)}")
            return []
    
    def _rerank_documents(self, query: str, initial_docs: List[Tuple]) -> List[RetrievalResult]:
        """
        Re-rank documents using cosine similarity
        
        Args:
            query: Original search query
            initial_docs: List of (document, score) tuples from initial retrieval
            
        Returns:
            Re-ranked list of RetrievalResult objects
        """
        try:
            # Get query embedding
            query_embedding = self.embeddings_model.embed_query(query)
            
            # Get chunk embeddings and prepare for similarity calculation
            chunks_data = []
            chunk_texts = []
            
            for doc, initial_score in initial_docs:
                chunks_data.append((doc, initial_score))
                chunk_texts.append(doc.page_content)
            
            # Get embeddings for all chunks
            chunk_embeddings = self.embeddings_model.embed_documents(chunk_texts)
            
            # Calculate cosine similarity scores
            similarity_scores = []
            for chunk_emb in chunk_embeddings:
                # Reshape embeddings for cosine_similarity
                query_emb_2d = np.array(query_embedding).reshape(1, -1)
                chunk_emb_2d = np.array(chunk_emb).reshape(1, -1)
                
                # Calculate cosine similarity
                similarity = cosine_similarity(query_emb_2d, chunk_emb_2d)[0][0]
                similarity_scores.append(similarity)
            
            # Combine initial scores with re-ranking scores
            enhanced_results = []
            for i, ((doc, initial_score), similarity_score) in enumerate(zip(chunks_data, similarity_scores)):
                # Combine scores (weighted average)
                combined_score = 0.4 * (1.0 - initial_score) + 0.6 * similarity_score
                
                # Apply similarity threshold
                if similarity_score >= self.config.similarity_threshold:
                    result = RetrievalResult(
                        chunk_content=doc.page_content,
                        score=combined_score,
                        metadata=doc.metadata,
                        chunk_id=f"chunk_{i}",
                        source=doc.metadata.get('source', 'unknown')
                    )
                    enhanced_results.append(result)
            
            # Sort by combined score (descending) and return top-k
            enhanced_results.sort(key=lambda x: x.score, reverse=True)
            return enhanced_results[:self.config.final_k]
            
        except Exception as e:
            st.warning(f"Re-ranking failed, using initial results: {str(e)}")
            return self._format_results_without_rerank(initial_docs)
    
    def _format_results_without_rerank(self, initial_docs: List[Tuple]) -> List[RetrievalResult]:
        """Format results without re-ranking"""
        results = []
        for i, (doc, score) in enumerate(initial_docs[:self.config.final_k]):
            result = RetrievalResult(
                chunk_content=doc.page_content,
                score=1.0 - score,  # Convert distance to similarity
                metadata=doc.metadata,
                chunk_id=f"chunk_{i}",
                source=doc.metadata.get('source', 'unknown')
            )
            results.append(result)
        
        return results
    
    def get_config_info(self) -> Dict[str, Any]:
        """Get current configuration information"""
        return {
            "initial_k": self.config.initial_k,
            "final_k": self.config.final_k,
            "max_k": self.config.max_k,
            "rerank_enabled": self.config.rerank_enabled,
            "similarity_threshold": self.config.similarity_threshold
        }


def create_retrieval_config_ui() -> RetrievalConfig:
    """
    Create Streamlit UI for retrieval configuration
    
    Returns:
        RetrievalConfig object with user-selected parameters
    """
    with st.sidebar:
        st.markdown("### 🔍 Retrieval Configuration")
        
        # Top-K configuration
        final_k = st.slider(
            "Number of chunks to retrieve (k)",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of final chunks after retrieval and re-ranking"
        )
        
        # Re-ranking toggle
        rerank_enabled = st.checkbox(
            "Enable Re-ranking",
            value=True,
            help="Re-rank retrieved chunks using cosine similarity"
        )
        
        # Advanced settings
        with st.expander("⚙️ Advanced Settings"):
            initial_k = st.slider(
                "Initial retrieval count",
                min_value=final_k,
                max_value=30,
                value=min(final_k * 2, 20),
                help="Number of chunks to retrieve before re-ranking"
            )
            
            similarity_threshold = st.slider(
                "Similarity threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1,
                help="Minimum similarity score to include chunks"
            )
        
        # Configuration summary
        st.markdown("**Current Settings:**")
        st.text(f"Final chunks: {final_k}")
        st.text(f"Initial retrieval: {initial_k}")
        st.text(f"Re-ranking: {'Enabled' if rerank_enabled else 'Disabled'}")
        st.text(f"Threshold: {similarity_threshold}")
    
    return RetrievalConfig(
        initial_k=initial_k,
        final_k=final_k,
        max_k=20,
        similarity_threshold=similarity_threshold,
        rerank_enabled=rerank_enabled
    )


def format_retrieval_results(results: List[RetrievalResult]) -> str:
    """
    Format retrieval results for display
    
    Args:
        results: List of RetrievalResult objects
        
    Returns:
        Formatted string for context
    """
    if not results:
        return "No relevant context found."
    
    formatted_context = []
    for i, result in enumerate(results, 1):
        context_section = f"[Context {i} - Score: {result.score:.3f}]\n{result.chunk_content}"
        formatted_context.append(context_section)
    
    return "\n\n".join(formatted_context)


def display_retrieval_results(results: List[RetrievalResult]):
    """
    Display retrieval results in Streamlit UI with enhanced information
    
    Args:
        results: List of RetrievalResult objects
    """
    if not results:
        st.info("No context retrieved.")
        return
    
    st.markdown(f"### 📄 Retrieved Context ({len(results)} chunks)")
    
    for i, result in enumerate(results, 1):
        with st.expander(f"📑 Chunk {i} - Similarity: {result.score:.3f} - Source: {result.source}"):
            st.markdown(f"**Chunk ID:** `{result.chunk_id}`")
            st.markdown(f"**Similarity Score:** `{result.score:.4f}`")
            st.markdown(f"**Source:** `{result.source}`")
            
            # Display metadata if available
            if result.metadata:
                metadata_str = ", ".join([f"{k}: {v}" for k, v in result.metadata.items() if k != 'source'])
                if metadata_str:
                    st.markdown(f"**Metadata:** `{metadata_str}`")
            
            st.markdown("**Content:**")
            st.markdown(result.chunk_content)