"""
Offline RAG Evaluation Module
No external dependencies - uses local text similarity methods
"""

import logging
import numpy as np
from typing import List, Dict, Any, Union, Optional
from collections import Counter
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OfflineRAGEvaluator:
    """
    Offline RAG evaluation that works without external model downloads.
    Uses text-based similarity metrics and pattern matching.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.logger.info("🔧 Initializing Offline RAG Evaluator")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        # Convert to lowercase and split by non-alphanumeric characters
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def _get_stopwords(self) -> set:
        """Basic English stopwords"""
        return {
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 
            'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 
            'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 
            'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 
            'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 
            'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 
            'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
            'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 
            'after', 'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 
            'under', 'again', 'further', 'then', 'once'
        }
    
    def _cosine_similarity_simple(self, tokens1: List[str], tokens2: List[str]) -> float:
        """Simple cosine similarity based on token overlap"""
        if not tokens1 or not tokens2:
            return 0.0
        
        # Remove stopwords
        stopwords = self._get_stopwords()
        tokens1 = [t for t in tokens1 if t not in stopwords and len(t) > 2]
        tokens2 = [t for t in tokens2 if t not in stopwords and len(t) > 2]
        
        if not tokens1 or not tokens2:
            return 0.0
        
        # Create vocabulary and count vectors
        vocab = set(tokens1 + tokens2)
        vec1 = np.array([tokens1.count(word) for word in vocab])
        vec2 = np.array([tokens2.count(word) for word in vocab])
        
        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _jaccard_similarity(self, tokens1: List[str], tokens2: List[str]) -> float:
        """Jaccard similarity coefficient"""
        set1 = set(tokens1)
        set2 = set(tokens2)
        
        if not set1 and not set2:
            return 1.0
        
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        return intersection / union if union > 0 else 0.0
    
    def calculate_answer_relevance(self, answer: str, query: str) -> float:
        """
        Calculate relevance between answer and query using text similarity.
        
        Args:
            answer: The generated answer
            query: The original question/query
            
        Returns:
            Relevance score between 0 and 1
        """
        try:
            answer_tokens = self._tokenize(answer)
            query_tokens = self._tokenize(query)
            
            # Combine multiple similarity metrics
            cosine_sim = self._cosine_similarity_simple(answer_tokens, query_tokens)
            jaccard_sim = self._jaccard_similarity(answer_tokens, query_tokens)
            
            # Weighted average (cosine similarity is generally more reliable)
            relevance = (0.7 * cosine_sim) + (0.3 * jaccard_sim)
            
            self.logger.info(f"📊 Answer relevance: {relevance:.3f}")
            return float(relevance)
            
        except Exception as e:
            self.logger.error(f"Error calculating relevance: {e}")
            return 0.0
    
    def calculate_context_precision(self, answer: str, context: List[str]) -> float:
        """
        Calculate how well the answer is grounded in the provided context.
        
        Args:
            answer: The generated answer
            context: List of context chunks
            
        Returns:
            Precision score between 0 and 1
        """
        try:
            if not context:
                return 0.0
            
            answer_tokens = self._tokenize(answer)
            if not answer_tokens:
                return 0.0
            
            # Combine all context into one text
            full_context = " ".join(context)
            context_tokens = self._tokenize(full_context)
            
            # Calculate overlap
            answer_set = set(answer_tokens)
            context_set = set(context_tokens)
            
            # Remove stopwords for better precision
            stopwords = self._get_stopwords()
            answer_content = {t for t in answer_set if t not in stopwords and len(t) > 2}
            context_content = {t for t in context_set if t not in stopwords and len(t) > 2}
            
            if not answer_content:
                return 0.0
            
            # Calculate precision as overlap ratio
            overlap = len(answer_content.intersection(context_content))
            precision = overlap / len(answer_content)
            
            self.logger.info(f"📋 Context precision: {precision:.3f}")
            return float(precision)
            
        except Exception as e:
            self.logger.error(f"Error calculating precision: {e}")
            return 0.0
    
    def detect_hallucination(self, answer: str, context: List[str]) -> float:
        """
        Detect potential hallucination by checking answer grounding in context.
        
        Args:
            answer: The generated answer
            context: List of context chunks
            
        Returns:
            Hallucination score between 0 and 1 (1 = likely hallucination)
        """
        try:
            # Use inverse of context precision as hallucination indicator
            precision = self.calculate_context_precision(answer, context)
            hallucination_score = 1.0 - precision
            
            # Additional checks for common hallucination patterns
            answer_lower = answer.lower()
            
            # Check for unsupported claims
            claim_patterns = [
                r'according to recent studies',
                r'researchers have found',
                r'statistics show',
                r'data indicates',
                r'experts believe',
                r'it is estimated that'
            ]
            
            claim_count = 0
            for pattern in claim_patterns:
                if re.search(pattern, answer_lower):
                    claim_count += 1
            
            # Increase hallucination score for unsupported claims
            if claim_count > 0 and precision < 0.3:
                hallucination_score = min(1.0, hallucination_score + (claim_count * 0.1))
            
            self.logger.info(f"🚨 Hallucination score: {hallucination_score:.3f}")
            return float(hallucination_score)
            
        except Exception as e:
            self.logger.error(f"Error detecting hallucination: {e}")
            return 0.5  # Moderate uncertainty
    
    def evaluate_response(
        self, 
        query: str, 
        answer: str, 
        context: List[str],
        relevance_threshold: float = 0.7,
        precision_threshold: float = 0.8,
        hallucination_threshold: float = 0.6
    ) -> Dict[str, Any]:
        """
        Comprehensive evaluation of a RAG response.
        
        Args:
            query: The original question
            answer: The generated answer
            context: List of context chunks used
            relevance_threshold: Minimum relevance score
            precision_threshold: Minimum precision score
            hallucination_threshold: Maximum allowed hallucination score
            
        Returns:
            Dictionary with evaluation results
        """
        self.logger.info(f"🔍 Evaluating RAG response for query: '{query[:50]}...'")
        
        try:
            # Calculate metrics
            relevance = self.calculate_answer_relevance(answer, query)
            precision = self.calculate_context_precision(answer, context)
            hallucination = self.detect_hallucination(answer, context)
            
            # Overall quality assessment
            relevance_pass = relevance >= relevance_threshold
            precision_pass = precision >= precision_threshold
            hallucination_pass = hallucination <= hallucination_threshold
            
            # Calculate overall score (weighted average)
            overall_score = (0.4 * relevance) + (0.4 * precision) + (0.2 * (1 - hallucination))
            
            # Determine quality level
            if overall_score >= 0.8 and all([relevance_pass, precision_pass, hallucination_pass]):
                quality = "excellent"
            elif overall_score >= 0.6 and sum([relevance_pass, precision_pass, hallucination_pass]) >= 2:
                quality = "good"  
            elif overall_score >= 0.4:
                quality = "fair"
            else:
                quality = "poor"
            
            # Log warnings
            if not relevance_pass:
                self.logger.warning(f"⚠️ Low relevance: {relevance:.3f} < {relevance_threshold}")
            if not precision_pass:
                self.logger.warning(f"⚠️ Low precision: {precision:.3f} < {precision_threshold}")
            if not hallucination_pass:
                self.logger.warning(f"🚨 Potential hallucination detected (score: {hallucination:.3f} > {hallucination_threshold})")
            
            results = {
                "relevance": relevance,
                "precision": precision,
                "hallucination": hallucination,
                "overall_score": overall_score,
                "quality": quality,
                "thresholds": {
                    "relevance": relevance_threshold,
                    "precision": precision_threshold,
                    "hallucination": hallucination_threshold
                },
                "passes": {
                    "relevance": relevance_pass,
                    "precision": precision_pass,
                    "hallucination": hallucination_pass
                }
            }
            
            self.logger.info(f"📈 Evaluation completed: {quality} (Score: {overall_score:.3f})")
            return results
            
        except Exception as e:
            self.logger.error(f"Error in evaluation: {e}")
            return {
                "relevance": 0.0,
                "precision": 0.0, 
                "hallucination": 1.0,
                "overall_score": 0.0,
                "quality": "error",
                "error": str(e)
            }


# Convenience function for easy usage
def evaluate_rag_response(
    query: str,
    answer: str, 
    context: List[str],
    relevance_threshold: float = 0.7,
    precision_threshold: float = 0.8,
    hallucination_threshold: float = 0.6
) -> Dict[str, Any]:
    """
    Quick function to evaluate a RAG response using offline methods.
    """
    evaluator = OfflineRAGEvaluator()
    return evaluator.evaluate_response(
        query, answer, context,
        relevance_threshold, precision_threshold, hallucination_threshold
    )


if __name__ == "__main__":
    # Example usage
    evaluator = OfflineRAGEvaluator()
    
    query = "What is machine learning?"
    answer = "Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed."
    context = [
        "Machine learning is a method of data analysis that automates analytical model building.",
        "It is a branch of artificial intelligence based on the idea that systems can learn from data.",
        "Machine learning algorithms build mathematical models based on training data."
    ]
    
    results = evaluator.evaluate_response(query, answer, context)
    print(f"Evaluation Results: {results}")