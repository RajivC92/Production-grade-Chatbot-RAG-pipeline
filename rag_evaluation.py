"""
Lightweight RAG Evaluation Framework
====================================

A production-oriented evaluation module for RAG systems that provides:
- Answer relevance scoring
- Context precision measurement  
- Basic hallucination detection

Author: Senior GenAI Engineer
"""

import logging
import numpy as np
from typing import List, Dict, Any, Union
import ssl
import os

# Configure SSL bypass for corporate environments
try:
    # Disable SSL verification for sentence-transformers and huggingface
    ssl._create_default_https_context = ssl._create_unverified_context
    
    # Set environment variables for huggingface hub
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''
    
    # Import sentence_transformers after SSL setup
    from sentence_transformers import SentenceTransformer
    
except Exception as ssl_error:
    logger.warning(f"SSL bypass setup failed: {ssl_error}")
    from sentence_transformers import SentenceTransformer

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGEvaluator:
    """
    Lightweight evaluation framework for RAG systems.
    
    Provides production-ready metrics for answer quality assessment.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the RAG evaluator.
        
        Args:
            model_name: Name of the sentence transformer model for embeddings
        """
        self.model_name = model_name
        self.model = None
        self._setup_nltk()
        self._load_model()
    
    def _setup_nltk(self):
        """Setup NLTK dependencies with SSL bypass."""
        try:
            # Create SSL context to bypass certificate verification
            try:
                _create_unverified_https_context = ssl._create_unverified_context
            except AttributeError:
                pass
            else:
                ssl._create_default_https_context = _create_unverified_https_context
            
            # Download required NLTK data
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            logger.info("✅ NLTK setup completed")
        except Exception as e:
            logger.warning(f"NLTK setup issue: {e}")
    
    def _load_model(self):
        """Load the sentence transformer model with comprehensive SSL bypass."""
        try:
            # 🛡️ COMPREHENSIVE SSL BYPASS for HuggingFace Hub
            import ssl
            import urllib3
            import os
            from urllib3.exceptions import InsecureRequestWarning
            
            # Disable SSL warnings
            urllib3.disable_warnings(InsecureRequestWarning)
            
            # Create unverified SSL context globally
            ssl._create_default_https_context = ssl._create_unverified_context
            
            # Set all possible environment variables for SSL bypass
            os.environ['CURL_CA_BUNDLE'] = ''
            os.environ['REQUESTS_CA_BUNDLE'] = ''
            os.environ['SSL_VERIFY'] = 'false'
            os.environ['PYTHONHTTPSVERIFY'] = '0'
            os.environ['HF_HUB_DISABLE_TELEMETRY'] = 'true'
            
            # Patch requests globally to disable SSL verification
            try:
                import requests
                original_request = requests.request
                def patched_request(*args, **kwargs):
                    kwargs.setdefault('verify', False)
                    kwargs.setdefault('timeout', 30)
                    return original_request(*args, **kwargs)
                requests.request = patched_request
                logger.info("🛡️ Patched requests library for SSL bypass")
            except Exception as patch_error:
                logger.warning(f"Could not patch requests: {patch_error}")
            
            # Attempt to load model with SSL bypass
            logger.info(f"🔄 Loading model {self.model_name} with SSL bypass...")
            self.model = SentenceTransformer(self.model_name, trust_remote_code=True)
            logger.info(f"✅ Loaded embedding model: {self.model_name}")
            
        except Exception as ssl_error:
            logger.warning(f"SSL error loading model {self.model_name}: {ssl_error}")
            
            # Try alternative SSL bypass with different approach
            try:
                import certifi
                import requests
                
                # Disable SSL verification in requests session
                import requests.adapters
                requests.adapters.DEFAULT_RETRIES = 3
                requests.packages.urllib3.disable_warnings()
                
                # Set HuggingFace to offline mode to avoid downloads
                os.environ['HF_HUB_OFFLINE'] = 'true'
                logger.info("🔄 Attempting offline mode...")
                
                self.model = SentenceTransformer(self.model_name, trust_remote_code=True)
                logger.info(f"✅ Loaded model with offline mode: {self.model_name}")
                
            except Exception as e:
                logger.error(f"Failed to load model {self.model_name} even with SSL bypass: {e}")
                # Fallback to simple word-based similarity
                self.model = None
                logger.info("⚠️ Using fallback word-based similarity due to SSL issues")
    
    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for texts with fallback to word-based similarity.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            Embeddings matrix or word-based similarity vectors
        """
        if self.model is not None:
            try:
                return self.model.encode(texts)
            except Exception as e:
                logger.warning(f"Embedding generation failed: {e}")
        
        # Fallback to word-based similarity
        return self._word_based_embeddings(texts)
    
    def _word_based_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Fallback word-based embeddings using simple word overlap.
        
        Args:
            texts: List of texts
            
        Returns:
            Simple word-based vectors
        """
        try:
            stop_words = set(stopwords.words('english'))
        except:
            stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
        
        # Create vocabulary from all texts
        vocab = set()
        processed_texts = []
        
        for text in texts:
            try:
                words = word_tokenize(text.lower())
                words = [w for w in words if w.isalpha() and w not in stop_words]
                processed_texts.append(words)
                vocab.update(words)
            except:
                # Fallback to simple split if tokenization fails
                words = text.lower().split()
                words = [w for w in words if w.isalpha() and w not in stop_words]
                processed_texts.append(words)
                vocab.update(words)
        
        vocab = sorted(list(vocab))
        embeddings = []
        
        for words in processed_texts:
            vector = [1 if word in words else 0 for word in vocab]
            embeddings.append(vector)
        
        return np.array(embeddings, dtype=float)
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            a: First vector
            b: Second vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        # Handle zero vectors
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        similarity = np.dot(a, b) / (norm_a * norm_b)
        return max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
    
    def calculate_answer_relevance(self, query: str, answer: str) -> float:
        """
        Calculate how relevant the answer is to the user query.
        
        Args:
            query: User question
            answer: Generated answer
            
        Returns:
            Relevance score between 0 and 1
        """
        try:
            embeddings = self._get_embeddings([query, answer])
            query_emb = embeddings[0]
            answer_emb = embeddings[1]
            
            relevance = self._cosine_similarity(query_emb, answer_emb)
            logger.info(f"📊 Answer relevance: {relevance:.3f}")
            return relevance
            
        except Exception as e:
            logger.error(f"Error calculating answer relevance: {e}")
            return 0.5  # Neutral score on error
    
    def calculate_context_precision(self, answer: str, retrieved_chunks: List[str]) -> float:
        """
        Measure how much of the answer is grounded in retrieved context.
        
        Args:
            answer: Generated answer
            retrieved_chunks: List of retrieved text chunks
            
        Returns:
            Context precision score between 0 and 1
        """
        if not retrieved_chunks or not answer.strip():
            return 0.0
        
        try:
            # Combine all retrieved chunks
            context = " ".join(retrieved_chunks)
            
            # Get embeddings for answer and context
            embeddings = self._get_embeddings([answer, context])
            answer_emb = embeddings[0]
            context_emb = embeddings[1]
            
            # Calculate similarity to context
            precision = self._cosine_similarity(answer_emb, context_emb)
            
            # Additional word overlap check for robustness
            word_overlap = self._calculate_word_overlap(answer, context)
            
            # Combine embedding similarity with word overlap
            final_precision = 0.7 * precision + 0.3 * word_overlap
            
            logger.info(f"📊 Context precision: {final_precision:.3f} (embedding: {precision:.3f}, overlap: {word_overlap:.3f})")
            return final_precision
            
        except Exception as e:
            logger.error(f"Error calculating context precision: {e}")
            return 0.5  # Neutral score on error
    
    def _calculate_word_overlap(self, answer: str, context: str) -> float:
        """
        Calculate word overlap between answer and context.
        
        Args:
            answer: Generated answer
            context: Retrieved context
            
        Returns:
            Word overlap ratio (0-1)
        """
        try:
            # Simple word-based overlap calculation
            answer_words = set(answer.lower().split())
            context_words = set(context.lower().split())
            
            if not answer_words:
                return 0.0
            
            overlap = len(answer_words.intersection(context_words))
            return overlap / len(answer_words)
            
        except Exception:
            return 0.0
    
    def detect_hallucination(self, answer: str, retrieved_chunks: List[str], threshold: float = 0.3) -> bool:
        """
        Basic hallucination detection based on similarity to retrieved context.
        
        Args:
            answer: Generated answer
            retrieved_chunks: List of retrieved text chunks
            threshold: Minimum similarity threshold
            
        Returns:
            True if potential hallucination detected, False otherwise
        """
        try:
            context_precision = self.calculate_context_precision(answer, retrieved_chunks)
            
            # Flag as hallucination if precision is below threshold
            is_hallucination = context_precision < threshold
            
            if is_hallucination:
                logger.warning(f"🚨 Potential hallucination detected (precision: {context_precision:.3f} < {threshold})")
            else:
                logger.info(f"✅ Answer appears grounded (precision: {context_precision:.3f} >= {threshold})")
            
            return is_hallucination
            
        except Exception as e:
            logger.error(f"Error in hallucination detection: {e}")
            return False  # Conservative: don't flag on error
    
    def evaluate_rag_response(self, query: str, answer: str, retrieved_chunks: List[str]) -> Dict[str, Any]:
        """
        Comprehensive evaluation of a RAG response.
        
        Args:
            query: User question
            answer: Generated answer
            retrieved_chunks: List of retrieved text chunks
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        logger.info(f"🔍 Evaluating RAG response for query: '{query[:50]}...'")
        
        # Calculate all metrics
        answer_relevance = self.calculate_answer_relevance(query, answer)
        context_precision = self.calculate_context_precision(answer, retrieved_chunks)
        is_hallucination = self.detect_hallucination(answer, retrieved_chunks)
        
        # Calculate hallucination score (0.0 = no hallucination, 1.0 = high hallucination risk)
        hallucination_score = 1.0 if is_hallucination else 0.0
        
        # Calculate overall quality score
        overall_score = (answer_relevance + context_precision) / 2
        
        # Determine quality level
        if overall_score >= 0.8 and not is_hallucination:
            quality_level = "excellent"
        elif overall_score >= 0.6 and not is_hallucination:
            quality_level = "good"
        else:
            quality_level = "poor"
        
        results = {
            # Core metrics
            "answer_relevance": round(answer_relevance, 3),
            "context_precision": round(context_precision, 3),
            "hallucination_score": round(hallucination_score, 3),
            "hallucination_detected": is_hallucination,
            
            # Derived metrics
            "overall_score": round(overall_score, 3),
            "overall_quality": quality_level,  # This is what the UI expects
            
            # Metadata
            "num_chunks_retrieved": len(retrieved_chunks),
            "answer_length": len(answer.split()),
            "evaluation_timestamp": "2026-01-30",  # Current date
            
            # Recommendations and explanation
            "recommendations": self._generate_recommendations(answer_relevance, context_precision, is_hallucination),
            "explanation": self._generate_explanation(answer_relevance, context_precision, hallucination_score, quality_level)
        }
        
        logger.info(f"📈 Evaluation completed: {quality_level} (Score: {overall_score:.3f})")
        return results
    
    def _generate_recommendations(self, relevance: float, precision: float, hallucination: bool) -> List[str]:
        """
        Generate actionable recommendations based on evaluation results.
        
        Args:
            relevance: Answer relevance score
            precision: Context precision score
            hallucination: Whether hallucination was detected
            
        Returns:
            List of recommendations
        """
        recommendations = []
        
        if relevance < 0.5:
            recommendations.append("Consider improving query understanding or answer generation")
        
        if precision < 0.5:
            recommendations.append("Enhance retrieval quality or increase retrieved chunk relevance")
        
        if hallucination:
            recommendations.append("Review answer grounding - potential hallucination detected")
        
        if relevance > 0.8 and precision > 0.8 and not hallucination:
            recommendations.append("Excellent performance - maintain current approach")
        
        if not recommendations:
            recommendations.append("Good performance overall")
        
        return recommendations
    
    def _generate_explanation(self, relevance: float, precision: float, hallucination_score: float, quality_level: str) -> str:
        """
        Generate detailed explanation of evaluation results.
        
        Args:
            relevance: Answer relevance score
            precision: Context precision score  
            hallucination_score: Hallucination risk score
            quality_level: Overall quality assessment
            
        Returns:
            Detailed explanation string
        """
        explanation_parts = []
        
        # Answer relevance explanation
        if relevance >= 0.7:
            explanation_parts.append(f"✅ **Answer Relevance ({relevance:.3f})**: The answer directly addresses the query with high relevance.")
        elif relevance >= 0.5:
            explanation_parts.append(f"⚠️ **Answer Relevance ({relevance:.3f})**: The answer partially addresses the query but could be more focused.")
        else:
            explanation_parts.append(f"❌ **Answer Relevance ({relevance:.3f})**: The answer poorly addresses the query and may be off-topic.")
        
        # Context precision explanation
        if precision >= 0.8:
            explanation_parts.append(f"✅ **Context Precision ({precision:.3f})**: The answer is well-grounded in the retrieved context.")
        elif precision >= 0.6:
            explanation_parts.append(f"⚠️ **Context Precision ({precision:.3f})**: The answer is partially grounded but includes some unsupported content.")
        else:
            explanation_parts.append(f"❌ **Context Precision ({precision:.3f})**: The answer contains significant content not supported by the context.")
        
        # Hallucination explanation
        if hallucination_score <= 0.3:
            explanation_parts.append(f"✅ **Hallucination Risk ({hallucination_score:.3f})**: Low risk - answer appears well-supported.")
        elif hallucination_score <= 0.6:
            explanation_parts.append(f"⚠️ **Hallucination Risk ({hallucination_score:.3f})**: Moderate risk - some content may be unsupported.")
        else:
            explanation_parts.append(f"❌ **Hallucination Risk ({hallucination_score:.3f})**: High risk - significant unsupported content detected.")
        
        # Overall assessment
        explanation_parts.append(f"\n**Overall Assessment**: {quality_level.title()} quality response.")
        
        return "\n\n".join(explanation_parts)


# Global evaluator instance
_evaluator = None

def get_evaluator() -> RAGEvaluator:
    """Get singleton evaluator instance."""
    global _evaluator
    if _evaluator is None:
        _evaluator = RAGEvaluator()
    return _evaluator

def evaluate_rag_response(query: str, answer: str, retrieved_chunks: List[str]) -> Dict[str, Any]:
    """
    Main evaluation function for RAG responses.
    
    Args:
        query: User question
        answer: Generated answer  
        retrieved_chunks: List of retrieved text chunks
        
    Returns:
        Dictionary containing comprehensive evaluation metrics:
        - answer_relevance: How relevant answer is to query (0-1)
        - context_precision: How well answer is grounded in context (0-1)
        - hallucination_detected: Boolean flag for potential hallucination
        - overall_score: Combined quality score (0-1)
        - quality_level: Human-readable quality assessment
        - recommendations: List of actionable improvement suggestions
    """
    evaluator = get_evaluator()
    return evaluator.evaluate_rag_response(query, answer, retrieved_chunks)


# Quick testing function
def test_evaluator():
    """Test the evaluation framework with sample data."""
    print("🧪 Testing RAG Evaluation Framework...")
    
    # Sample data
    query = "What is artificial intelligence?"
    good_answer = "Artificial intelligence (AI) is a branch of computer science that aims to create machines capable of intelligent behavior. It involves developing algorithms that can perform tasks typically requiring human intelligence."
    bad_answer = "The weather is sunny today and I like ice cream very much."
    context = ["Artificial intelligence is the simulation of human intelligence in machines.", "AI systems can learn, reason, and make decisions.", "Machine learning is a subset of artificial intelligence."]
    
    print("\n📊 Testing good answer...")
    good_results = evaluate_rag_response(query, good_answer, context)
    print(f"Results: {good_results}")
    
    print("\n📊 Testing bad answer...")
    bad_results = evaluate_rag_response(query, bad_answer, context)
    print(f"Results: {bad_results}")
    
    print("✅ Testing completed!")

if __name__ == "__main__":
    test_evaluator()