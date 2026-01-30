"""
Cost-Aware LLM Invocation Layer
Provides token usage tracking and cost estimation for LLM requests
"""

import logging
import time
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.llms import LLMResult
import json

# Configure logging
logger = logging.getLogger(__name__)

@dataclass
class TokenUsage:
    """Token usage information for a single LLM request."""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    
    def to_dict(self) -> Dict[str, int]:
        """Convert to dictionary format."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens
        }

@dataclass
class CostEstimate:
    """Cost estimation for a single LLM request."""
    prompt_cost: float
    completion_cost: float
    total_cost: float
    currency: str = "USD"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "prompt_cost": round(self.prompt_cost, 6),
            "completion_cost": round(self.completion_cost, 6), 
            "total_cost": round(self.total_cost, 6),
            "currency": self.currency
        }

@dataclass
class LLMResponse:
    """Complete LLM response with metadata."""
    content: str
    token_usage: TokenUsage
    cost_estimate: CostEstimate
    model: str
    timestamp: float
    response_time: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "content": self.content,
            "token_usage": self.token_usage.to_dict(),
            "cost_estimate": self.cost_estimate.to_dict(),
            "model": self.model,
            "timestamp": self.timestamp,
            "response_time": round(self.response_time, 3)
        }

class ModelPricing:
    """Configurable pricing for different OpenAI models."""
    
    # Pricing per 1M tokens (as of January 2026)
    PRICING = {
        "gpt-4": {
            "prompt_cost_per_1m": 30.00,
            "completion_cost_per_1m": 60.00
        },
        "gpt-4o": {
            "prompt_cost_per_1m": 2.50,
            "completion_cost_per_1m": 10.00
        },
        "gpt-4o-mini": {
            "prompt_cost_per_1m": 0.15,
            "completion_cost_per_1m": 0.60
        },
        "gpt-3.5-turbo": {
            "prompt_cost_per_1m": 0.50,
            "completion_cost_per_1m": 1.50
        }
    }
    
    @classmethod
    def get_pricing(cls, model: str) -> Dict[str, float]:
        """Get pricing for a specific model."""
        # Normalize model name
        model_key = model.lower()
        if model_key.startswith("gpt-4o-mini"):
            model_key = "gpt-4o-mini"
        elif model_key.startswith("gpt-4o"):
            model_key = "gpt-4o"
        elif model_key.startswith("gpt-4"):
            model_key = "gpt-4"
        elif model_key.startswith("gpt-3.5"):
            model_key = "gpt-3.5-turbo"
        
        return cls.PRICING.get(model_key, cls.PRICING["gpt-4o"])  # Default to gpt-4o
    
    @classmethod
    def calculate_cost(cls, model: str, token_usage: TokenUsage) -> CostEstimate:
        """Calculate cost estimate for token usage."""
        pricing = cls.get_pricing(model)
        
        # Calculate costs (pricing is per 1M tokens)
        prompt_cost = (token_usage.prompt_tokens / 1_000_000) * pricing["prompt_cost_per_1m"]
        completion_cost = (token_usage.completion_tokens / 1_000_000) * pricing["completion_cost_per_1m"]
        total_cost = prompt_cost + completion_cost
        
        return CostEstimate(
            prompt_cost=prompt_cost,
            completion_cost=completion_cost,
            total_cost=total_cost
        )

class CostAwareLLM:
    """
    Cost-aware wrapper for LangChain LLMs with comprehensive tracking.
    
    Features:
    - Token usage tracking
    - Cost estimation with configurable pricing
    - Request logging with structured metadata
    - SSL bypass support for corporate environments
    """
    
    def __init__(self, 
                 model: str = "gpt-4o",
                 api_key: str = None,
                 temperature: float = 0.2,
                 max_tokens: Optional[int] = None,
                 ssl_bypass: bool = True,
                 log_requests: bool = True):
        """
        Initialize cost-aware LLM wrapper.
        
        Args:
            model: OpenAI model name
            api_key: OpenAI API key
            temperature: Model temperature
            max_tokens: Maximum tokens for completion
            ssl_bypass: Whether to bypass SSL verification
            log_requests: Whether to log requests
        """
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ssl_bypass = ssl_bypass
        self.log_requests = log_requests
        
        # Initialize LLM
        self._init_llm()
        
        # Cost tracking
        self.total_requests = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.request_history = []
    
    def _init_llm(self):
        """Initialize the LangChain LLM with SSL bypass if needed."""
        try:
            if self.ssl_bypass:
                import httpx
                ssl_bypass_client = httpx.Client(
                    verify=False,
                    timeout=60.0,
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
                )
                
                self.llm = ChatOpenAI(
                    model=self.model,
                    openai_api_key=self.api_key,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    http_client=ssl_bypass_client
                )
            else:
                self.llm = ChatOpenAI(
                    model=self.model,
                    openai_api_key=self.api_key,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                
            logger.info(f"✅ Cost-aware LLM initialized: {self.model}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize LLM: {e}")
            raise
    
    def get_llm_response(self, prompt: str, context: str = "") -> Tuple[str, TokenUsage, CostEstimate]:
        """
        Get LLM response with cost tracking.
        
        Args:
            prompt: User prompt/question
            context: Additional context for the prompt
            
        Returns:
            Tuple of (response_content, token_usage, cost_estimate)
        """
        start_time = time.time()
        
        try:
            # Create prompt template
            if context:
                prompt_template = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful assistant that answers questions based on the provided context."),
                    ("user", "Question: {question}\nContext: {context}")
                ])
                formatted_input = {"question": prompt, "context": context}
            else:
                prompt_template = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful assistant."),
                    ("user", "{question}")
                ])
                formatted_input = {"question": prompt}
            
            # Create chain
            chain = prompt_template | self.llm
            
            # Invoke with usage tracking
            response = chain.invoke(formatted_input)
            
            # Extract token usage from response
            token_usage = self._extract_token_usage(response)
            
            # Calculate cost
            cost_estimate = ModelPricing.calculate_cost(self.model, token_usage)
            
            # Update tracking
            self._update_tracking(token_usage, cost_estimate)
            
            # Log request
            response_time = time.time() - start_time
            if self.log_requests:
                self._log_request(prompt, context, response.content, token_usage, cost_estimate, response_time)
            
            return response.content, token_usage, cost_estimate
            
        except Exception as e:
            logger.error(f"❌ LLM request failed: {e}")
            # Return empty response with zero costs
            empty_usage = TokenUsage(0, 0, 0)
            empty_cost = CostEstimate(0.0, 0.0, 0.0)
            return f"Error: {str(e)}", empty_usage, empty_cost
    
    def get_enhanced_response(self, prompt: str, context: str = "") -> LLMResponse:
        """
        Get enhanced LLM response with complete metadata.
        
        Args:
            prompt: User prompt/question
            context: Additional context for the prompt
            
        Returns:
            LLMResponse object with complete metadata
        """
        start_time = time.time()
        content, token_usage, cost_estimate = self.get_llm_response(prompt, context)
        response_time = time.time() - start_time
        
        return LLMResponse(
            content=content,
            token_usage=token_usage,
            cost_estimate=cost_estimate,
            model=self.model,
            timestamp=start_time,
            response_time=response_time
        )
    
    def _extract_token_usage(self, response) -> TokenUsage:
        """Extract token usage from LangChain response."""
        try:
            # LangChain response should have usage_metadata
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = response.usage_metadata
                return TokenUsage(
                    prompt_tokens=getattr(usage, 'input_tokens', 0),
                    completion_tokens=getattr(usage, 'output_tokens', 0),
                    total_tokens=getattr(usage, 'total_tokens', 0)
                )
            
            # Fallback: estimate tokens (rough approximation)
            prompt_tokens = len(str(response).split()) * 1.3  # Rough estimate
            completion_tokens = len(response.content.split()) * 1.3
            total_tokens = int(prompt_tokens + completion_tokens)
            
            logger.warning("⚠️ Using estimated token counts (actual usage unavailable)")
            return TokenUsage(
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                total_tokens=total_tokens
            )
            
        except Exception as e:
            logger.warning(f"⚠️ Failed to extract token usage: {e}")
            # Return minimal estimates
            return TokenUsage(
                prompt_tokens=100,  # Conservative estimate
                completion_tokens=50,
                total_tokens=150
            )
    
    def _update_tracking(self, token_usage: TokenUsage, cost_estimate: CostEstimate):
        """Update internal tracking metrics."""
        self.total_requests += 1
        self.total_tokens += token_usage.total_tokens
        self.total_cost += cost_estimate.total_cost
    
    def _log_request(self, prompt: str, context: str, response: str, 
                    token_usage: TokenUsage, cost_estimate: CostEstimate, response_time: float):
        """Log request with structured metadata."""
        log_entry = {
            "timestamp": time.time(),
            "model": self.model,
            "prompt_length": len(prompt),
            "context_length": len(context),
            "response_length": len(response),
            "token_usage": token_usage.to_dict(),
            "cost_estimate": cost_estimate.to_dict(),
            "response_time": round(response_time, 3)
        }
        
        # Add to history
        self.request_history.append(log_entry)
        
        # Keep only last 100 requests
        if len(self.request_history) > 100:
            self.request_history = self.request_history[-100:]
        
        # Log to file/console
        logger.info(f"💰 LLM Request: {token_usage.total_tokens} tokens, ${cost_estimate.total_cost:.4f}, {response_time:.2f}s")
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get session statistics."""
        avg_cost_per_request = self.total_cost / max(self.total_requests, 1)
        avg_tokens_per_request = self.total_tokens / max(self.total_requests, 1)
        
        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "total_cost": round(self.total_cost, 4),
            "average_cost_per_request": round(avg_cost_per_request, 4),
            "average_tokens_per_request": round(avg_tokens_per_request, 1),
            "model": self.model,
            "currency": "USD"
        }
    
    def export_request_log(self, filename: str = "llm_request_log.json"):
        """Export request history to JSON file."""
        try:
            with open(filename, 'w') as f:
                json.dump({
                    "session_stats": self.get_session_stats(),
                    "request_history": self.request_history
                }, f, indent=2)
            logger.info(f"📊 Request log exported to {filename}")
        except Exception as e:
            logger.error(f"❌ Failed to export log: {e}")

# Global instance for easy access
_cost_aware_llm = None

def get_cost_aware_llm(model: str = "gpt-4o", api_key: str = None, **kwargs) -> CostAwareLLM:
    """Get singleton cost-aware LLM instance."""
    global _cost_aware_llm
    if _cost_aware_llm is None or _cost_aware_llm.model != model:
        _cost_aware_llm = CostAwareLLM(model=model, api_key=api_key, **kwargs)
    return _cost_aware_llm

def get_llm_response(prompt: str, context: str = "", model: str = "gpt-4o", 
                    api_key: str = None) -> Tuple[str, TokenUsage, CostEstimate]:
    """
    Convenience function for getting LLM response with cost tracking.
    
    Args:
        prompt: User prompt/question
        context: Additional context
        model: OpenAI model name
        api_key: OpenAI API key
        
    Returns:
        Tuple of (response_content, token_usage, cost_estimate)
    """
    llm = get_cost_aware_llm(model=model, api_key=api_key)
    return llm.get_llm_response(prompt, context)

# Quick testing function
def test_cost_tracking():
    """Test cost tracking functionality."""
    print("🧪 Testing Cost-Aware LLM...")
    
    # This would require an actual API key
    sample_prompt = "What is artificial intelligence?"
    sample_context = "AI is a field of computer science focused on creating intelligent machines."
    
    # Mock response for testing
    mock_usage = TokenUsage(prompt_tokens=50, completion_tokens=30, total_tokens=80)
    mock_cost = ModelPricing.calculate_cost("gpt-4o", mock_usage)
    
    print(f"📊 Mock Usage: {mock_usage.to_dict()}")
    print(f"💰 Mock Cost: {mock_cost.to_dict()}")
    print("✅ Cost tracking test completed!")

if __name__ == "__main__":
    test_cost_tracking()