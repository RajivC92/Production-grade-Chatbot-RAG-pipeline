"""
Production RAG Configuration
Centralized configuration for production-grade RAG deployment
"""

import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional


@dataclass
class ProductionRAGConfig:
    """Production configuration for RAG system"""
    
    # Retrieval Configuration
    default_k: int = 5
    max_k: int = 20
    min_k: int = 1
    initial_retrieval_multiplier: float = 2.0  # initial_k = final_k * multiplier
    
    # Re-ranking Configuration
    rerank_enabled: bool = True
    similarity_threshold: float = 0.0
    score_combination_weights: Dict[str, float] = None
    
    # Text Processing
    chunk_size: int = 1000
    chunk_overlap: int = 200
    chunk_separators: list = None
    
    # LLM Configuration
    model_name: str = "gpt-4o"
    temperature: float = 0.3
    max_tokens: int = 500
    
    # SSL and Connection
    ssl_bypass_enabled: bool = True
    request_timeout: int = 60
    max_retries: int = 3
    
    # UI Configuration
    show_advanced_settings: bool = True
    show_retrieval_scores: bool = True
    show_source_metadata: bool = True
    
    def __post_init__(self):
        """Initialize default values"""
        if self.score_combination_weights is None:
            self.score_combination_weights = {
                "initial_score_weight": 0.4,
                "similarity_score_weight": 0.6
            }
        
        if self.chunk_separators is None:
            self.chunk_separators = ["\n\n", "\n", " ", ""]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ProductionRAGConfig':
        """Create from dictionary"""
        return cls(**config_dict)
    
    def save_to_file(self, filepath: str):
        """Save configuration to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load_from_file(cls, filepath: str) -> 'ProductionRAGConfig':
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def get_retrieval_config(self):
        """Get retrieval-specific configuration"""
        from enhanced_retrieval import RetrievalConfig
        
        initial_k = min(
            int(self.default_k * self.initial_retrieval_multiplier),
            self.max_k
        )
        
        return RetrievalConfig(
            initial_k=initial_k,
            final_k=self.default_k,
            max_k=self.max_k,
            min_k=self.min_k,
            similarity_threshold=self.similarity_threshold,
            rerank_enabled=self.rerank_enabled
        )


# Default production configurations
PRODUCTION_CONFIGS = {
    "high_quality": ProductionRAGConfig(
        default_k=7,
        max_k=20,
        initial_retrieval_multiplier=2.5,
        rerank_enabled=True,
        similarity_threshold=0.1,
        temperature=0.2,
        max_tokens=600
    ),
    
    "balanced": ProductionRAGConfig(
        default_k=5,
        max_k=15,
        initial_retrieval_multiplier=2.0,
        rerank_enabled=True,
        similarity_threshold=0.0,
        temperature=0.3,
        max_tokens=500
    ),
    
    "fast": ProductionRAGConfig(
        default_k=3,
        max_k=10,
        initial_retrieval_multiplier=1.5,
        rerank_enabled=False,
        similarity_threshold=0.0,
        temperature=0.4,
        max_tokens=400
    )
}


def get_production_config(config_name: str = "balanced") -> ProductionRAGConfig:
    """Get a predefined production configuration"""
    return PRODUCTION_CONFIGS.get(config_name, PRODUCTION_CONFIGS["balanced"])


def create_custom_config(**kwargs) -> ProductionRAGConfig:
    """Create a custom configuration with overrides"""
    base_config = get_production_config("balanced")
    
    # Update with custom values
    config_dict = base_config.to_dict()
    config_dict.update(kwargs)
    
    return ProductionRAGConfig.from_dict(config_dict)


if __name__ == "__main__":
    # Example usage
    print("Production RAG Configurations:")
    print("=" * 50)
    
    for name, config in PRODUCTION_CONFIGS.items():
        print(f"\n{name.upper()} Configuration:")
        print(f"  Default k: {config.default_k}")
        print(f"  Max k: {config.max_k}")
        print(f"  Re-ranking: {config.rerank_enabled}")
        print(f"  Temperature: {config.temperature}")
        
    # Save example configurations
    for name, config in PRODUCTION_CONFIGS.items():
        config.save_to_file(f"config_{name}.json")
        print(f"\nSaved {name} configuration to config_{name}.json")