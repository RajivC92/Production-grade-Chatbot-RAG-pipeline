"""
Embedding Cache Demo
Demonstrates the cost-saving benefits of embedding caching
"""

import os
from dotenv import load_dotenv
from cached_embeddings import create_cached_embeddings
import time

# Load environment variables
load_dotenv()

def demo_embedding_cache():
    """Demonstrate embedding cache functionality"""
    print("🚀 Embedding Cache Demo")
    print("=" * 50)
    
    # Create cached embeddings (using memory cache for demo)
    cached_embeddings = create_cached_embeddings(
        model="text-embedding-ada-002",
        cache_type="memory",
        max_cache_size=100
    )
    
    # Test documents (simulate repeated processing)
    test_documents = [
        "Artificial intelligence is transforming the way we work and live.",
        "Machine learning algorithms can identify patterns in large datasets.",
        "Natural language processing enables computers to understand human language.",
        "Deep learning models are inspired by the structure of the human brain.",
        "Artificial intelligence is transforming the way we work and live.",  # Duplicate
        "Computer vision allows machines to interpret and analyze visual information.",
        "Machine learning algorithms can identify patterns in large datasets.",  # Duplicate
        "Robotics combines AI with mechanical engineering to create autonomous systems.",
        "Neural networks consist of interconnected nodes that process information.",
        "Artificial intelligence is transforming the way we work and live.",  # Duplicate again
    ]
    
    print(f"📄 Processing {len(test_documents)} documents...")
    print("💡 Notice the cache hits for duplicate content!\n")
    
    # Process documents and measure time
    start_time = time.time()
    
    # Simulate document processing (this would normally generate embeddings)
    for i, doc in enumerate(test_documents, 1):
        print(f"Document {i}: {doc[:50]}{'...' if len(doc) > 50 else ''}")
        
        # This will either hit cache or generate new embedding
        embedding = cached_embeddings.embed_query(doc)
        
        print(f"  ✅ Embedding generated: {len(embedding)} dimensions")
        print()
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Get final statistics
    stats = cached_embeddings.get_cache_stats()
    print("\n" + "=" * 50)
    print("📊 FINAL CACHE STATISTICS")
    print("=" * 50)
    
    cache_stats = stats['cache_stats']
    print(f"Total Requests: {cache_stats['total_requests']}")
    print(f"Cache Hits: {cache_stats['hits']}")
    print(f"Cache Misses: {cache_stats['misses']}")
    print(f"Hit Rate: {cache_stats['hit_rate']:.1f}%")
    print(f"Cache Size: {cache_stats['cache_size']} entries")
    print(f"Cost Saved: ${cache_stats['total_cost_saved']:.4f}")
    print(f"Processing Time: {processing_time:.2f} seconds")
    
    # Calculate efficiency
    if cache_stats['misses'] > 0:
        efficiency = cache_stats['hits'] / cache_stats['misses']
        print(f"Cache Efficiency: {efficiency:.1f}x (hits per miss)")
    
    print("\n💰 Cost Benefits:")
    if cache_stats['total_cost_saved'] > 0:
        print(f"  - Saved ${cache_stats['total_cost_saved']:.4f} in embedding costs")
        print(f"  - That's {cache_stats['hits']} API calls avoided!")
    else:
        print("  - No cost savings yet (all new embeddings)")
    
    print("\n🎯 Cache Performance:")
    if cache_stats['hit_rate'] >= 70:
        print("  - EXCELLENT: High cache efficiency!")
    elif cache_stats['hit_rate'] >= 50:
        print("  - GOOD: Decent cache efficiency")
    elif cache_stats['hit_rate'] >= 30:
        print("  - FAIR: Some cache benefits")
    else:
        print("  - WARMING UP: Cache will improve with more data")
    
    return stats


def demo_text_variations():
    """Demonstrate cache behavior with text variations"""
    print("\n🔬 Text Variation Analysis")
    print("=" * 50)
    
    cached_embeddings = create_cached_embeddings(
        cache_type="memory",
        max_cache_size=50
    )
    
    base_text = "The quick brown fox jumps over the lazy dog"
    variations = [
        base_text,  # Original
        base_text,  # Exact duplicate - should hit cache
        base_text.upper(),  # Different case - will be normalized and hit cache
        "  " + base_text + "  ",  # Extra whitespace - will be normalized and hit cache  
        base_text + ".",  # Different punctuation - new embedding
        "The quick brown fox jumped over the lazy dog",  # Different tense - new embedding
    ]
    
    print("Testing text normalization and cache behavior:\n")
    
    for i, text in enumerate(variations, 1):
        print(f"Text {i}: '{text}'")
        embedding = cached_embeddings.embed_query(text)
        print(f"  Result: {len(embedding)} dimensions")
        
        # Show current hit rate
        stats = cached_embeddings.get_cache_stats()['cache_stats']
        print(f"  Current hit rate: {stats['hit_rate']:.1f}%\n")
    
    print("📝 Key Insights:")
    print("  - Exact duplicates hit cache immediately")
    print("  - Case differences are normalized (cache hit)")
    print("  - Whitespace differences are normalized (cache hit)")
    print("  - Content differences create new embeddings")


if __name__ == "__main__":
    try:
        # Run the main demo
        demo_stats = demo_embedding_cache()
        
        # Run text variation demo
        demo_text_variations()
        
        print("\n" + "=" * 50)
        print("🎉 Demo completed successfully!")
        print("💡 In production, you would see significant cost savings")
        print("   when processing documents with repeated content.")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("💡 Make sure your OpenAI API key is set in the .env file")
        print("   or as an environment variable (OPENAI_API_KEY)")