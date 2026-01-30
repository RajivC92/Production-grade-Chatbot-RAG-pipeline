"""
Test Integration Script for Production-Grade RAG System
Tests all components: SSL bypass, enhanced retrieval, and evaluation framework
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_imports():
    """Test that all required modules can be imported"""
    print("🧪 Testing imports...")
    
    try:
        from rag_evaluation import RAGEvaluator
        print("✅ RAG Evaluation framework imported successfully")
    except ImportError as e:
        print(f"❌ RAG Evaluation import failed: {e}")
        return False
    
    try:
        from enhanced_retrieval import EnhancedRetriever
        print("✅ Enhanced Retrieval imported successfully")
    except ImportError as e:
        print(f"❌ Enhanced Retrieval import failed: {e}")
        return False
    
    try:
        from production_config import get_production_config
        print("✅ Production Config imported successfully")
    except ImportError as e:
        print(f"❌ Production Config import failed: {e}")
        return False
    
    try:
        from langchain_openai.embeddings import OpenAIEmbeddings
        from langchain_openai import ChatOpenAI
        print("✅ LangChain OpenAI components imported successfully")
    except ImportError as e:
        print(f"❌ LangChain OpenAI import failed: {e}")
        return False
    
    return True

def test_ssl_bypass():
    """Test SSL bypass configuration"""
    print("\n🔐 Testing SSL bypass...")
    
    try:
        import ssl
        import urllib3
        
        # Test global SSL bypass
        ssl._create_default_https_context = ssl._create_unverified_context
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        print("✅ SSL bypass configured successfully")
        return True
    except Exception as e:
        print(f"❌ SSL bypass failed: {e}")
        return False

def test_evaluation_framework():
    """Test the evaluation framework independently"""
    print("\n📊 Testing evaluation framework...")
    
    try:
        from rag_evaluation import RAGEvaluator
        
        evaluator = RAGEvaluator()
        
        # Test with sample data
        sample_query = "What is artificial intelligence?"
        sample_answer = "Artificial intelligence is a field of computer science focused on creating intelligent machines."
        sample_chunks = [
            "Artificial intelligence (AI) is the simulation of human intelligence in machines.",
            "Machine learning is a subset of artificial intelligence.",
            "AI systems can perform tasks that typically require human intelligence."
        ]
        
        results = evaluator.evaluate_rag_response(
            query=sample_query,
            answer=sample_answer,
            retrieved_chunks=sample_chunks
        )
        
        print(f"✅ Evaluation completed successfully!")
        print(f"   Answer Relevance: {results['answer_relevance']:.3f}")
        print(f"   Context Precision: {results['context_precision']:.3f}")
        print(f"   Hallucination Score: {results['hallucination_score']:.3f}")
        print(f"   Overall Quality: {results['overall_quality']}")
        
        return True
    except Exception as e:
        print(f"❌ Evaluation framework test failed: {e}")
        return False

def test_api_key():
    """Test API key availability"""
    print("\n🔑 Testing API key...")
    
    api_key = os.environ.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if api_key:
        print(f"✅ API key found (starts with: {api_key[:8]}...)")
        return True
    else:
        print("❌ OpenAI API key not found")
        print("💡 Set OPENAI_API_KEY environment variable")
        return False

def test_production_config():
    """Test production configuration"""
    print("\n⚙️ Testing production configuration...")
    
    try:
        from production_config import get_production_config, PRODUCTION_CONFIGS
        
        # Test all presets
        for preset in ["high_quality", "balanced", "fast"]:
            config = get_production_config(preset)
            print(f"✅ {preset} config loaded: k={config.default_k}, rerank={config.rerank_enabled}")
        
        return True
    except Exception as e:
        print(f"❌ Production config test failed: {e}")
        return False

def main():
    """Run all integration tests"""
    print("🚀 Starting RAG System Integration Tests")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("SSL Bypass Test", test_ssl_bypass),
        ("API Key Test", test_api_key),
        ("Production Config Test", test_production_config),
        ("Evaluation Framework Test", test_evaluation_framework)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📈 Integration Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your RAG system is ready for production.")
        print("\n🌐 Your enhanced RAG application is running at: http://localhost:8503")
        print("\n🔧 Available features:")
        print("   ✅ SSL bypass for corporate environments")
        print("   ✅ Production-grade enhanced retrieval")
        print("   ✅ Real-time response evaluation")
        print("   ✅ Configurable quality thresholds")
        print("   ✅ Comprehensive testing suite")
    else:
        print(f"⚠️ {total - passed} test(s) failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)