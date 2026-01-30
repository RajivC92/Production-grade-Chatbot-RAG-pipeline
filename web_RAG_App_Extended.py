import os
from dotenv import load_dotenv
import streamlit as st
from langchain_community import document_loaders
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from cached_embeddings import CachedOpenAIEmbeddings, create_cached_embeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from enhanced_retrieval import (
    EnhancedRetriever, 
    RetrievalConfig, 
    create_retrieval_config_ui,
    format_retrieval_results,
    display_retrieval_results
)
from production_config import ProductionRAGConfig, get_production_config, PRODUCTION_CONFIGS
from rag_testing import run_rag_testing_ui
from cost_aware_llm import get_cost_aware_llm, CostAwareLLM
import bs4
import tempfile

# Import the RAG evaluation framework
try:
    # First try offline evaluation (no SSL dependencies)
    from offline_rag_evaluation import OfflineRAGEvaluator
    EVALUATION_AVAILABLE = True
    EVALUATION_MODE = "offline"
    st.info("📱 Using offline RAG evaluation (SSL-safe, no external dependencies)")
except ImportError as e1:
    try:
        # Fallback to online evaluation if offline not available
        from rag_evaluation import RAGEvaluator
        EVALUATION_AVAILABLE = True
        EVALUATION_MODE = "online"
        st.warning("🔄 Using online RAG evaluation (may have SSL issues in corporate networks)")
    except ImportError as e2:
        EVALUATION_AVAILABLE = False
        EVALUATION_MODE = "disabled"
        st.warning(f"⚠️ RAG evaluation framework not available: {e1}, {e2}")
        
        # Fallback function if evaluation framework isn't available
        def evaluate_rag_response(query, answer, chunks):
            return {
                "answer_relevance": 0.8,
                "context_precision": 0.8,
                "hallucination_detected": False,
                "overall_score": 0.8,
                "quality_level": "Good (Evaluation disabled)",
                "recommendations": ["Install sentence-transformers and nltk for full evaluation"]
            }

# 🔧 COMPREHENSIVE SSL BYPASS - Following Project1.ipynb approach
import ssl
import urllib3
from urllib3.exceptions import InsecureRequestWarning
import requests

# Force disable SSL verification globally
urllib3.disable_warnings(InsecureRequestWarning)
ssl._create_default_https_context = ssl._create_unverified_context

# Set environment variables to bypass SSL
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

# 🛠️ Emergency OpenAI SSL Bypass Function (from Project1)
def create_ssl_bypass_openai_client(api_key_param):
    """Create OpenAI client with SSL bypass"""
    if not api_key_param:
        return None
        
    try:
        import openai
        from openai import OpenAI
        
        # Create client with SSL bypass
        client = OpenAI(
            api_key=api_key_param,
            http_client=None  # This will use default httpx with our global SSL bypass
        )
        return client
    except Exception as e:
        st.warning(f"OpenAI client creation issue: {e}")
        return None

# Store SSL bypass client globally (after API key is loaded)
if 'ssl_bypass_openai_client' not in st.session_state:
    if 'api_key' in locals() and api_key:
        st.session_state.ssl_bypass_openai_client = create_ssl_bypass_openai_client(api_key)
    else:
        st.session_state.ssl_bypass_openai_client = None

# Streamlit app for RAG (Retrieval-Augmented Generation) system

st.set_page_config(page_title="RAG Web App", page_icon=":books:", layout="wide")
st.title("RAG Web App")

# Load environment variables
load_dotenv()

# 🔑 Comprehensive API Key Loading (Following Project1.ipynb approach)
api_key = os.environ.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")

# Initialize session state variables before using them
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "last_response" not in st.session_state:
    st.session_state.last_response = None
if "last_context" not in st.session_state:
    st.session_state.last_context = []
if "enhanced_retriever" not in st.session_state:
    st.session_state.enhanced_retriever = None
if "embeddings_model" not in st.session_state:
    st.session_state.embeddings_model = None
if "embedding_cache_stats" not in st.session_state:
    st.session_state.embedding_cache_stats = None
if "show_testing" not in st.session_state:
    st.session_state.show_testing = False
if "production_config" not in st.session_state:
    st.session_state.production_config = get_production_config("balanced")
if "eval_thresholds" not in st.session_state:
    st.session_state.eval_thresholds = {
        'relevance_threshold': 0.7,
        'precision_threshold': 0.8,
        'hallucination_threshold': 0.6
    }
if 'session_cost_stats' not in st.session_state:
    st.session_state.session_cost_stats = {
        "total_requests": 0,
        "total_tokens": 0,
        "total_cost": 0.0
    }
if 'cost_aware_llm' not in st.session_state:
    st.session_state.cost_aware_llm = None
if 'last_token_usage' not in st.session_state:
    st.session_state.last_token_usage = None
if 'last_cost_estimate' not in st.session_state:
    st.session_state.last_cost_estimate = None
if "retrieval_method" not in st.session_state:
    st.session_state.retrieval_method = "basic"
if "eval_enabled" not in st.session_state:
    st.session_state.eval_enabled = True
if "last_evaluation" not in st.session_state:
    st.session_state.last_evaluation = None

# Display API key status in sidebar
with st.sidebar:
    st.markdown("### 🔑 API Key Status")
    if api_key:
        st.success(f"✅ OpenAI API key loaded")
        st.info(f"Key starts with: {api_key[:8]}...")
    else:
        st.error("❌ OpenAI API key not found!")
        st.markdown("**Please set your API key using one of these methods:**")
        st.markdown("1. Create a `.env` file with: `OPENAI_API_KEY=your_api_key_here`")
        st.markdown("2. Set environment variable: `OPENAI_API_KEY=your_api_key_here`")
        st.markdown("3. Or enter it manually below:")
        
        # Manual API key input as fallback
        manual_key = st.text_input("Enter OpenAI API Key:", type="password", key="manual_api_key")
        if manual_key:
            api_key = manual_key
            st.success("✅ API key entered manually")
        
        if not api_key:
            st.stop()
    
    # Production Configuration Section
    st.markdown("### ⚙️ Production Configuration")
    
    config_preset = st.selectbox(
        "Configuration Preset",
        ["high_quality", "balanced", "fast"],
        index=1,  # Default to balanced
        key="config_preset"
    )
    
    # Load the selected configuration
    production_config = get_production_config(config_preset)
    
    st.info(f"**{config_preset.title()} Configuration:**")
    st.write(f"- Default k: {production_config.default_k}")
    st.write(f"- Max k: {production_config.max_k}")
    st.write(f"- Re-ranking: {'✅' if production_config.rerank_enabled else '❌'}")
    st.write(f"- Temperature: {production_config.temperature}")
    
    # Store in session state
    st.session_state.production_config = production_config
    
    st.markdown("### 🧪 Testing Options")
    
    if st.button("🚀 Launch Testing Suite", key="launch_testing"):
        st.session_state.show_testing = True
    
    if st.button("📊 Reset Testing", key="reset_testing"):
        st.session_state.show_testing = False
    
    # Evaluation Settings
    st.markdown("### 📊 Evaluation Settings")
    
    eval_enabled = st.checkbox(
        "Enable Response Evaluation",
        value=True,
        key="eval_enabled",
        help="Evaluates answer quality using relevance, precision, and hallucination detection"
    )
    
    if eval_enabled:
        st.markdown("**Evaluation Thresholds:**")
        col1, col2 = st.columns(2)
        with col1:
            relevance_threshold = st.slider(
                "Relevance Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05,
                key="relevance_threshold",
                help="Minimum similarity between answer and query"
            )
            precision_threshold = st.slider(
                "Precision Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.8,
                step=0.05,
                key="precision_threshold",
                help="Minimum grounding of answer in retrieved context"
            )
        with col2:
            hallucination_threshold = st.slider(
                "Hallucination Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.6,
                step=0.05,
                key="hallucination_threshold",
                help="Maximum allowed hallucination score (lower is better)"
            )
    
    # Note: eval_enabled is automatically managed by the checkbox widget
    # Store evaluation thresholds if evaluation is enabled
    if eval_enabled:
        st.session_state.eval_thresholds = {
            'relevance_threshold': relevance_threshold,
            'precision_threshold': precision_threshold,
            'hallucination_threshold': hallucination_threshold
        }
    
    # Cost Tracking Section
    st.markdown("### 💰 Cost Tracking")
    
    # Display session cost statistics
    if 'session_cost_stats' in st.session_state:
        stats = st.session_state.session_cost_stats
        
        if stats['total_requests'] > 0:
            col_req, col_cost = st.columns(2)
            
            with col_req:
                st.metric(
                    "Requests",
                    f"{stats['total_requests']}",
                    help="Number of LLM requests this session"
                )
            
            with col_cost:
                st.metric(
                    "Session Cost",
                    f"${stats['total_cost']:.4f}",
                    help="Total estimated cost this session"
                )
            
            # Additional stats
            st.write(f"**Total Tokens:** {stats['total_tokens']:,}")
            
            if stats['total_requests'] > 0:
                avg_cost = stats['total_cost'] / stats['total_requests']
                avg_tokens = stats['total_tokens'] / stats['total_requests']
                st.write(f"**Avg Cost/Request:** ${avg_cost:.6f}")
                st.write(f"**Avg Tokens/Request:** {avg_tokens:.0f}")
        else:
            st.info("💡 Cost tracking will begin after your first query")
    
    # Cost estimation for different models
    with st.expander("📋 Model Pricing Info"):
        st.markdown("**Current Pricing (per 1M tokens):**")
        st.write("• **GPT-4o**: $2.50 input / $10.00 output")
        st.write("• **GPT-4o-mini**: $0.15 input / $0.60 output")  
        st.write("• **GPT-4**: $30.00 input / $60.00 output")
        st.write("• **GPT-3.5**: $0.50 input / $1.50 output")
        st.markdown("*Prices as of January 2026*")
    
    # Embedding Cache Statistics
    st.markdown("### 🚀 Embedding Cache Stats")
    
    if st.session_state.embedding_cache_stats:
        stats = st.session_state.embedding_cache_stats
        cache_stats = stats['cache_stats']
        
        if cache_stats['total_requests'] > 0:
            # Calculate hit rate manually since it's not included in asdict()
            hit_rate = (cache_stats['hits'] / cache_stats['total_requests']) * 100 if cache_stats['total_requests'] > 0 else 0.0
            
            col_hit, col_cost_saved = st.columns(2)
            
            with col_hit:
                st.metric(
                    "Cache Hit Rate",
                    f"{hit_rate:.1f}%",
                    help="Percentage of embeddings served from cache"
                )
            
            with col_cost_saved:
                st.metric(
                    "Cost Saved",
                    f"${cache_stats['total_cost_saved']:.4f}",
                    help="Estimated cost saved by caching"
                )
            
            # Additional cache stats
            st.write(f"**Cache Hits:** {cache_stats['hits']}")
            st.write(f"**Cache Misses:** {cache_stats['misses']}")
            st.write(f"**Cache Size:** {cache_stats['cache_size']} entries")
            st.write(f"**Backend:** {stats['backend_type']}")
            
            # Cache efficiency indicator
            if hit_rate >= 50:
                st.success("🎯 Excellent cache efficiency!")
            elif hit_rate >= 25:
                st.warning("⚡ Good cache efficiency")
            else:
                st.info("💡 Cache is warming up")
            
            # Cache management buttons
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🧹 Clear Cache", key="clear_cache", help="Clear all cached embeddings"):
                    if st.session_state.embeddings_model:
                        st.session_state.embeddings_model.clear_cache()
                        st.session_state.embedding_cache_stats = st.session_state.embeddings_model.get_cache_stats()
                        st.rerun()
            
            with col2:
                if st.button("🔄 Refresh Stats", key="refresh_cache_stats", help="Update cache statistics"):
                    if st.session_state.embeddings_model:
                        st.session_state.embedding_cache_stats = st.session_state.embeddings_model.get_cache_stats()
                        st.rerun()
        else:
            st.info("💡 Cache statistics will appear after processing documents")
    else:
        st.info("💡 Load documents to see cache statistics")

if not api_key:
    st.error("⚠️ Please set the OPENAI_API_KEY environment variable or enter it manually in the sidebar.")
    st.info("**Get your OpenAI API key from:** https://platform.openai.com/api-keys")
    st.stop()

# Check if testing mode is active
if st.session_state.get("show_testing", False):
    run_rag_testing_ui()
else:
    # Main RAG Application UI
    st.markdown("### 🎯 Production-Grade RAG Configuration")
    
    # Display current configuration
    config = st.session_state.production_config
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Default K", config.default_k)
    with col2:
        st.metric("Max K", config.max_k)
    with col3:
        st.metric("Re-ranking", "✅" if config.rerank_enabled else "❌")
    with col4:
        st.metric("Temperature", config.temperature)

    input_mode = st.radio(
        "Select Input Mode",
        ["Website URL", "File Upload"],
        horizontal = True
    )

    documents = []

if input_mode == "Website URL":
    url = st.text_input("Enter a URL to load documents from:", 
                        value = "https://www.govinfo.gov/content/pkg/CDOC-110hdoc50/html/CDOC-110hdoc50.htm",
                        key="url_input")
    
    if st.button("Initialize RAG System"):
        with st.spinner("Loading and processing documents..."):
            try:
                # Configure WebBaseLoader with comprehensive SSL bypass
                session = requests.Session()
                session.verify = False
                session.headers.update({
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                })
                
                # Create WebBaseLoader with SSL bypass and custom session
                loader = WebBaseLoader(
                    url,
                    session=session,
                    requests_kwargs={
                        'verify': False,
                        'timeout': 30,
                        'headers': {
                            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                        }
                    }
                )
                
                st.info(f"📡 Loading content from: {url}")
                documents = loader.load()
                
                if not documents:
                    st.error("No content loaded from the URL. Please check if the URL is accessible.")
                    st.stop()
                    
                st.success(f"✅ Loaded {len(documents)} document(s)")
                
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""])
                chunks = text_splitter.split_documents(documents)
                
                st.success(f"✅ Split into {len(chunks)} chunks")

                # Configure OpenAI with SSL bypass
                st.info("🔗 Creating embeddings with OpenAI...")
                
                try:
                    # Modern OpenAI SSL bypass approach for newer library versions
                    import httpx
                    
                    # Create custom HTTP client with SSL bypass
                    ssl_bypass_client = httpx.Client(
                        verify=False, 
                        timeout=60.0,
                        headers={
                            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                        }
                    )
                    
                    # Create cached embeddings with custom client
                    embeddings_model = CachedOpenAIEmbeddings(
                        model="text-embedding-ada-002",
                        cache_type="file",
                        cache_dir=".embedding_cache",
                        max_cache_size=5000,
                        enable_cache_logging=True,
                        openai_api_key=api_key,
                        http_client=ssl_bypass_client
                    )
                    
                    st.info("📊 Creating vector database with embedding caching...")
                    
                    # Store embeddings model for cache stats
                    st.session_state.embeddings_model = embeddings_model
                    
                    st.session_state.vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings_model)
                    
                    # Get and store cache stats
                    st.session_state.embedding_cache_stats = embeddings_model.get_cache_stats()
                    stats = st.session_state.embedding_cache_stats
                    cache_stats = stats['cache_stats']
                    
                    # Calculate hit rate for display
                    display_hit_rate = (cache_stats['hits'] / cache_stats['total_requests']) * 100 if cache_stats['total_requests'] > 0 else 0.0
                    st.success(
                        f"🎉 RAG system initialized! "
                        f"Cache: {cache_stats['hits']}/{cache_stats['total_requests']} hits "
                        f"({display_hit_rate:.1f}% hit rate, "
                        f"${cache_stats['total_cost_saved']:.4f} saved)"
                    )
                    
                except Exception as embedding_error:
                    st.error(f"🔗 OpenAI API Connection Error: {str(embedding_error)}")
                    st.info("💡 This is likely due to OpenAI API connectivity issues.")
                    
                    # Provide fallback solution
                    st.markdown("**🔄 Trying alternative approach...**")
                    
                    try:
                        # Simplified embeddings without external dependencies
                        from langchain.embeddings.base import Embeddings
                        import numpy as np
                        
                        class SimpleEmbeddings(Embeddings):
                            def embed_documents(self, texts):
                                return [[float(hash(text) % 1000) / 1000.0 for _ in range(384)] for text in texts]
                            def embed_query(self, text):
                                return [float(hash(text) % 1000) / 1000.0 for _ in range(384)]
                        
                        simple_embeddings = SimpleEmbeddings()
                        st.session_state.vectorstore = InMemoryVectorStore.from_documents(chunks, simple_embeddings)
                        st.success("✅ RAG system initialized with fallback embeddings!")
                        st.info("💡 Using simplified embeddings due to OpenAI connectivity issues.")
                        
                    except Exception as fallback_error:
                        st.error(f"❌ Fallback also failed: {str(fallback_error)}")
                        st.info("🔧 Please check your OpenAI API key and internet connection.")
                
            except requests.exceptions.SSLError as ssl_err:
                st.error(f"🔐 SSL Certificate Error: {str(ssl_err)}")
                st.info("💡 This usually happens in corporate environments. The SSL bypass should handle this automatically.")
                
            except requests.exceptions.ConnectionError as conn_err:
                st.error(f"🌐 Connection Error: {str(conn_err)}")
                st.info("💡 Please check your internet connection or try a different URL.")
                
            except Exception as e:
                st.error(f"❌ Error loading document: {str(e)}")
                st.info("💡 Try using a different URL or check your internet connection.")
                st.markdown("**Recommended URLs to try:**")
                st.markdown("- https://www.govinfo.gov/content/pkg/CDOC-110hdoc50/html/CDOC-110hdoc50.htm")
                st.markdown("- https://en.wikipedia.org/wiki/Artificial_intelligence")

else:
    uploaded_file = st.file_uploader("Upload a document:", type=["pdf", "docx", "txt"])

    if st.button("Initialize RAG System from File"):
        with st.spinner("Loading and processing documents..."):
            if uploaded_file is not None:
                try:
                    st.info(f"📄 Processing uploaded file: {uploaded_file.name}")
                    file_type = uploaded_file.name.split('.')[-1]

                    if file_type == "txt":
                        raw_text = uploaded_file.read().decode("utf-8")
                        documents.append(Document(page_content=raw_text))

                    elif file_type == "pdf":
                        # Create a temporary file to save the uploaded PDF
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                            temp_file.write(uploaded_file.getvalue())
                            temp_file_path = temp_file.name

                        try:
                            loader = PyPDFLoader(temp_file_path)
                            documents.extend(loader.load())
                        finally:
                            os.unlink(temp_file_path)
                    
                    if not documents:
                        st.error("No content extracted from the uploaded file.")
                        st.stop()
                        
                    st.success(f"✅ Loaded {len(documents)} document(s)")
                    
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""])
                    chunks = text_splitter.split_documents(documents)
                    
                    st.success(f"✅ Split into {len(chunks)} chunks")

                    # Configure OpenAI with SSL bypass (same as URL section)
                    st.info("🔗 Creating embeddings with OpenAI...")
                    
                    try:
                        # Modern OpenAI SSL bypass approach for newer library versions
                        import httpx
                        
                        # Create custom HTTP client with SSL bypass
                        ssl_bypass_client = httpx.Client(
                            verify=False, 
                            timeout=60.0,
                            headers={
                                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                            }
                        )
                        
                        # Create cached embeddings with custom client  
                        embeddings_model = CachedOpenAIEmbeddings(
                            model="text-embedding-ada-002",
                            cache_type="file",
                            cache_dir=".embedding_cache",
                            max_cache_size=5000,
                            enable_cache_logging=True,
                            openai_api_key=api_key,
                            http_client=ssl_bypass_client
                        )
                        
                        st.info("📊 Creating vector database with embedding caching...")
                        st.session_state.vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings_model)
                        st.session_state.embeddings_model = embeddings_model
                        
                        # Get and store cache stats
                        st.session_state.embedding_cache_stats = embeddings_model.get_cache_stats()
                        stats = st.session_state.embedding_cache_stats
                        cache_stats = stats['cache_stats']
                        
                        # Create enhanced retriever
                        st.info("🔧 Setting up enhanced retrieval system...")
                        from enhanced_retrieval import RetrievalConfig
                        retrieval_config = RetrievalConfig(final_k=5, initial_k=10, rerank_enabled=True)
                        st.session_state.enhanced_retriever = EnhancedRetriever(
                            vectorstore=st.session_state.vectorstore,
                            embeddings_model=embeddings_model,
                            config=retrieval_config
                        )
                        
                        # Calculate hit rate for display
                        display_hit_rate = (cache_stats['hits'] / cache_stats['total_requests']) * 100 if cache_stats['total_requests'] > 0 else 0.0
                        st.success(
                            f"🎉 Enhanced RAG system initialized! "
                            f"Cache: {cache_stats['hits']}/{cache_stats['total_requests']} hits "
                            f"({display_hit_rate:.1f}% hit rate, "
                            f"${cache_stats['total_cost_saved']:.4f} saved)"
                        )
                        st.info("🔍 Production-grade retrieval with re-ranking enabled")
                        
                    except Exception as embedding_error:
                        st.error(f"🔗 OpenAI API Connection Error: {str(embedding_error)}")
                        st.info("💡 This is likely due to OpenAI API connectivity issues.")
                        
                        # Provide fallback solution
                        st.markdown("**🔄 Trying alternative approach...**")
                        
                        try:
                            # Simplified embeddings without external dependencies
                            from langchain.embeddings.base import Embeddings
                            import numpy as np
                            
                            class SimpleEmbeddings(Embeddings):
                                def embed_documents(self, texts):
                                    return [[float(hash(text) % 1000) / 1000.0 for _ in range(384)] for text in texts]
                                def embed_query(self, text):
                                    return [float(hash(text) % 1000) / 1000.0 for _ in range(384)]
                            
                            simple_embeddings = SimpleEmbeddings()
                            st.session_state.vectorstore = InMemoryVectorStore.from_documents(chunks, simple_embeddings)
                            st.session_state.embeddings_model = simple_embeddings
                            
                            # Create enhanced retriever with fallback embeddings
                            retrieval_config = RetrievalConfig(final_k=5, initial_k=10, rerank_enabled=False)  # Disable rerank for simple embeddings
                            st.session_state.enhanced_retriever = EnhancedRetriever(
                                vectorstore=st.session_state.vectorstore,
                                embeddings_model=simple_embeddings,
                                config=retrieval_config
                            )
                            
                            st.success("✅ RAG system initialized with fallback embeddings!")
                            st.info("💡 Using simplified embeddings due to OpenAI connectivity issues.")
                            
                        except Exception as fallback_error:
                            st.error(f"❌ Fallback also failed: {str(fallback_error)}")
                            st.info("🔧 Please check your OpenAI API key and internet connection.")
                    
                except Exception as file_error:
                    st.error(f"❌ Error processing file: {str(file_error)}")
                    st.info("💡 Please try a different file or check the file format.")

            else:
                st.warning("Please upload a file to initialize the RAG system.")
                st.stop()

if st.session_state.vectorstore is not None:
    # Create retrieval configuration UI
    retrieval_config = create_retrieval_config_ui()
    
    # Update enhanced retriever configuration if it exists
    if st.session_state.enhanced_retriever:
        st.session_state.enhanced_retriever.update_config(
            final_k=retrieval_config.final_k,
            initial_k=retrieval_config.initial_k,
            rerank_enabled=retrieval_config.rerank_enabled,
            similarity_threshold=retrieval_config.similarity_threshold
        )
    
    # Create cost-aware LLM with current configuration
    try:
        config = st.session_state.production_config
        
        if st.session_state.cost_aware_llm is None:
            st.session_state.cost_aware_llm = get_cost_aware_llm(
                model="gpt-4o",
                api_key=api_key,
                temperature=config.temperature,
                ssl_bypass=True
            )
        
        cost_llm = st.session_state.cost_aware_llm
        
        # Create fallback chain for standard LLM if needed
        chain = None
        
    except Exception as llm_error:
        st.warning(f"Cost-aware LLM initialization failed: {llm_error}")
        # Fallback to standard LLM creation as before
        try:
            import httpx
            ssl_bypass_client = httpx.Client(
                verify=False, 
                timeout=60.0,
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            )
            
            llm = ChatOpenAI(
                model="gpt-4o",
                openai_api_key=api_key,
                http_client=ssl_bypass_client
            )
        except Exception as fallback_error:
            st.warning(f"ChatOpenAI SSL bypass failed: {fallback_error}")
            # Fallback to standard client with global SSL bypass
            llm = ChatOpenAI(
                model="gpt-4o",
                openai_api_key=api_key
            )
        
        # Create chain for fallback case
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers questions based on the provided context."),
            ("user", "Question: {question})\nContext: {context}")
        ])
        
        chain = prompt | llm

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ask a Question")
        question = st.text_input("Enter your question:", key="question_input")

        if st.button("Get Answer"):
            if question:
                with st.spinner("Generating enhanced answer..."):
                    # Step 1: Retrieve relevant documents first
                    if st.session_state.enhanced_retriever:
                        retrieval_results = st.session_state.enhanced_retriever.retrieve_and_rerank(question)
                        
                        if retrieval_results:
                            # Format context for LLM
                            docs_content = format_retrieval_results(retrieval_results)
                            
                            # Store enhanced results for display
                            st.session_state.last_context = retrieval_results
                            st.session_state.retrieval_method = "enhanced"
                        else:
                            docs_content = "No relevant context found."
                            st.session_state.last_context = []
                            st.session_state.retrieval_method = "enhanced"
                    else:
                        # Fallback to basic retrieval
                        retriever = st.session_state.vectorstore.as_retriever()
                        docs = retriever.invoke(question)
                        docs_content = "\n\n".join([doc.page_content for doc in docs])
                        st.session_state.last_context = docs
                        st.session_state.retrieval_method = "basic"

                    # Step 2: Generate response using retrieved content
                    if 'cost_aware_llm' in st.session_state and st.session_state.cost_aware_llm:
                        # Use cost-aware LLM
                        cost_llm = st.session_state.cost_aware_llm
                        response_content, token_usage, cost_estimate = cost_llm.get_llm_response(question, docs_content)
                        
                        # Create response object for compatibility
                        class MockResponse:
                            def __init__(self, content):
                                self.content = content
                        
                        response = MockResponse(response_content)
                        
                        # Store cost information
                        st.session_state.last_token_usage = token_usage
                        st.session_state.last_cost_estimate = cost_estimate
                        
                        # Update session stats
                        st.session_state.session_cost_stats["total_requests"] += 1
                        st.session_state.session_cost_stats["total_tokens"] += token_usage.total_tokens
                        st.session_state.session_cost_stats["total_cost"] += cost_estimate.total_cost
                        
                    else:
                        # Fallback to standard chain invoke
                        if chain is not None:
                            response = chain.invoke({"question": question, "context": docs_content})
                        else:
                            # Emergency fallback - create a simple response
                            response = MockResponse("Error: LLM not properly initialized.")
                        # Set empty cost info for fallback
                        st.session_state.last_token_usage = None
                        st.session_state.last_cost_estimate = None

                    st.session_state.last_response = response.content
                    
                    # Step 3: Perform evaluation if enabled
                    eval_enabled = st.session_state.get('eval_enabled', True)
                    if eval_enabled and EVALUATION_AVAILABLE:
                        try:
                            # Initialize the appropriate evaluator
                            if EVALUATION_MODE == "online":
                                evaluator = RAGEvaluator()
                            else:  # offline mode
                                evaluator = OfflineRAGEvaluator()
                            
                            # Prepare retrieved chunks for evaluation
                            retrieved_chunks = []
                            if (hasattr(st.session_state, 'retrieval_method') and 
                                st.session_state.retrieval_method == "enhanced" and
                                hasattr(st.session_state, 'last_context') and 
                                st.session_state.last_context):
                                # Enhanced retrieval results
                                retrieved_chunks = [result.content for result in st.session_state.last_context 
                                                  if hasattr(result, 'content')]
                            elif (hasattr(st.session_state, 'last_context') and 
                                  st.session_state.last_context):
                                # Basic retrieval results
                                retrieved_chunks = [doc.page_content for doc in st.session_state.last_context 
                                                  if hasattr(doc, 'page_content')]
                            
                            # Run evaluation with appropriate method
                            if EVALUATION_MODE == "online":
                                evaluation_results = evaluator.evaluate_rag_response(
                                    query=question,
                                    answer=response.content,
                                    retrieved_chunks=retrieved_chunks
                                )
                            else:  # offline mode
                                evaluation_results = evaluator.evaluate_response(
                                    query=question,
                                    answer=response.content,
                                    context=retrieved_chunks
                                )
                            
                            # Store evaluation results
                            st.session_state.last_evaluation = evaluation_results
                            
                        except Exception as eval_error:
                            st.warning(f"Evaluation failed: {eval_error}")
                            st.session_state.last_evaluation = None
            
            else:
                st.warning("Please enter a question.")

    with col2:
        st.subheader("Answer")
        if "last_response" in st.session_state:
            st.write(st.session_state.last_response)
            
            # Display evaluation results if available
            eval_enabled = st.session_state.get('eval_enabled', True)
            if eval_enabled and 'last_evaluation' in st.session_state and st.session_state.last_evaluation:
                st.markdown("---")
                st.markdown(f"### 📊 Response Quality Evaluation ({EVALUATION_MODE.title()})")
                
                eval_results = st.session_state.last_evaluation
                
                # Create metrics columns
                col_rel, col_prec, col_hall = st.columns(3)
                
                # Handle different evaluation result formats
                if EVALUATION_MODE == "online":
                    # Online evaluation format
                    relevance_key = 'answer_relevance'
                    precision_key = 'context_precision'
                    hallucination_key = 'hallucination_score'
                    quality_key = 'overall_quality'
                else:
                    # Offline evaluation format
                    relevance_key = 'relevance'
                    precision_key = 'precision'
                    hallucination_key = 'hallucination'
                    quality_key = 'quality'
                
                with col_rel:
                    relevance_score = eval_results.get(relevance_key, 0.0)
                    relevance_threshold = st.session_state.eval_thresholds.get('relevance_threshold', 0.7)
                    relevance_status = "✅" if relevance_score >= relevance_threshold else "⚠️"
                    st.metric(
                        "Answer Relevance", 
                        f"{relevance_score:.3f} {relevance_status}",
                        help="How well the answer addresses the query"
                    )
                
                with col_prec:
                    precision_score = eval_results.get(precision_key, 0.0)
                    precision_threshold = st.session_state.eval_thresholds.get('precision_threshold', 0.8)
                    precision_status = "✅" if precision_score >= precision_threshold else "⚠️"
                    st.metric(
                        "Context Precision", 
                        f"{precision_score:.3f} {precision_status}",
                        help="How much of the answer is grounded in retrieved context"
                    )
                
                with col_hall:
                    hallucination_score = eval_results.get(hallucination_key, 0.0)
                    hallucination_threshold = st.session_state.eval_thresholds.get('hallucination_threshold', 0.6)
                    hallucination_status = "✅" if hallucination_score <= hallucination_threshold else "⚠️"
                    st.metric(
                        "Hallucination Risk", 
                        f"{hallucination_score:.3f} {hallucination_status}",
                        help="Lower scores indicate less risk of hallucination"
                    )
                
                # Overall quality assessment
                overall_quality = eval_results.get(quality_key, 'unknown')
                quality_colors = {
                    'excellent': '🟢',
                    'good': '🟡', 
                    'fair': '🟠',
                    'poor': '🔴',
                    'unknown': '⚪'
                }
                
                st.markdown(f"**Overall Quality:** {quality_colors.get(overall_quality, '⚪')} {overall_quality.title()}")
                
                # Show detailed explanation if available
                explanation = eval_results.get('explanation', eval_results.get('passes', None))
                if explanation:
                    with st.expander("📋 Detailed Evaluation Breakdown"):
                        if isinstance(explanation, str):
                            st.markdown(explanation)
                        else:
                            st.json(explanation)
            
            # Display cost tracking information if available
            if ('last_token_usage' in st.session_state and st.session_state.last_token_usage and
                'last_cost_estimate' in st.session_state and st.session_state.last_cost_estimate):
                
                st.markdown("---")
                st.markdown("### 💰 Cost Analysis")
                
                token_usage = st.session_state.last_token_usage
                cost_estimate = st.session_state.last_cost_estimate
                
                # Token usage metrics
                col_prompt, col_completion, col_total = st.columns(3)
                
                with col_prompt:
                    st.metric(
                        "Prompt Tokens",
                        f"{token_usage.prompt_tokens:,}",
                        help="Tokens used for input prompt and context"
                    )
                
                with col_completion:
                    st.metric(
                        "Completion Tokens", 
                        f"{token_usage.completion_tokens:,}",
                        help="Tokens generated in the response"
                    )
                
                with col_total:
                    st.metric(
                        "Total Tokens",
                        f"{token_usage.total_tokens:,}",
                        help="Total tokens used for this request"
                    )
                
                # Cost breakdown
                col_cost1, col_cost2 = st.columns(2)
                
                with col_cost1:
                    st.metric(
                        "Request Cost",
                        f"${cost_estimate.total_cost:.6f}",
                        help="Estimated cost for this single request"
                    )
                
                with col_cost2:
                    session_stats = st.session_state.session_cost_stats
                    st.metric(
                        "Session Total",
                        f"${session_stats['total_cost']:.4f}",
                        help="Total cost for this session"
                    )
                
                # Session statistics in expandable section
                with st.expander("📊 Session Statistics"):
                    if st.session_state.cost_aware_llm:
                        stats = st.session_state.cost_aware_llm.get_session_stats()
                        
                        col_stats1, col_stats2 = st.columns(2)
                        
                        with col_stats1:
                            st.write(f"**Total Requests:** {stats['total_requests']}")
                            st.write(f"**Total Tokens:** {stats['total_tokens']:,}")
                            st.write(f"**Average Tokens/Request:** {stats['average_tokens_per_request']:.1f}")
                        
                        with col_stats2:
                            st.write(f"**Total Session Cost:** ${stats['total_cost']:.4f}")
                            st.write(f"**Average Cost/Request:** ${stats['average_cost_per_request']:.6f}")
                            st.write(f"**Model:** {stats['model']}")
                        
                        # Export option
                        if st.button("📥 Export Cost Log", help="Export detailed cost log to JSON file"):
                            try:
                                st.session_state.cost_aware_llm.export_request_log()
                                st.success("✅ Cost log exported to llm_request_log.json")
                            except Exception as e:
                                st.error(f"❌ Export failed: {e}")
        
        with st.expander("Show Retrieved Context"):
            if hasattr(st.session_state, 'last_context') and st.session_state.last_context:
                # Check if we have enhanced retrieval results
                if (hasattr(st.session_state, 'retrieval_method') and 
                    st.session_state.retrieval_method == "enhanced" and
                    hasattr(st.session_state.last_context[0], 'score')):
                    # Display enhanced results
                    display_retrieval_results(st.session_state.last_context)
                else:
                    # Display basic results
                    for i, doc in enumerate(st.session_state.last_context, 1):
                        st.markdown(f"**Relevant Document {i}:**")
                        if hasattr(doc, 'page_content'):
                            st.markdown(doc.page_content)
                        else:
                            st.markdown(str(doc))
                        st.markdown("---")
            else:
                st.info("No context available. Ask a question first to see retrieved documents.")
            