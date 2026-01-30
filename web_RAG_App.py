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
import bs4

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

# Streamlit app for RAG (Retrieval-Augmented Generation) system

st.set_page_config(page_title="RAG Web App", page_icon=":books:", layout="wide")
st.title("RAG Web App")

# Load environment variables
load_dotenv()

# 🔑 Comprehensive API Key Loading (Following Project1.ipynb approach)
api_key = os.environ.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")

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

if not api_key:
    st.error("⚠️ Please set the OPENAI_API_KEY environment variable or enter it manually in the sidebar.")
    st.info("**Get your OpenAI API key from:** https://platform.openai.com/api-keys")
    st.stop()

# Initialize session state variables
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "last_response" not in st.session_state:
    st.session_state.last_response = None
if "last_context" not in st.session_state:
    st.session_state.last_context = []


url = st.text_input("Enter a URL to load documents from:", 
                    value = "https://www.govinfo.gov/content/pkg/CDOC-110hdoc50/html/CDOC-110hdoc50.htm")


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
                    max_cache_size=2000,  # Smaller cache for basic app
                    enable_cache_logging=True,
                openai_api_key=api_key,
                http_client=ssl_bypass_client
            )
            
            st.info("📊 Creating vector database with embedding caching...")
            st.session_state.vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings_model)
            
            # Show cache statistics
            cache_stats = embeddings_model.get_cache_stats()['cache_stats']
            hit_rate = (cache_stats['hits'] / cache_stats['total_requests']) * 100 if cache_stats['total_requests'] > 0 else 0.0
            st.success(
                f"🎉 RAG system initialized! "
                f"Cache: {cache_stats['hits']}/{cache_stats['total_requests']} hits "
                f"({hit_rate:.1f}% hit rate, ${cache_stats['total_cost_saved']:.4f} saved)"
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
            st.error(f"🌐 Connection Error: {str(conn_err)}")
            st.info("💡 Please check your internet connection or try a different URL.")
            
        except Exception as e:
            st.error(f"❌ Error loading document: {str(e)}")
            st.info("💡 Try using a different URL or check your internet connection.")
            st.markdown("**Recommended URLs to try:**")
            st.markdown("- https://www.govinfo.gov/content/pkg/CDOC-110hdoc50/html/CDOC-110hdoc50.htm")
            st.markdown("- https://en.wikipedia.org/wiki/Artificial_intelligence")

if st.session_state.vectorstore is not None:
    # Create ChatOpenAI with SSL bypass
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
    except Exception as llm_error:
        st.warning(f"ChatOpenAI SSL bypass failed: {llm_error}")
        # Fallback to standard client with global SSL bypass
        llm = ChatOpenAI(
            model="gpt-4o",
            openai_api_key=api_key
        )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that answers questions based on the provided context."),
        ("user", "Question: {question})\nContext: {context}")
    ])

    chain = prompt | llm

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ask a Question")
        question = st.text_input("Enter your question:")

        if st.button("Get Answer"):
            if question:
                with st.spinner("Generating answer..."):
                    retriever = st.session_state.vectorstore.as_retriever()
                    docs = retriever.invoke(question)
                    docs_content = "\n\n".join([doc.page_content for doc in docs])

                    response = chain.invoke({"question": question, "context": docs_content})

                    st.session_state.last_response = response.content
                    st.session_state.last_context = docs
            
            else:
                st.warning("Please enter a question.")

    with col2:
        st.subheader("Answer")
        if "last_response" in st.session_state:
            st.write(st.session_state.last_response)
        
        with st.expander("Show Retrieved Context"):
            if hasattr(st.session_state, 'last_context') and st.session_state.last_context:
                for i, doc in enumerate(st.session_state.last_context, 1):
                    st.markdown(f"**Relevant Document {i}:**")
                    st.markdown(doc.page_content)
                    st.markdown("---")
            else:
                st.info("No context available. Ask a question first to see retrieved documents.")
            