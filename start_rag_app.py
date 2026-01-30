"""
RAG Application Startup Script
Ensures proper application startup with error handling
"""

import subprocess
import sys
import time
import requests
import os

def check_port_available(port):
    """Check if a port is available"""
    try:
        response = requests.get(f"http://localhost:{port}", timeout=2)
        return False  # Port is in use
    except requests.exceptions.ConnectionError:
        return True  # Port is available
    except Exception:
        return True  # Assume available

def kill_existing_streamlit():
    """Kill any existing Streamlit processes"""
    try:
        if os.name == 'nt':  # Windows
            subprocess.run(['taskkill', '/f', '/im', 'streamlit.exe'], 
                          capture_output=True, text=True)
        else:  # Unix-like
            subprocess.run(['pkill', '-f', 'streamlit'], 
                          capture_output=True, text=True)
    except Exception as e:
        print(f"Note: {e}")

def start_rag_application(port=8503):
    """Start the RAG application with proper error handling"""
    
    print(f"🚀 Starting RAG Application on port {port}")
    
    # Step 1: Check if port is already in use
    if not check_port_available(port):
        print(f"⚠️ Port {port} is already in use")
        print("🔄 Attempting to clear existing Streamlit processes...")
        kill_existing_streamlit()
        time.sleep(2)
    
    # Step 2: Start the application
    try:
        print("📂 Changing to project directory...")
        os.chdir(r"c:\Users\UQWQPJV\AI Projects\RAG using Lagchain")
        
        print("🌟 Starting Streamlit application...")
        cmd = [
            sys.executable, "-m", "streamlit", "run", 
            "web_RAG_App_Extended.py", 
            "--server.port", str(port),
            "--server.headless", "false"
        ]
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Wait a moment for startup
        print("⏳ Waiting for application to start...")
        time.sleep(3)
        
        # Check if it's running
        for attempt in range(10):
            try:
                response = requests.get(f"http://localhost:{port}", timeout=2)
                print(f"✅ Application is running successfully!")
                print(f"🌐 Open your browser to: http://localhost:{port}")
                return True
            except requests.exceptions.ConnectionError:
                print(f"   Attempt {attempt + 1}/10: Still starting...")
                time.sleep(1)
        
        print(f"❌ Application failed to start properly")
        return False
        
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        return False

def main():
    """Main function"""
    print("🎯 Production-Grade RAG Application Launcher")
    print("=" * 50)
    
    # Check dependencies
    print("📋 Checking requirements...")
    required_files = [
        "web_RAG_App_Extended.py",
        "rag_evaluation.py",
        "enhanced_retrieval.py",
        "production_config.py"
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        return False
    
    print("✅ All required files found")
    
    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        print(f"✅ OpenAI API key found (starts with: {api_key[:8]}...)")
    else:
        print("⚠️ OpenAI API key not found in environment")
        print("💡 Set OPENAI_API_KEY or enter it manually in the app")
    
    # Start application
    success = start_rag_application()
    
    if success:
        print("\n🎉 RAG Application is ready!")
        print("📊 Features available:")
        print("   ✅ Enhanced retrieval with re-ranking")
        print("   ✅ Real-time evaluation framework")
        print("   ✅ SSL bypass for corporate environments")
        print("   ✅ Production configuration presets")
        print("   ✅ File upload and URL processing")
    else:
        print("\n❌ Failed to start application")
        print("💡 Try running manually: streamlit run web_RAG_App_Extended.py --server.port 8503")

if __name__ == "__main__":
    main()