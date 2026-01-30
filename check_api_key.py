#!/usr/bin/env python3
"""
Safe API key checker - doesn't expose the actual key
"""
import os
from dotenv import load_dotenv

print("🔍 Checking OpenAI API key setup...")
print("=" * 50)

# Load environment variables
load_dotenv()

# Check different sources for API key
env_key = os.environ.get("OPENAI_API_KEY")
getenv_key = os.getenv("OPENAI_API_KEY")

print(f"📁 Current directory: {os.getcwd()}")
print(f"📄 .env file exists: {os.path.exists('.env')}")

if env_key:
    print("✅ API key found via os.environ.get()")
    print(f"   Key starts with: {env_key[:10]}...")
    print(f"   Key length: {len(env_key)} characters")
elif getenv_key:
    print("✅ API key found via os.getenv()")
    print(f"   Key starts with: {getenv_key[:10]}...")
    print(f"   Key length: {len(getenv_key)} characters")
else:
    print("❌ No API key found")
    print("\n💡 Solutions:")
    print("1. Check your .env file contains: OPENAI_API_KEY=your_actual_key")
    print("2. Make sure there are no extra spaces or quotes")
    print("3. Restart VS Code after setting environment variables")
    
    # Check if .env exists and show content structure
    if os.path.exists('.env'):
        print(f"\n📄 .env file found. Checking structure...")
        try:
            with open('.env', 'r') as f:
                content = f.read()
                if 'OPENAI_API_KEY' in content:
                    print("✅ OPENAI_API_KEY found in .env file")
                    lines = content.strip().split('\n')
                    for i, line in enumerate(lines, 1):
                        if 'OPENAI_API_KEY' in line and '=' in line:
                            key_part = line.split('=', 1)[1].strip()
                            if key_part:
                                print(f"✅ Line {i}: API key value exists ({len(key_part)} chars)")
                            else:
                                print(f"❌ Line {i}: API key value is empty")
                else:
                    print("❌ OPENAI_API_KEY not found in .env file")
                    print("📝 File content preview (first 200 chars):")
                    print(content[:200] + "..." if len(content) > 200 else content)
        except Exception as e:
            print(f"❌ Error reading .env file: {e}")

print("\n" + "=" * 50)
print("🎯 If you need to update your API key:")
print("1. Get a new key from: https://platform.openai.com/api-keys")
print("2. Update your .env file with: OPENAI_API_KEY=your_new_key")
print("3. Restart this application")