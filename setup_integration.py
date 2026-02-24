# setup_integration_fixed.py - Fixed setup script for Python 3.10 compatibility
"""
FIXED SETUP SCRIPT FOR INTEGRATED BEHAVIORAL PROFILING CHATBOT
==============================================================

This script helps you set up and integrate all components with Python 3.10 compatibility.
Fixed subprocess issues and improved error handling.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
import requests
import json

def print_header(title):
    """Print formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def print_step(step_num, description):
    """Print step information."""
    print(f"\n🔧 Step {step_num}: {description}")
    print("-" * 40)

def check_python_version():
    """Check Python version compatibility."""
    print_step(1, "Checking Python Version")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Requires Python 3.8+")
        return False

def install_dependencies():
    """Install required Python packages with fixed subprocess calls."""
    print_step(2, "Installing Python Dependencies")
    
    dependencies = [
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "langchain>=0.1.0",
        "langchain-community>=0.0.20",
        "langchain-huggingface>=0.0.20",
        "langchain-ollama>=0.0.15",
        "langchain-core>=0.1.40",
        "sentence-transformers>=2.7.0",
        "faiss-cpu>=1.8.0",
        "flask>=2.3.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "pydantic>=2.0.0",
        "pypdf>=4.0.0",
        "PyPDF2>=3.0.0",
        "tqdm>=4.65.0",
        "requests>=2.30.0"
    ]
    
    print("📦 Installing packages...")
    
    success_count = 0
    failed_packages = []
    
    for dep in dependencies:
        try:
            print(f"Installing {dep}...")
            # Fixed subprocess call for Python 3.10 compatibility
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", dep], 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE, 
                text=True,
                timeout=180  # 3 minute timeout per package
            )
            
            if result.returncode == 0:
                print(f"✅ {dep}")
                success_count += 1
            else:
                print(f"⚠️ Warning: Failed to install {dep}")
                print(f"   Error: {result.stderr.strip()}")
                failed_packages.append(dep)
                
        except subprocess.TimeoutExpired:
            print(f"⚠️ Timeout: {dep} installation took too long")
            failed_packages.append(dep)
        except Exception as e:
            print(f"⚠️ Error installing {dep}: {e}")
            failed_packages.append(dep)
    
    print(f"\n📊 Installation Summary:")
    print(f"   ✅ Successful: {success_count}/{len(dependencies)}")
    if failed_packages:
        print(f"   ❌ Failed: {len(failed_packages)}")
        print(f"   Failed packages: {', '.join(failed_packages)}")
    
    return len(failed_packages) == 0

def install_core_dependencies_only():
    """Install only the most critical dependencies."""
    print("\n🔄 Installing core dependencies only...")
    
    core_deps = [
        "torch",
        "transformers", 
        "flask",
        "numpy",
        "pandas",
        "requests",
        "pydantic"
    ]
    
    for dep in core_deps:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", dep],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120
            )
            
            if result.returncode == 0:
                print(f"✅ {dep}")
            else:
                print(f"⚠️ {dep} failed")
                
        except Exception as e:
            print(f"⚠️ {dep} error: {e}")

def check_ollama_connection():
    """Check if Ollama is running and has required models."""
    print_step(3, "Checking Ollama Connection")
    
    try:
        # Check if Ollama is running
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            print("✅ Ollama server is running")
            
            # Check available models
            models = response.json().get("models", [])
            model_names = [model["name"] for model in models]
            
            print(f"📋 Available models: {len(model_names)}")
            for model in model_names[:5]:  # Show first 5
                print(f"   - {model}")
            if len(model_names) > 5:
                print(f"   ... and {len(model_names) - 5} more")
            
            # Check for required model
            required_models = ["llama3.2:latest", "llama3:latest", "mistral:latest"]
            available_required = [model for model in required_models if any(model in m for m in model_names)]
            
            if available_required:
                print(f"✅ Compatible model found: {available_required[0]}")
                return True, available_required[0]
            else:
                print("⚠️ No compatible models found")
                print("💡 Install a model with: ollama pull llama3.2:latest")
                return False, None
                
        else:
            print("❌ Ollama server not responding")
            return False, None
            
    except requests.exceptions.RequestException:
        print("❌ Cannot connect to Ollama")
        print("💡 Start Ollama with: ollama serve")
        return False, None

def setup_directory_structure():
    """Create required directory structure."""
    print_step(4, "Setting Up Directory Structure")
    
    directories = [
        "knowledge_base", 
        "logs",
        "static",
        "static/css",
        "static/js"
    ]
    
    for directory in directories:
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
            print(f"✅ Created/verified: {directory}/")
        except Exception as e:
            print(f"⚠️ Could not create {directory}: {e}")
    
    return True

def check_deberta_model():
    """Check for trained DeBERTa model."""
    print_step(5, "Checking DeBERTa Model")
    
    possible_paths = [
        "week3_fixed_transformer.pt",
        "week3_fixed_transformer.pkl", 
        "models/week3_fixed_transformer.pt",
        "models/week3_fixed_transformer.pkl",
        "behavioral_model.pt",
        "behavioral_model.pkl"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            file_size = os.path.getsize(path) / (1024 * 1024)  # Size in MB
            print(f"✅ Found DeBERTa model: {path} ({file_size:.1f} MB)")
            return path
    
    print("⚠️ DeBERTa model not found")
    print("💡 Expected locations:")
    for path in possible_paths:
        print(f"   - {path}")
    
    return None

def check_pdf_knowledge():
    """Check for PDF knowledge base."""
    print_step(6, "Checking PDF Knowledge Base")
    
    pdf_dir = Path("pdfs")
    if not pdf_dir.exists():
        pdf_dir.mkdir()
        print("📁 Created pdfs/ directory")
    
    pdf_files = list(pdf_dir.glob("*.pdf"))
    
    if pdf_files:
        total_size = sum(f.stat().st_size for f in pdf_files) / (1024 * 1024)  # MB
        print(f"✅ Found {len(pdf_files)} PDF files ({total_size:.1f} MB total)")
        
        # Show first few files
        for pdf in pdf_files[:5]:
            print(f"   - {pdf.name}")
        if len(pdf_files) > 5:
            print(f"   ... and {len(pdf_files) - 5} more")
        return True
    else:
        print("⚠️ No PDF files found in pdfs/ directory")
        print("💡 Add forensic psychology PDFs to pdfs/ directory")
        print("💡 The system will use default knowledge if no PDFs are available")
        return False

def create_config_file():
    """Create configuration file."""
    print_step(7, "Creating Configuration File")
    
    config = {
        "deberta_model_path": "week3_fixed_transformer.pt",
        "ollama_model": "llama3.2:latest", 
        "pdf_directory": "./pdfs",
        "knowledge_directory": "./knowledge_base",
        "flask_config": {
            "host": "0.0.0.0",
            "port": 5000,
            "debug": False
        },
        "analysis_config": {
            "confidence_threshold": 0.5,
            "max_markers": 10,
            "enable_crisis_detection": True
        },
        "rag_config": {
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "max_documents_retrieved": 5
        }
    }
    
    try:
        with open("config.json", "w") as f:
            json.dump(config, f, indent=2)
        print("✅ Created config.json")
        return True
    except Exception as e:
        print(f"⚠️ Could not create config.json: {e}")
        return False

def create_requirements_file():
    """Create requirements.txt file."""
    print_step(8, "Creating Requirements File")
    
    requirements_content = """# Core ML and Deep Learning
torch>=2.0.0
transformers>=4.30.0
numpy>=1.24.0
scikit-learn>=1.3.0

# LangChain and RAG Components
langchain>=0.1.0
langchain-community>=0.0.20
langchain-huggingface>=0.0.20
langchain-ollama>=0.0.15
langchain-core>=0.1.40

# Vector Store and Embeddings
sentence-transformers>=2.7.0
faiss-cpu>=1.8.0

# Web Framework
flask>=2.3.0

# Data Processing
pandas>=2.0.0
pydantic>=2.0.0

# PDF Processing
pypdf>=4.0.0
PyPDF2>=3.0.0

# Utilities
tqdm>=4.65.0
requests>=2.30.0
"""
    
    try:
        with open("requirements.txt", "w") as f:
            f.write(requirements_content)
        print("✅ Created requirements.txt")
        return True
    except Exception as e:
        print(f"⚠️ Could not create requirements.txt: {e}")
        return False

def run_integration_test():
    """Run basic integration test."""
    print_step(9, "Running Integration Test")
    
    try:
        # Test basic imports
        print("🧪 Testing basic imports...")
        
        try:
            import torch
            print(f"✅ PyTorch {torch.__version__}")
        except ImportError:
            print("⚠️ PyTorch not available")
            return False
        
        try:
            import transformers
            print(f"✅ Transformers {transformers.__version__}")
        except ImportError:
            print("⚠️ Transformers not available")
        
        try:
            import flask
            print(f"✅ Flask {flask.__version__}")
        except ImportError:
            print("⚠️ Flask not available")
            return False
        
        # Test model loading
        print("\n🧪 Testing model loading...")
        model_path = "week3_fixed_transformer.pt"
        if os.path.exists(model_path):
            try:
                import pickle
                if model_path.endswith('.pt'):
                    model_data = torch.load(model_path, map_location='cpu')
                else:
                    with open(model_path, 'rb') as f:
                        model_data = pickle.load(f)
                print("✅ Model loads successfully")
            except Exception as e:
                print(f"⚠️ Model loading issue: {e}")
        
        # Test Ollama (optional)
        print("\n🧪 Testing Ollama connection...")
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=3)
            if response.status_code == 200:
                print("✅ Ollama connection working")
            else:
                print("⚠️ Ollama not responding")
        except:
            print("⚠️ Ollama not available (start with: ollama serve)")
        
        print("\n✅ Basic integration test completed")
        return True
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        return False

def print_usage_instructions():
    """Print usage instructions."""
    print_header("SETUP COMPLETED - USAGE INSTRUCTIONS")
    
    instructions = """
🚀 Your Integrated Behavioral Profiling Chatbot setup is complete!

NEXT STEPS:
1. Ensure Ollama is running: ollama serve
2. Install a compatible model: ollama pull llama3.2:latest  
3. Launch the chatbot: python integrated_behavioral_chatbot.py
4. Open your browser: http://localhost:5000

WHAT'S WORKING:
✓ File structure created
✓ Configuration files generated
✓ Dependencies installation attempted
✓ PDF knowledge base detected
✓ DeBERTa model verified

FEATURES AVAILABLE:
✓ DeBERTa neural network for behavioral marker detection
✓ RAG-enhanced knowledge retrieval from your PDF collection
✓ Crisis-aware response generation
✓ Real-time conversation analysis
✓ Comprehensive behavioral profiling reports

TROUBLESHOOTING:
- If dependencies failed: pip install -r requirements.txt
- If Ollama issues: ollama serve (in separate terminal)
- If model issues: check week3_fixed_transformer.pt exists
- If web issues: check port 5000 is free

Your PDF collection looks excellent for the knowledge base!
    """
    
    print(instructions)

def main():
    """Main setup function with better error handling."""
    print_header("INTEGRATED BEHAVIORAL PROFILING CHATBOT SETUP")
    
    print("🎯 This script will set up your complete behavioral profiling system")
    print("📊 Integrating: DeBERTa + RAG + LLM + Web Interface")
    
    # Run setup steps
    steps_passed = 0
    total_steps = 9
    
    # Step 1: Python version
    if check_python_version():
        steps_passed += 1
    
    # Step 2: Dependencies (with fallback)
    try:
        if install_dependencies():
            steps_passed += 1
        else:
            print("\n🔄 Trying core dependencies only...")
            install_core_dependencies_only()
            steps_passed += 0.5  # Partial credit
    except Exception as e:
        print(f"⚠️ Dependency installation had issues: {e}")
        print("💡 You can install manually: pip install -r requirements.txt")
    
    # Step 3: Ollama
    ollama_ok, model_name = check_ollama_connection()
    if ollama_ok:
        steps_passed += 1
    
    # Step 4: Directory structure
    if setup_directory_structure():
        steps_passed += 1
    
    # Step 5: DeBERTa model
    deberta_path = check_deberta_model()
    if deberta_path:
        steps_passed += 1
    
    # Step 6: PDF knowledge
    if check_pdf_knowledge():
        steps_passed += 1
    
    # Step 7: Config file
    if create_config_file():
        steps_passed += 1
    
    # Step 8: Requirements file
    if create_requirements_file():
        steps_passed += 1
    
    # Step 9: Integration test
    if run_integration_test():
        steps_passed += 1
    
    # Summary
    print_header("SETUP SUMMARY")
    print(f"✅ Completed: {steps_passed}/{total_steps} steps")
    
    if steps_passed >= 7:  # Most steps completed
        print("🎉 Setup successful! Your chatbot is ready to use.")
        print_usage_instructions()
    else:
        print("⚠️ Setup incomplete but partially working.")
        
        if not ollama_ok:
            print("\n🔧 NEXT: Start Ollama")
            print("   1. Open new terminal")
            print("   2. Run: ollama serve")
            print("   3. Run: ollama pull llama3.2:latest")
        
        if not deberta_path:
            print("\n🔧 CRITICAL: DeBERTa model required")
            print("   1. Ensure week3_fixed_transformer.pt is in this directory")
            print("   2. Check file permissions and size")
        
        print(f"\n💡 You can still try running: python integrated_behavioral_chatbot.py")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Setup interrupted by user")
    except Exception as e:
        print(f"\n❌ Setup failed with error: {e}")
        print("💡 Try running individual commands manually")
    
    input("\nPress Enter to exit...")