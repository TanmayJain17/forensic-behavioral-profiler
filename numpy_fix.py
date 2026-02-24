# final_numpy_fix.py - Fix the numpy._core import issue
"""
FINAL NUMPY CORE FIX
===================

The error "No module named 'numpy._core'" occurs because:
1. Your DeBERTa model was saved with an older NumPy version
2. Current NumPy structure has changed
3. Need to update the model loading mechanism

This script provides multiple solutions.
"""

import subprocess
import sys
import os
import torch
import pickle
import numpy as np

def print_header(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def check_numpy_version():
    """Check NumPy version and structure."""
    print_header("CHECKING NUMPY STATUS")
    
    print(f"✅ NumPy version: {np.__version__}")
    print(f"✅ NumPy location: {np.__file__}")
    
    # Check for _core module
    try:
        import numpy._core
        print("✅ numpy._core: Available")
        return True
    except ImportError:
        print("❌ numpy._core: Not available")
        
        # Check for core module (older path)
        try:
            import numpy.core
            print("✅ numpy.core: Available (legacy)")
            return True
        except ImportError:
            print("❌ numpy.core: Not available")
            return False

def fix_numpy_core_import():
    """Fix the numpy._core import issue."""
    print_header("FIXING NUMPY CORE IMPORT")
    
    print("🔧 Strategy: Reinstall NumPy with proper core modules")
    
    commands = [
        ([sys.executable, "-m", "pip", "uninstall", "numpy", "-y"], "Removing current NumPy"),
        ([sys.executable, "-m", "pip", "install", "numpy==1.26.4"], "Installing stable NumPy 1.26.4"),
        ([sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", "scikit-learn"], "Rebuilding scikit-learn"),
    ]
    
    for command, description in commands:
        try:
            print(f"\n🔧 {description}")
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            
            if result.returncode == 0:
                print("✅ Success")
            else:
                print(f"⚠️ Warning: {result.stderr.strip()}")
                
        except Exception as e:
            print(f"❌ Error: {e}")

def create_model_compatibility_wrapper():
    """Create a wrapper to handle model loading compatibility."""
    print_header("CREATING MODEL COMPATIBILITY WRAPPER")
    
    wrapper_code = '''# model_loader_wrapper.py - Compatible model loader
"""
MODEL LOADER COMPATIBILITY WRAPPER
=================================

This wrapper handles NumPy compatibility issues when loading DeBERTa models.
It provides fallback mechanisms for different NumPy versions.
"""

import torch
import pickle
import numpy as np
import warnings
from typing import Any, Dict

def safe_torch_load(model_path: str, device: str = 'cpu') -> Dict[str, Any]:
    """Safely load PyTorch model with NumPy compatibility."""
    
    print(f"Loading model: {model_path}")
    
    # Method 1: Direct torch.load with weights_only=False
    try:
        print("Attempting direct torch.load...")
        model_data = torch.load(model_path, map_location=device, weights_only=False)
        print("✅ Direct loading successful")
        return model_data
        
    except Exception as e1:
        print(f"❌ Direct loading failed: {e1}")
        
        # Method 2: Load with pickle protocol fix
        try:
            print("Attempting with pickle protocol fix...")
            with open(model_path, 'rb') as f:
                model_data = torch.load(f, map_location=device, pickle_module=pickle)
            print("✅ Pickle protocol loading successful")
            return model_data
            
        except Exception as e2:
            print(f"❌ Pickle protocol failed: {e2}")
            
            # Method 3: Manual pickle loading
            try:
                print("Attempting manual pickle loading...")
                with open(model_path, 'rb') as f:
                    model_data = pickle.load(f)
                print("✅ Manual pickle loading successful")
                return model_data
                
            except Exception as e3:
                print(f"❌ Manual pickle failed: {e3}")
                
                # Method 4: Load with numpy compatibility layer
                try:
                    print("Attempting with NumPy compatibility layer...")
                    
                    # Add numpy._core alias if missing
                    if not hasattr(np, '_core'):
                        import numpy.core as core
                        np._core = core
                        print("✅ Added numpy._core compatibility alias")
                    
                    model_data = torch.load(model_path, map_location=device)
                    print("✅ NumPy compatibility loading successful")
                    return model_data
                    
                except Exception as e4:
                    print(f"❌ All loading methods failed")
                    print(f"Final error: {e4}")
                    raise RuntimeError(f"Could not load model {model_path}: {e4}")

def validate_model_data(model_data: Dict[str, Any]) -> bool:
    """Validate loaded model data structure."""
    
    required_keys = ['model_state_dict', 'model_config', 'label_names']
    missing_keys = []
    
    for key in required_keys:
        if key not in model_data:
            missing_keys.append(key)
    
    if missing_keys:
        print(f"⚠️ Missing model keys: {missing_keys}")
        print(f"Available keys: {list(model_data.keys())}")
        return False
    
    print("✅ Model data structure validated")
    return True

# Test the wrapper
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "week3_fixed_transformer.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        sys.exit(1)
    
    try:
        print("Testing model loading with compatibility wrapper...")
        model_data = safe_torch_load(model_path)
        
        if validate_model_data(model_data):
            print("🎉 Model loading test successful!")
            print(f"Model components: {list(model_data.keys())}")
            
            if 'label_names' in model_data:
                print(f"Labels: {len(model_data['label_names'])}")
        else:
            print("⚠️ Model data validation failed")
            
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
'''
    
    try:
        with open("model_loader_wrapper.py", "w") as f:
            f.write(wrapper_code)
        print("✅ Created model_loader_wrapper.py")
        return True
    except Exception as e:
        print(f"❌ Could not create wrapper: {e}")
        return False

def create_fixed_chatbot():
    """Create a version of the chatbot with fixed model loading."""
    print_header("CREATING FIXED CHATBOT VERSION")
    
    # Read the current integrated chatbot
    try:
        with open("integrated_behavioral_chatbot.py", "r") as f:
            content = f.read()
        
        # Replace the problematic model loading section
        old_loading = '''            if model_path.endswith('.pt'):
                model_package = torch.load(model_path, map_location=self.device)
            else:
                with open(model_path, 'rb') as f:
                    model_package = pickle.load(f)'''
        
        new_loading = '''            # Enhanced model loading with NumPy compatibility
            try:
                # Method 1: Direct torch.load
                model_package = torch.load(model_path, map_location=self.device, weights_only=False)
                logger.info("Model loaded with direct torch.load")
            except Exception as e1:
                logger.warning(f"Direct loading failed: {e1}")
                try:
                    # Method 2: Pickle loading
                    with open(model_path, 'rb') as f:
                        model_package = pickle.load(f)
                    logger.info("Model loaded with pickle")
                except Exception as e2:
                    logger.warning(f"Pickle loading failed: {e2}")
                    # Method 3: NumPy compatibility
                    try:
                        import numpy as np
                        if not hasattr(np, '_core'):
                            import numpy.core as core
                            np._core = core
                            logger.info("Added numpy._core compatibility")
                        model_package = torch.load(model_path, map_location=self.device)
                        logger.info("Model loaded with NumPy compatibility")
                    except Exception as e3:
                        raise RuntimeError(f"All model loading methods failed: {e3}")'''
        
        # Replace in content
        if old_loading in content:
            content = content.replace(old_loading, new_loading)
            
            # Write fixed version
            with open("integrated_behavioral_chatbot_fixed.py", "w") as f:
                f.write(content)
            
            print("✅ Created integrated_behavioral_chatbot_fixed.py")
            print("💡 This version has enhanced model loading with NumPy compatibility")
            return True
        else:
            print("⚠️ Could not find model loading section to replace")
            return False
            
    except Exception as e:
        print(f"❌ Error creating fixed chatbot: {e}")
        return False

def test_model_loading():
    """Test if the model can be loaded with different methods."""
    print_header("TESTING MODEL LOADING")
    
    model_path = "week3_fixed_transformer.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    # Test different loading methods
    methods = [
        ("torch.load with weights_only=False", lambda: torch.load(model_path, map_location='cpu', weights_only=False)),
        ("pickle.load", lambda: pickle.load(open(model_path, 'rb'))),
        ("torch.load with numpy compatibility", lambda: load_with_numpy_compat(model_path)),
    ]
    
    for method_name, load_func in methods:
        try:
            print(f"\n🧪 Testing {method_name}...")
            model_data = load_func()
            print(f"✅ {method_name} - SUCCESS")
            print(f"   Keys: {list(model_data.keys()) if isinstance(model_data, dict) else 'Not a dict'}")
            return True
            
        except Exception as e:
            print(f"❌ {method_name} - FAILED: {e}")
    
    return False

def load_with_numpy_compat(model_path):
    """Load model with NumPy compatibility."""
    import numpy as np
    
    # Add numpy._core if missing
    if not hasattr(np, '_core'):
        import numpy.core as core
        np._core = core
    
    return torch.load(model_path, map_location='cpu')

def main():
    """Main fix function."""
    print_header("FINAL NUMPY CORE FIX")
    
    print("🎯 Issue: numpy._core module not found when loading DeBERTa model")
    print("📊 Status: PDF loading successful (61,078 documents!)")
    print("🔧 Solution: Fix NumPy compatibility for model loading")
    
    # Check current NumPy status
    numpy_ok = check_numpy_version()
    
    # Test model loading
    model_ok = test_model_loading()
    
    if model_ok:
        print("\n🎉 Model loading is working! Try running the chatbot again.")
        return
    
    print("\n" + "="*60)
    print("CHOOSE FIX APPROACH:")
    print("1. Fix NumPy installation (recommended)")
    print("2. Create compatibility wrapper")
    print("3. Create fixed chatbot version")
    print("4. All of the above")
    print("="*60)
    
    choice = input("Enter choice (1-4): ").strip()
    
    if choice == "1" or choice == "4":
        fix_numpy_core_import()
        
    if choice == "2" or choice == "4":
        create_model_compatibility_wrapper()
        
    if choice == "3" or choice == "4":
        create_fixed_chatbot()
    
    # Test again after fixes
    print_header("TESTING AFTER FIXES")
    
    if test_model_loading():
        print("\n🎉 SUCCESS! Model loading is now working")
        print("✅ You can run: python integrated_behavioral_chatbot.py")
        if choice == "3" or choice == "4":
            print("✅ Or run: python integrated_behavioral_chatbot_fixed.py")
    else:
        print("\n⚠️ Still having issues. Try this manual command:")
        print("pip uninstall numpy scikit-learn -y")
        print("pip install numpy==1.26.4 scikit-learn")

if __name__ == "__main__":
    main()