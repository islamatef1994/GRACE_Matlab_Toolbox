#!/usr/bin/env python3
"""
Test script to verify flood prediction environment setup
"""

import sys

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    print("-" * 60)
    
    packages = {
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'matplotlib': 'Matplotlib',
        'sklearn': 'Scikit-learn',
        'rasterio': 'Rasterio',
        'geopandas': 'GeoPandas',
        'shapely': 'Shapely'
    }
    
    optional_packages = {
        'xgboost': 'XGBoost',
        'shap': 'SHAP'
    }
    
    all_ok = True
    
    # Test required packages
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"✓ {name:20s} - OK")
        except ImportError as e:
            print(f"✗ {name:20s} - MISSING")
            print(f"  Error: {e}")
            all_ok = False
    
    print("\nOptional packages:")
    print("-" * 60)
    
    # Test optional packages
    for module, name in optional_packages.items():
        try:
            __import__(module)
            print(f"✓ {name:20s} - OK")
        except ImportError:
            print(f"○ {name:20s} - Not installed (optional)")
    
    print("-" * 60)
    
    if all_ok:
        print("\n✓ All required packages are installed!")
        print("\nYou can now run the flood prediction script:")
        print("  python flood_prediction_rf_xgboost.py --data-path /path/to/data")
        return 0
    else:
        print("\n✗ Some required packages are missing.")
        print("\nInstall missing packages with:")
        print("  pip install -r requirements_flood.txt")
        return 1


def test_script_exists():
    """Check if main script exists"""
    import os
    
    print("\nChecking for main script...")
    print("-" * 60)
    
    script_path = "flood_prediction_rf_xgboost.py"
    if os.path.exists(script_path):
        print(f"✓ {script_path} found")
        return True
    else:
        print(f"✗ {script_path} not found")
        return False


def main():
    print("\n" + "=" * 60)
    print("FLOOD PREDICTION ENVIRONMENT TEST")
    print("=" * 60 + "\n")
    
    # Test imports
    import_status = test_imports()
    
    # Test script exists
    script_exists = test_script_exists()
    
    print("\n" + "=" * 60)
    if import_status == 0 and script_exists:
        print("SETUP COMPLETE - Ready to run!")
    else:
        print("SETUP INCOMPLETE - Please install missing components")
    print("=" * 60 + "\n")
    
    return import_status


if __name__ == "__main__":
    sys.exit(main())
