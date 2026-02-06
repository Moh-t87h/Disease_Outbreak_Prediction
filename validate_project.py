"""
Project Validation Script
Checks if all components of the disease outbreak prediction project are working
"""

import os
import sys
from pathlib import Path
import importlib.util

def check_symbol(success):
    """Return checkmark or X"""
    return "✓" if success else "✗"

def check_import(package_name):
    """Check if package can be imported"""
    try:
        spec = importlib.util.find_spec(package_name)
        return spec is not None
    except (ImportError, ModuleNotFoundError):
        return False

def check_file_exists(filepath):
    """Check if file exists"""
    return Path(filepath).exists()

def check_directory_exists(dirpath):
    """Check if directory exists"""
    return Path(dirpath).is_dir()

def count_files_in_directory(dirpath, pattern="*.csv"):
    """Count files matching pattern in directory"""
    if not Path(dirpath).is_dir():
        return 0
    return len(list(Path(dirpath).glob(pattern)))

def main():
    print("\n" + "="*60)
    print("DISEASE OUTBREAK PREDICTION - PROJECT VALIDATION")
    print("="*60 + "\n")
    
    errors = []
    warnings = []
    
    # 1. Check Python packages
    print("1. Python Dependencies")
    print("-" * 40)
    
    packages = {
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'tensorflow': 'TensorFlow',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'joblib': 'Joblib',
    }
    
    for pkg, name in packages.items():
        status = check_import(pkg)
        print(f"  {check_symbol(status)} {name}")
        if not status:
            errors.append(f"Missing package: {name} (install with: pip install {pkg})")
    
    # Optional packages
    optional_pkgs = {
        'pynetlogo': 'pyNetLogo (optional)',
        'plotly': 'Plotly (optional)',
    }
    
    for pkg, name in optional_pkgs.items():
        status = check_import(pkg)
        print(f"  {check_symbol(status)} {name}")
        if not status:
            warnings.append(f"Optional package missing: {name}")
    
    print()
    
    # 2. Check project files
    print("2. Project Files")
    print("-" * 40)
    
    required_files = {
        'disease_outbreak_model.nlogo': 'NetLogo model',
        '1_run_netlogo_simulations.py': 'Simulation runner',
        '2_preprocess_data.py': 'Data preprocessor',
        '3_train_models.py': 'Model trainer',
        'requirements.txt': 'Requirements file',
        'README.md': 'Documentation',
        'QUICKSTART.md': 'Quick start guide',
    }
    
    for filepath, description in required_files.items():
        status = check_file_exists(filepath)
        print(f"  {check_symbol(status)} {description}")
        if not status:
            errors.append(f"Missing file: {filepath}")
    
    print()
    
    # 3. Check data directories
    print("3. Data Status")
    print("-" * 40)
    
    # Simulation data
    sim_dir = "simulation_data"
    sim_exists = check_directory_exists(sim_dir)
    print(f"  {check_symbol(sim_exists)} Simulation data directory")
    
    if sim_exists:
        csv_count = count_files_in_directory(sim_dir, "*.csv")
        combined_exists = check_file_exists(f"{sim_dir}/combined_outbreak_data.csv")
        
        print(f"    - Individual CSVs: {csv_count}")
        print(f"    - Combined data: {check_symbol(combined_exists)}")
        
        if csv_count == 0:
            warnings.append("No simulation CSV files found - run NetLogo simulations")
        elif csv_count < 30:
            warnings.append(f"Only {csv_count} simulations - recommend at least 30")
        
        if not combined_exists:
            warnings.append("Combined data file missing - run 2_preprocess_data.py")
    else:
        warnings.append(f"Directory {sim_dir}/ not found - create with: mkdir {sim_dir}")
    
    # Processed data
    proc_dir = "processed_data"
    proc_exists = check_directory_exists(proc_dir)
    print(f"  {check_symbol(proc_exists)} Processed data directory")
    
    if proc_exists:
        required_arrays = ['X_train.npy', 'X_val.npy', 'X_test.npy', 
                          'y_train.npy', 'y_val.npy', 'y_test.npy']
        array_count = sum(1 for arr in required_arrays 
                         if check_file_exists(f"{proc_dir}/{arr}"))
        scalers_exist = check_file_exists(f"{proc_dir}/scalers.pkl")
        
        print(f"    - Data arrays: {array_count}/6")
        print(f"    - Scalers: {check_symbol(scalers_exist)}")
        
        if array_count < 6:
            warnings.append("Incomplete processed data - run 2_preprocess_data.py")
        if not scalers_exist:
            warnings.append("Scalers missing - run 2_preprocess_data.py")
    else:
        warnings.append(f"Directory {proc_dir}/ not found - run preprocessing")
    
    print()
    
    # 4. Check models
    print("4. Trained Models")
    print("-" * 40)
    
    model_dir = "models"
    model_exists = check_directory_exists(model_dir)
    print(f"  {check_symbol(model_exists)} Models directory")
    
    if model_exists:
        model_types = ['lstm', 'gru', 'bilstm', 'attention_lstm']
        model_count = sum(1 for mtype in model_types 
                         if check_file_exists(f"{model_dir}/{mtype}_best.keras"))
        
        print(f"    - Trained models: {model_count}/4")
        
        for mtype in model_types:
            exists = check_file_exists(f"{model_dir}/{mtype}_best.keras")
            print(f"      {check_symbol(exists)} {mtype.upper()}")
        
        if model_count == 0:
            warnings.append("No trained models - run 3_train_models.py")
        elif model_count < 4:
            warnings.append(f"Only {model_count}/4 models trained")
    else:
        warnings.append(f"Directory {model_dir}/ not found - run training")
    
    print()
    
    # 5. Check results
    print("5. Results & Visualizations")
    print("-" * 40)
    
    results_dir = "results"
    results_exists = check_directory_exists(results_dir)
    print(f"  {check_symbol(results_exists)} Results directory")
    
    if results_exists:
        png_count = count_files_in_directory(results_dir, "*.png")
        json_count = count_files_in_directory(results_dir, "*.json")
        comparison_exists = check_file_exists(f"{results_dir}/model_comparison.csv")
        
        print(f"    - Visualizations: {png_count}")
        print(f"    - Metrics (JSON): {json_count}")
        print(f"    - Comparison table: {check_symbol(comparison_exists)}")
        
        if png_count == 0:
            warnings.append("No visualizations - run 3_train_models.py")
    else:
        warnings.append(f"Directory {results_dir}/ not found")
    
    print()
    
    # Summary
    print("="*60)
    print("VALIDATION SUMMARY")
    print("="*60 + "\n")
    
    if not errors and not warnings:
        print("🎉 ALL CHECKS PASSED! Your project is ready!")
        print("\nNext steps:")
        print("  1. Open interactive_analysis.ipynb in Jupyter")
        print("  2. Review visualizations in results/ folder")
        print("  3. Prepare your presentation")
        return 0
    
    if errors:
        print(f"❌ ERRORS FOUND ({len(errors)}):")
        for i, error in enumerate(errors, 1):
            print(f"  {i}. {error}")
        print()
    
    if warnings:
        print(f"⚠️  WARNINGS ({len(warnings)}):")
        for i, warning in enumerate(warnings, 1):
            print(f"  {i}. {warning}")
        print()
    
    print("="*60)
    
    if errors:
        print("\nFix errors before proceeding!")
        print("See QUICKSTART.md for setup instructions")
        return 1
    else:
        print("\nNo critical errors - you can proceed!")
        print("Address warnings to improve results")
        return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
