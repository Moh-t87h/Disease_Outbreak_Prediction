"""
Disease Outbreak Simulation Runner
Automates NetLogo simulations to generate training data
"""
import os
import pynetlogo
import pandas as pd
import numpy as np
from pathlib import Path
import time

# Configuration
NETLOGO_HOME = r"C:\Program Files\NetLogo 6.4.0"  # Default Windows installation path
MODEL_PATH = r"E:\Big Data\Data Sciense\final_project\disease_outbreak_model.nlogo"
OUTPUT_DIR = Path("E:/Big Data/Data Sciense/final_project/Simulation_data")
NUM_SIMULATIONS = 1200

# Simulation scenarios with parameter variations
SCENARIOS = {
    'baseline': {
        'transmission-probability': 0.15,
        'incubation-period': 5,
        'infectious-period': 10,
        'intervention-threshold': 5,
        'intervention-effectiveness': 50
    },
    'high_transmission': {
        'transmission-probability': 0.25,
        'incubation-period': 3,
        'infectious-period': 14,
        'intervention-threshold': 5,
        'intervention-effectiveness': 50
    },
    'low_transmission': {
        'transmission-probability': 0.05,
        'incubation-period': 7,
        'infectious-period': 7,
        'intervention-threshold': 5,
        'intervention-effectiveness': 50
    },
    'intervention_early': {
        'transmission-probability': 0.15,
        'incubation-period': 5,
        'infectious-period': 10,
        'intervention-threshold': 2,
        'intervention-effectiveness': 70
    },
    'intervention_late': {
        'transmission-probability': 0.15,
        'incubation-period': 5,
        'infectious-period': 10,
        'intervention-threshold': 10,
        'intervention-effectiveness': 30
    },
}

def setup_directories():
    """Create output directories"""
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"✓ Output directory created: {OUTPUT_DIR}")

def run_simulations():
    """Run NetLogo simulations with different parameter combinations"""
    
    print("\n" + "="*60)
    print("DISEASE OUTBREAK SIMULATION DATA GENERATION")
    print("="*60 + "\n")
    
    setup_directories()
    
    # Initialize NetLogo connection
    print("Connecting to NetLogo...")
    netlogo = pynetlogo.NetLogoLink(netlogo_home=NETLOGO_HOME)
    
    try:
        # Load model
        print(f"Loading model: {MODEL_PATH}")
        netlogo.load_model(MODEL_PATH)
        
        simulation_count = 0
        
        # Run simulations for each scenario
        for scenario_name, base_params in SCENARIOS.items():
            print(f"\n{'─'*60}")
            print(f"Scenario: {scenario_name.upper()}")
            print(f"{'─'*60}")
            
            # Generate variations within each scenario
            for i in range(NUM_SIMULATIONS // len(SCENARIOS)):
                simulation_count += 1
                
                # Add random variations to parameters
                params = base_params.copy()
                params['population-size'] = np.random.randint(800, 1500)
                params['initial-infected'] = np.random.randint(1, 10)
                params['initial-vaccination-rate'] = np.random.randint(0, 60)
                params['base-mortality-rate'] = np.random.uniform(0.01, 0.05)
                params['simulation-days'] = 365
                params['outbreak-scenario'] = f'"{scenario_name}"'
                
                # Set parameters
                for param_name, param_value in params.items():
                    netlogo.command(f'set {param_name} {param_value}')
                
                # Run simulation
                print(f"  Simulation {simulation_count}/{NUM_SIMULATIONS} - ", end='')
                start_time = time.time()
                
                netlogo.command('setup')
                
                # Run for specified days
                for day in range(365):
                    netlogo.command('go')
                    
                    # Check if simulation ended early
                    if netlogo.report('not any? turtles with [disease-state = "I" or disease-state = "E"]'):
                        break
                
                elapsed = time.time() - start_time
                
                # Get final metrics
                peak_infections = netlogo.report('peak-infections')
                total_deceased = netlogo.report('num-deceased')
                
                print(f"Peak: {peak_infections}, Deaths: {total_deceased}, Time: {elapsed:.1f}s")

                #san Netlogo world stat to file 
                output_file = os.path.join(OUTPUT_DIR, f"outbreak_sim_{scenario_name}_{simulation_count}.csv")
                netlogo_path = output_file.replace("\\", "/")  # Ensure correct path format
                netlogo.command(f'export-world "{netlogo_path}"')

                
                # Export data (NetLogo model has built-in export function)
                # Data will be saved automatically by the model
        
        print(f"\n{'='*60}")
        print(f"✓ Completed {simulation_count} simulations successfully!")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"\n✗ Error during simulation: {str(e)}")
        raise
    
    finally:
        # Close NetLogo
        netlogo.kill_workspace()
        print("NetLogo connection closed.")

def consolidate_data():
    """Consolidate all CSV files into a single dataset"""
    
    print("\nConsolidating simulation data...")
    
    all_files = list(Path(OUTPUT_DIR).glob("outbreak_sim_*.csv"))
    
    if not all_files:
        # Look in current directory if not in OUTPUT_DIR
        all_files = list(Path(".").glob("outbreak_sim_*.csv"))
    
    if not all_files:
        print("⚠ No simulation CSV files found!")
        return None
    
    print(f"Found {len(all_files)} simulation files")
    
    dfs = []
    for file_path in all_files:
        try:
            df = pd.read_csv(file_path)
            # Extract scenario from filename
            scenario = file_path.stem.split('_')[2]
            df['scenario'] = scenario
            df['simulation_id'] = file_path.stem
            dfs.append(df)
        except Exception as e:
            print(f"⚠ Error reading {file_path}: {e}")
    
    if dfs:
        combined_df = pd.concat(dfs, ignore_index=True)
        output_path = Path(OUTPUT_DIR) / "combined_outbreak_data.csv"
        combined_df.to_csv(output_path, index=False)
        
        print(f"✓ Consolidated data saved to: {output_path}")
        print(f"  Total rows: {len(combined_df):,}")
        print(f"  Columns: {list(combined_df.columns)}")
        
        return combined_df
    
    return None

if __name__ == "__main__":
    # Check if pyNetLogo is installed
    try:
        import pynetlogo
    except ImportError:
        print("ERROR: pyNetLogo not installed!")
        print("Install with: pip install pynetlogo")
        print("\nAlternatively, run NetLogo simulations manually using BehaviorSpace")
        exit(1)
    
    # Run simulations
    run_simulations()
    
    # Consolidate results
    df = consolidate_data()
    
    if df is not None:
        print("\nSample of generated data:")
        print(df.head(10))
        print("\nData summary:")
        print(df.describe())
