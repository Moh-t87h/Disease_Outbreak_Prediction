"""
Data Preprocessing & Feature Engineering
Transforms NetLogo simulation data into ML-ready format
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

# Configuration
INPUT_FILE = "simulation_data/combined_outbreak_data.csv"
OUTPUT_DIR = "processed_data"
SEQUENCE_LENGTH = 14  # Use 14 days of history to predict next day
FORECAST_HORIZON = 7  # Predict 7 days ahead

class OutbreakDataPreprocessor:
    """Preprocesses outbreak simulation data for deep learning"""
    
    def __init__(self, sequence_length=14, forecast_horizon=7):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.scalers = {}
        
    def load_data(self, filepath):
        """Load simulation data"""
        print(f"\nLoading data from: {filepath}")
        df = pd.read_csv(filepath)
        print(f"✓ Loaded {len(df):,} rows across {df['simulation_id'].nunique()} simulations")
        return df
    
    def engineer_features(self, df):
        """Create additional features from raw data"""
        print("\nEngineering features...")
        
        # Sort by simulation and day
        df = df.sort_values(['simulation_id', 'day']).reset_index(drop=True)
        
        # Calculate derived features
        df['total_population'] = (df['susceptible'] + df['exposed'] + 
                                   df['infected'] + df['recovered'] + df['deceased'])
        
        # Infection rates and percentages
        df['infection_rate'] = df['infected'] / df['total_population']
        df['exposed_rate'] = df['exposed'] / df['total_population']
        df['mortality_rate'] = df['deceased'] / df['total_population']
        df['recovery_rate'] = df['recovered'] / df['total_population']
        
        # Daily changes (deltas)
        for col in ['infected', 'exposed', 'recovered', 'deceased']:
            df[f'delta_{col}'] = df.groupby('simulation_id')[col].diff().fillna(0)
        
        # Moving averages (3-day and 7-day)
        for window in [3, 7]:
            for col in ['infected', 'exposed']:
                df[f'{col}_ma{window}'] = (df.groupby('simulation_id')[col]
                                            .rolling(window, min_periods=1)
                                            .mean()
                                            .reset_index(0, drop=True))
        
        # Growth rates
        df['infection_growth'] = df.groupby('simulation_id')['infected'].pct_change().fillna(0)
        df['infection_growth'] = df['infection_growth'].replace([np.inf, -np.inf], 0)
        
        # Acceleration (second derivative)
        df['infection_acceleration'] = (df.groupby('simulation_id')['delta_infected']
                                         .diff().fillna(0))
        
        # Epidemic phase indicators
        df['is_growing'] = (df['delta_infected'] > 0).astype(int)
        df['is_peak_phase'] = ((df['infected'] > df['infected_ma7']) & 
                                (df['delta_infected'] > 0)).astype(int)
        
        # Time-based features
        df['day_of_week'] = df['day'] % 7
        df['week_of_year'] = df['day'] // 7
        df['month'] = (df['day'] // 30) % 12
        
        # Cyclical encoding of time features
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Lag features (previous days)
        for lag in [1, 3, 7, 14]:
            df[f'infected_lag{lag}'] = df.groupby('simulation_id')['infected'].shift(lag).fillna(0)
            df[f'exposed_lag{lag}'] = df.groupby('simulation_id')['exposed'].shift(lag).fillna(0)
        
        print(f"✓ Created {len(df.columns)} total features")
        
        return df
    
    def create_sequences(self, df):
        """Create time series sequences for LSTM/GRU models"""
        print(f"\nCreating sequences (length={self.sequence_length}, horizon={self.forecast_horizon})...")
        
        # Features to use as inputs
        feature_cols = [
            'infected', 'exposed', 'susceptible', 'recovered', 'deceased',
            'infection_rate', 'exposed_rate', 'R0',
            'delta_infected', 'delta_exposed',
            'infected_ma3', 'infected_ma7',
            'infection_growth', 'infection_acceleration',
            'seasonal_factor', 'mobility_factor', 'intervention_active',
            'is_growing', 'is_peak_phase',
            'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
            'infected_lag1', 'infected_lag3', 'infected_lag7',
        ]
        
        # Target: future infected counts
        target_col = 'infected'
        
        X_sequences = []
        y_sequences = []
        metadata = []
        
        # Group by simulation
        for sim_id, sim_df in df.groupby('simulation_id'):
            sim_df = sim_df.sort_values('day').reset_index(drop=True)
            
            # Ensure all feature columns exist
            available_features = [col for col in feature_cols if col in sim_df.columns]
            
            # Extract feature array
            features = sim_df[available_features].values
            targets = sim_df[target_col].values
            
            # Create sequences
            for i in range(len(features) - self.sequence_length - self.forecast_horizon + 1):
                # Input sequence
                X_seq = features[i:i + self.sequence_length]
                
                # Target: future values
                y_seq = targets[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon]
                
                X_sequences.append(X_seq)
                y_sequences.append(y_seq)
                
                # Store metadata
                metadata.append({
                    'simulation_id': sim_id,
                    'start_day': sim_df.loc[i, 'day'],
                    'scenario': sim_df.loc[i, 'scenario'] if 'scenario' in sim_df.columns else 'unknown'
                })
        
        X = np.array(X_sequences)
        y = np.array(y_sequences)
        
        print(f"✓ Created {len(X):,} sequences")
        print(f"  Input shape: {X.shape} (samples, time_steps, features)")
        print(f"  Target shape: {y.shape} (samples, forecast_horizon)")
        
        return X, y, pd.DataFrame(metadata), available_features
    
    def scale_data(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Scale features and targets"""
        print("\nScaling data...")
        
        # Reshape for scaling
        n_samples_train, n_timesteps, n_features = X_train.shape
        n_samples_val = X_val.shape[0]
        n_samples_test = X_test.shape[0]
        
        # Flatten for scaling
        X_train_flat = X_train.reshape(-1, n_features)
        X_val_flat = X_val.reshape(-1, n_features)
        X_test_flat = X_test.reshape(-1, n_features)
        
        # Fit scaler on training data
        self.scalers['features'] = StandardScaler()
        X_train_scaled = self.scalers['features'].fit_transform(X_train_flat)
        X_val_scaled = self.scalers['features'].transform(X_val_flat)
        X_test_scaled = self.scalers['features'].transform(X_test_flat)
        
        # Reshape back
        X_train_scaled = X_train_scaled.reshape(n_samples_train, n_timesteps, n_features)
        X_val_scaled = X_val_scaled.reshape(n_samples_val, n_timesteps, n_features)
        X_test_scaled = X_test_scaled.reshape(n_samples_test, n_timesteps, n_features)
        
        # Scale targets
        self.scalers['target'] = MinMaxScaler()
        y_train_scaled = self.scalers['target'].fit_transform(y_train)
        y_val_scaled = self.scalers['target'].transform(y_val)
        y_test_scaled = self.scalers['target'].transform(y_test)
        
        print(f"✓ Data scaled using StandardScaler (features) and MinMaxScaler (targets)")
        
        return X_train_scaled, X_val_scaled, X_test_scaled, y_train_scaled, y_val_scaled, y_test_scaled
    
    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test, 
                           train_meta, val_meta, test_meta, feature_names):
        """Save processed data and metadata"""
        
        Path(OUTPUT_DIR).mkdir(exist_ok=True)
        
        print(f"\nSaving processed data to {OUTPUT_DIR}/...")
        
        # Save arrays
        np.save(f'{OUTPUT_DIR}/X_train.npy', X_train)
        np.save(f'{OUTPUT_DIR}/X_val.npy', X_val)
        np.save(f'{OUTPUT_DIR}/X_test.npy', X_test)
        np.save(f'{OUTPUT_DIR}/y_train.npy', y_train)
        np.save(f'{OUTPUT_DIR}/y_val.npy', y_val)
        np.save(f'{OUTPUT_DIR}/y_test.npy', y_test)
        
        # Save metadata
        train_meta.to_csv(f'{OUTPUT_DIR}/train_metadata.csv', index=False)
        val_meta.to_csv(f'{OUTPUT_DIR}/val_metadata.csv', index=False)
        test_meta.to_csv(f'{OUTPUT_DIR}/test_metadata.csv', index=False)
        
        # Save feature names
        pd.DataFrame({'feature': feature_names}).to_csv(f'{OUTPUT_DIR}/feature_names.csv', index=False)
        
        # Save scalers
        joblib.dump(self.scalers, f'{OUTPUT_DIR}/scalers.pkl')
        
        # Save configuration
        config = {
            'sequence_length': self.sequence_length,
            'forecast_horizon': self.forecast_horizon,
            'n_features': len(feature_names),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test)
        }
        pd.Series(config).to_csv(f'{OUTPUT_DIR}/config.csv')
        
        print(f"✓ Saved all processed data and metadata")
        
        # Print summary
        print(f"\nData Split Summary:")
        print(f"  Training:   {len(X_train):,} sequences ({len(X_train)/(len(X_train)+len(X_val)+len(X_test))*100:.1f}%)")
        print(f"  Validation: {len(X_val):,} sequences ({len(X_val)/(len(X_train)+len(X_val)+len(X_test))*100:.1f}%)")
        print(f"  Test:       {len(X_test):,} sequences ({len(X_test)/(len(X_train)+len(X_val)+len(X_test))*100:.1f}%)")

def main():
    """Main preprocessing pipeline"""
    
    print("\n" + "="*60)
    print("OUTBREAK DATA PREPROCESSING PIPELINE")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = OutbreakDataPreprocessor(
        sequence_length=SEQUENCE_LENGTH,
        forecast_horizon=FORECAST_HORIZON
    )
    
    # Load data
    df = preprocessor.load_data(INPUT_FILE)
    
    # Engineer features
    df = preprocessor.engineer_features(df)
    
    # Create sequences
    X, y, metadata, feature_names = preprocessor.create_sequences(df)
    
    # Split data (70% train, 15% val, 15% test)
    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp, train_meta, temp_meta = train_test_split(
        X, y, metadata, test_size=0.3, random_state=42, shuffle=True
    )
    
    # Second split: split temp into 50% val, 50% test
    X_val, X_test, y_val, y_test, val_meta, test_meta = train_test_split(
        X_temp, y_temp, temp_meta, test_size=0.5, random_state=42, shuffle=True
    )
    
    # Scale data
    X_train_scaled, X_val_scaled, X_test_scaled, y_train_scaled, y_val_scaled, y_test_scaled = \
        preprocessor.scale_data(X_train, X_val, X_test, y_train, y_val, y_test)
    
    # Save processed data
    preprocessor.save_processed_data(
        X_train_scaled, X_val_scaled, X_test_scaled,
        y_train_scaled, y_val_scaled, y_test_scaled,
        train_meta, val_meta, test_meta,
        feature_names
    )
    
    print("\n" + "="*60)
    print("✓ PREPROCESSING COMPLETE!")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
