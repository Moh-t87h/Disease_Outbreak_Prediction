"""
Deep Learning Models for Disease Outbreak Prediction
Implements LSTM, GRU, Bi-LSTM, and Attention-based architectures
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import json

# Configuration
DATA_DIR = "processed_data"
MODEL_DIR = "models"
RESULTS_DIR = "results"

class OutbreakPredictor:
    """Deep learning model for outbreak forecasting"""
    
    def __init__(self, model_type='lstm', config=None):
        self.model_type = model_type
        self.config = config or {}
        self.model = None
        self.history = None
        self.scalers = None
        
    def load_data(self):
        """Load preprocessed data"""
        print("\nLoading preprocessed data...")
        
        X_train = np.load(f'{DATA_DIR}/X_train.npy')
        X_val = np.load(f'{DATA_DIR}/X_val.npy')
        X_test = np.load(f'{DATA_DIR}/X_test.npy')
        y_train = np.load(f'{DATA_DIR}/y_train.npy')
        y_val = np.load(f'{DATA_DIR}/y_val.npy')
        y_test = np.load(f'{DATA_DIR}/y_test.npy')
        
        self.scalers = joblib.load(f'{DATA_DIR}/scalers.pkl')
        
        # Load configuration
        config_df = pd.read_csv(f'{DATA_DIR}/config.csv', index_col=0)
        self.sequence_length = int(config_df.loc['sequence_length', '0'])
        self.forecast_horizon = int(config_df.loc['forecast_horizon', '0'])
        self.n_features = int(config_df.loc['n_features', '0'])
        
        print(f"✓ Loaded data:")
        print(f"  Train: {X_train.shape}")
        print(f"  Val:   {X_val.shape}")
        print(f"  Test:  {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def build_lstm_model(self, units=[128, 64], dropout=0.2):
        """Build LSTM model"""
        print(f"\nBuilding LSTM model with {units} units...")
        
        model = models.Sequential([
            layers.Input(shape=(self.sequence_length, self.n_features)),
            
            # First LSTM layer
            layers.LSTM(units[0], return_sequences=True if len(units) > 1 else False),
            layers.Dropout(dropout),
            
            # Additional LSTM layers
            *[layer for i in range(1, len(units)) for layer in [
                layers.LSTM(units[i], return_sequences=i < len(units) - 1),
                layers.Dropout(dropout)
            ]],
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout),
            layers.Dense(32, activation='relu'),
            
            # Output layer
            layers.Dense(self.forecast_horizon, activation='linear')
        ])
        
        return model
    
    def build_gru_model(self, units=[128, 64], dropout=0.2):
        """Build GRU model"""
        print(f"\nBuilding GRU model with {units} units...")
        
        model = models.Sequential([
            layers.Input(shape=(self.sequence_length, self.n_features)),
            
            # First GRU layer
            layers.GRU(units[0], return_sequences=True if len(units) > 1 else False),
            layers.Dropout(dropout),
            
            # Additional GRU layers
            *[layer for i in range(1, len(units)) for layer in [
                layers.GRU(units[i], return_sequences=i < len(units) - 1),
                layers.Dropout(dropout)
            ]],
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout),
            layers.Dense(32, activation='relu'),
            
            # Output layer
            layers.Dense(self.forecast_horizon, activation='linear')
        ])
        
        return model
    
    def build_bidirectional_lstm_model(self, units=[128, 64], dropout=0.2):
        """Build Bidirectional LSTM model"""
        print(f"\nBuilding Bidirectional LSTM model with {units} units...")
        
        model = models.Sequential([
            layers.Input(shape=(self.sequence_length, self.n_features)),
            
            # Bidirectional LSTM layers
            layers.Bidirectional(layers.LSTM(units[0], return_sequences=True if len(units) > 1 else False)),
            layers.Dropout(dropout),
            
            *[layer for i in range(1, len(units)) for layer in [
                layers.Bidirectional(layers.LSTM(units[i], return_sequences=i < len(units) - 1)),
                layers.Dropout(dropout)
            ]],
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout),
            layers.Dense(32, activation='relu'),
            
            # Output layer
            layers.Dense(self.forecast_horizon, activation='linear')
        ])
        
        return model
    
    def build_attention_lstm_model(self, units=[128, 64], dropout=0.2):
        """Build LSTM model with attention mechanism"""
        print(f"\nBuilding Attention LSTM model with {units} units...")
        
        # Input
        inputs = layers.Input(shape=(self.sequence_length, self.n_features))
        
        # LSTM layers
        x = inputs
        for i, unit in enumerate(units):
            x = layers.LSTM(unit, return_sequences=True)(x)
            x = layers.Dropout(dropout)(x)
        
        # Attention layer
        attention = layers.Dense(1, activation='tanh')(x)
        attention = layers.Flatten()(attention)
        attention = layers.Activation('softmax')(attention)
        attention = layers.RepeatVector(units[-1])(attention)
        attention = layers.Permute([2, 1])(attention)
        
        # Apply attention
        x = layers.Multiply()([x, attention])
        x = layers.Lambda(lambda xin: tf.reduce_sum(xin, axis=1))(x)
        
        # Dense layers
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(32, activation='relu')(x)
        
        # Output
        outputs = layers.Dense(self.forecast_horizon, activation='linear')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        
        return model
    
    def build_model(self):
        """Build model based on specified type"""
        
        if self.model_type == 'lstm':
            self.model = self.build_lstm_model(**self.config)
        elif self.model_type == 'gru':
            self.model = self.build_gru_model(**self.config)
        elif self.model_type == 'bilstm':
            self.model = self.build_bidirectional_lstm_model(**self.config)
        elif self.model_type == 'attention_lstm':
            self.model = self.build_attention_lstm_model(**self.config)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mse', tf.keras.metrics.RootMeanSquaredError(name='rmse')]
        )
        
        print(f"\n✓ Model compiled")
        print(f"  Total parameters: {self.model.count_params():,}")
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the model"""
        
        print(f"\nTraining {self.model_type.upper()} model...")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        
        # Create directories
        Path(MODEL_DIR).mkdir(exist_ok=True)
        Path(RESULTS_DIR).mkdir(exist_ok=True)
        
        # Callbacks
        model_checkpoint = callbacks.ModelCheckpoint(
            f'{MODEL_DIR}/{self.model_type}_best.keras',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[model_checkpoint, early_stopping, reduce_lr],
            verbose=1
        )
        
        print(f"\n✓ Training complete!")
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test set"""
        
        print(f"\nEvaluating {self.model_type.upper()} model on test set...")
        
        # Predictions
        y_pred = self.model.predict(X_test, verbose=0)
        
        # Inverse transform to original scale
        y_test_original = self.scalers['target'].inverse_transform(y_test)
        y_pred_original = self.scalers['target'].inverse_transform(y_pred)
        
        # Calculate metrics
        mae = np.mean(np.abs(y_test_original - y_pred_original))
        mse = np.mean((y_test_original - y_pred_original) ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((y_test_original - y_pred_original) / (y_test_original + 1e-8))) * 100
        
        # R-squared
        ss_res = np.sum((y_test_original - y_pred_original) ** 2)
        ss_tot = np.sum((y_test_original - np.mean(y_test_original)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        metrics = {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'r2': float(r2)
        }
        
        print(f"\n✓ Test Set Metrics:")
        print(f"  MAE:  {mae:.2f} cases")
        print(f"  RMSE: {rmse:.2f} cases")
        print(f"  MAPE: {mape:.2f}%")
        print(f"  R²:   {r2:.4f}")
        
        # Save metrics
        with open(f'{RESULTS_DIR}/{self.model_type}_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics, y_pred_original, y_test_original
    
    def plot_training_history(self):
        """Plot training history"""
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].set_title(f'{self.model_type.upper()} - Training History: Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # MAE
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title(f'{self.model_type.upper()} - Training History: MAE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{RESULTS_DIR}/{self.model_type}_training_history.png', dpi=300, bbox_inches='tight')
        print(f"✓ Training history plot saved")
        plt.close()
    
    def plot_predictions(self, y_pred, y_true, n_samples=5):
        """Plot prediction examples"""
        
        fig, axes = plt.subplots(n_samples, 1, figsize=(12, 3*n_samples))
        
        for i in range(n_samples):
            idx = np.random.randint(0, len(y_pred))
            
            ax = axes[i] if n_samples > 1 else axes
            
            days = np.arange(1, len(y_pred[idx]) + 1)
            ax.plot(days, y_true[idx], 'o-', label='True', linewidth=2, markersize=6)
            ax.plot(days, y_pred[idx], 's-', label='Predicted', linewidth=2, markersize=6)
            ax.fill_between(days, y_true[idx], y_pred[idx], alpha=0.2)
            
            ax.set_xlabel('Forecast Day')
            ax.set_ylabel('Infected Cases')
            ax.set_title(f'Prediction Example {i+1}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{RESULTS_DIR}/{self.model_type}_predictions.png', dpi=300, bbox_inches='tight')
        print(f"✓ Prediction examples plot saved")
        plt.close()

def train_all_models():
    """Train all model architectures and compare"""
    
    print("\n" + "="*60)
    print("TRAINING ALL MODEL ARCHITECTURES")
    print("="*60)
    
    model_configs = {
        'lstm': {'units': [128, 64], 'dropout': 0.2},
        'gru': {'units': [128, 64], 'dropout': 0.2},
        'bilstm': {'units': [64, 32], 'dropout': 0.3},
        'attention_lstm': {'units': [128, 64], 'dropout': 0.2}
    }
    
    results = {}
    
    for model_type, config in model_configs.items():
        print(f"\n{'─'*60}")
        print(f"Training: {model_type.upper()}")
        print(f"{'─'*60}")
        
        # Initialize predictor
        predictor = OutbreakPredictor(model_type=model_type, config=config)
        
        # Load data
        X_train, X_val, X_test, y_train, y_val, y_test = predictor.load_data()
        
        # Build model
        predictor.build_model()
        
        # Train
        predictor.train(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)
        
        # Evaluate
        metrics, y_pred, y_true = predictor.evaluate(X_test, y_test)
        
        # Visualize
        predictor.plot_training_history()
        predictor.plot_predictions(y_pred, y_true, n_samples=5)
        
        results[model_type] = metrics
    
    # Compare models
    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}\n")
    
    comparison_df = pd.DataFrame(results).T
    print(comparison_df.to_string())
    
    comparison_df.to_csv(f'{RESULTS_DIR}/model_comparison.csv')
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    comparison_df[['mae', 'rmse']].plot(kind='bar', ax=ax)
    ax.set_xlabel('Model')
    ax.set_ylabel('Error (cases)')
    ax.set_title('Model Performance Comparison')
    ax.legend(['MAE', 'RMSE'])
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ All models trained and evaluated!")
    print(f"✓ Results saved to {RESULTS_DIR}/")

if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Train all models
    train_all_models()
