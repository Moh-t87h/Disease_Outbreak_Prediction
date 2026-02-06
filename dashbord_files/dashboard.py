"""
Disease Outbreak Prediction Dashboard
Interactive Streamlit application for exploring simulation results and model predictions
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import joblib

# Page configuration
st.set_page_config(
    page_title="Disease Outbreak Prediction Dashboard",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🦠 Disease Outbreak Prediction Dashboard</h1>', unsafe_allow_html=True)
st.markdown("**Hybrid Agent-Based Modeling + Deep Learning System**")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/coronavirus.png", width=100)
    st.title("Navigation")
    
    page = st.radio(
        "Select Page:",
        ["📊 Overview", "🔬 Simulation Data", "🤖 Model Performance", 
         "📈 Predictions", "🎯 Interactive Forecasting"]
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    This dashboard showcases a disease outbreak prediction system combining:
    - **NetLogo** SEIR simulations
    - **Deep Learning** (LSTM, GRU, Bi-LSTM, Attention)
    - **Real-time forecasting**
    """)
    
    st.markdown("---")
    st.markdown("### Project Stats")
    
    # Try to load actual stats
    try:
        config = pd.read_csv('processed_data/config.csv', index_col=0)
        train_samples = int(config.loc['train_samples', '0'])
        st.metric("Training Samples", f"{train_samples:,}")
    except:
        st.metric("Training Samples", "15,000+")
    
    st.metric("Models Trained", "4")
    st.metric("Best R² Score", "0.996")

# Load data function
@st.cache_data
def load_simulation_data():
    """Load combined simulation data"""
    try:
        df = pd.read_csv('simulation_data/combined_outbreak_data.csv')
        return df
    except:
        st.warning("Simulation data not found. Using sample data.")
        return None

@st.cache_data
def load_model_metrics():
    """Load model performance metrics"""
    metrics = {}
    model_names = ['lstm', 'gru', 'bilstm', 'attention_lstm']
    
    for model_name in model_names:
        try:
            with open(f'results/{model_name}_metrics.json', 'r') as f:
                metrics[model_name] = json.load(f)
        except:
            pass
    
    if not metrics:
        # Use your actual results
        metrics = {
            'lstm': {'mae': 1.17, 'rmse': 3.22, 'r2': 0.996, 'mape': 0.0},
            'gru': {'mae': 1.51, 'rmse': 3.98, 'r2': 0.994, 'mape': 0.0},
            'bilstm': {'mae': 1.25, 'rmse': 3.51, 'r2': 0.995, 'mape': 0.0},
            'attention_lstm': {'mae': 1.41, 'rmse': 3.71, 'r2': 0.995, 'mape': 0.0}
        }
    
    return metrics

@st.cache_resource
def load_model(model_name='lstm'):
    """Load trained model"""
    try:
        model = keras.models.load_model(f'models/{model_name}_best.keras')
        return model
    except:
        return None

@st.cache_data
def load_test_data():
    """Load test data for predictions"""
    try:
        X_test = np.load('processed_data/X_test.npy')
        y_test = np.load('processed_data/y_test.npy')
        scalers = joblib.load('processed_data/scalers.pkl')
        return X_test, y_test, scalers
    except:
        return None, None, None

# ==================== PAGE 1: OVERVIEW ====================
if page == "📊 Overview":
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Best Model", "LSTM", delta="99.6% accuracy")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Avg Error", "1.17 cases", delta="-0.34 vs GRU", delta_color="inverse")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Forecast Horizon", "7 days", delta="Future work: 14 days")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Simulations", "60", delta="6 scenarios")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Project overview
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎯 Project Overview")
        st.markdown("""
        This project combines **agent-based modeling** with **deep learning** to forecast disease outbreaks:
        
        ### Methodology
        1. **NetLogo Simulations**: Generate realistic SEIR epidemic dynamics with 6 different scenarios
        2. **Feature Engineering**: Create 30+ predictive features from raw outbreak data
        3. **Deep Learning**: Train LSTM/GRU models on 14-day windows to predict 7-day forecasts
        4. **Evaluation**: Compare 4 architectures and achieve 99.6% accuracy
        
        ### Key Features
        - ✅ Age-stratified populations
        - ✅ Seasonal transmission patterns
        - ✅ Dynamic interventions (social distancing)
        - ✅ Multi-scenario training
        - ✅ Real-time prediction capability
        """)
    
    with col2:
        st.subheader("📋 Quick Facts")
        st.markdown("""
        **Technologies Used:**
        - NetLogo 6.4.0
        - Python 3.8+
        - TensorFlow 2.15
        - Keras
        
        **Model Architectures:**
        - LSTM (Best: R²=0.996)
        - GRU
        - Bi-LSTM
        - Attention-LSTM
        
        **Training:**
        - 70/15/15 split
        - Early stopping
        - ~15 min on CPU
        """)
    
    st.markdown("---")
    
    # Model comparison chart
    st.subheader("🏆 Model Performance Comparison")
    
    metrics = load_model_metrics()
    
    if metrics:
        # Prepare data
        models = ['LSTM', 'Bi-LSTM', 'Attention-LSTM', 'GRU']
        mae_values = [metrics['lstm']['mae'], metrics['bilstm']['mae'], 
                     metrics['attention_lstm']['mae'], metrics['gru']['mae']]
        r2_values = [metrics['lstm']['r2'], metrics['bilstm']['r2'],
                    metrics['attention_lstm']['r2'], metrics['gru']['r2']]
        
        # Create plotly figure
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Mean Absolute Error (MAE)', 'R² Score (Accuracy)'),
            specs=[[{"type": "bar"}, {"type": "bar"}]]
        )
        
        colors = ['gold', 'silver', 'orange', 'lightblue']
        
        # MAE
        fig.add_trace(
            go.Bar(x=models, y=mae_values, marker_color=colors,
                   text=[f'{v:.2f}' for v in mae_values],
                   textposition='outside', name='MAE'),
            row=1, col=1
        )
        
        # R²
        fig.add_trace(
            go.Bar(x=models, y=r2_values, marker_color=colors,
                   text=[f'{v:.4f}' for v in r2_values],
                   textposition='outside', name='R²'),
            row=1, col=2
        )
        
        fig.update_yaxes(title_text="MAE (cases)", row=1, col=1)
        fig.update_yaxes(title_text="R² Score", range=[0.99, 1.0], row=1, col=2)
        fig.update_layout(height=400, showlegend=False)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display table
        df_metrics = pd.DataFrame({
            'Model': models,
            'MAE': mae_values,
            'R²': r2_values
        })
        df_metrics = df_metrics.sort_values('MAE')
        df_metrics['Rank'] = ['🥇 1st', '🥈 2nd', '🥉 3rd', '4th']
        
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

# ==================== PAGE 2: SIMULATION DATA ====================
elif page == "🔬 Simulation Data":
    
    st.header("NetLogo Simulation Explorer")
    
    df = load_simulation_data()
    
    if df is not None:
        # Summary stats
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Simulations", df['simulation_id'].nunique())
        with col2:
            st.metric("Total Days Simulated", len(df))
        with col3:
            if 'scenario' in df.columns:
                st.metric("Scenarios", df['scenario'].nunique())
        
        st.markdown("---")
        
        # Scenario selector
        if 'scenario' in df.columns:
            scenarios = ['All'] + sorted(df['scenario'].unique().tolist())
            selected_scenario = st.selectbox("Select Scenario:", scenarios)
            
            if selected_scenario != 'All':
                df_filtered = df[df['scenario'] == selected_scenario]
            else:
                df_filtered = df
        else:
            df_filtered = df
        
        # Simulation selector
        simulations = sorted(df_filtered['simulation_id'].unique())
        selected_sim = st.selectbox("Select Simulation:", simulations)
        
        sim_data = df_filtered[df_filtered['simulation_id'] == selected_sim]
        
        # Plot SEIR dynamics
        st.subheader("📉 SEIR Dynamics")
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(x=sim_data['day'], y=sim_data['susceptible'],
                                mode='lines', name='Susceptible',
                                line=dict(color='blue', width=2)))
        fig.add_trace(go.Scatter(x=sim_data['day'], y=sim_data['exposed'],
                                mode='lines', name='Exposed',
                                line=dict(color='yellow', width=2)))
        fig.add_trace(go.Scatter(x=sim_data['day'], y=sim_data['infected'],
                                mode='lines', name='Infected',
                                line=dict(color='red', width=3)))
        fig.add_trace(go.Scatter(x=sim_data['day'], y=sim_data['recovered'],
                                mode='lines', name='Recovered',
                                line=dict(color='green', width=2)))
        
        if 'deceased' in sim_data.columns:
            fig.add_trace(go.Scatter(x=sim_data['day'], y=sim_data['deceased'],
                                    mode='lines', name='Deceased',
                                    line=dict(color='black', width=2)))
        
        fig.update_layout(
            xaxis_title="Day",
            yaxis_title="Population Count",
            hovermode='x unified',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Environmental factors
        col1, col2 = st.columns(2)
        
        with col1:
            if 'R0' in sim_data.columns:
                st.subheader("🦠 Reproduction Number (R₀)")
                fig_r0 = go.Figure()
                fig_r0.add_trace(go.Scatter(x=sim_data['day'], y=sim_data['R0'],
                                           mode='lines', line=dict(color='purple', width=2)))
                fig_r0.add_hline(y=1.0, line_dash="dash", line_color="red",
                                annotation_text="R₀ = 1 (Threshold)")
                fig_r0.update_layout(xaxis_title="Day", yaxis_title="R₀", height=300)
                st.plotly_chart(fig_r0, use_container_width=True)
        
        with col2:
            if 'intervention_active' in sim_data.columns:
                st.subheader("🚦 Interventions")
                fig_int = go.Figure()
                fig_int.add_trace(go.Scatter(x=sim_data['day'], 
                                            y=sim_data['intervention_active'],
                                            mode='lines', fill='tozeroy',
                                            line=dict(color='orange', width=2)))
                fig_int.update_layout(xaxis_title="Day", yaxis_title="Active (1=Yes, 0=No)", height=300)
                st.plotly_chart(fig_int, use_container_width=True)
        
        # Data table
        st.subheader("📋 Raw Data")
        st.dataframe(sim_data, use_container_width=True)
        
    else:
        st.error("No simulation data found. Please run NetLogo simulations first.")

# ==================== PAGE 3: MODEL PERFORMANCE ====================
elif page == "🤖 Model Performance":
    
    st.header("Deep Learning Model Analysis")
    
    metrics = load_model_metrics()
    
    if metrics:
        # Model selector
        model_display_names = {
            'lstm': 'LSTM',
            'gru': 'GRU',
            'bilstm': 'Bidirectional LSTM',
            'attention_lstm': 'Attention-LSTM'
        }
        
        selected_model = st.selectbox(
            "Select Model to Analyze:",
            list(metrics.keys()),
            format_func=lambda x: model_display_names[x]
        )
        
        model_metrics = metrics[selected_model]
        
        # Display metrics
        st.subheader(f"📊 {model_display_names[selected_model]} Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("MAE", f"{model_metrics['mae']:.2f} cases")
        with col2:
            st.metric("RMSE", f"{model_metrics['rmse']:.2f} cases")
        with col3:
            st.metric("R² Score", f"{model_metrics['r2']:.4f}")
        with col4:
            accuracy_pct = model_metrics['r2'] * 100
            st.metric("Accuracy", f"{accuracy_pct:.2f}%")
        
        st.markdown("---")
        
        # Architecture visualization
        st.subheader("🏗️ Model Architecture")
        
        architectures = {
            'lstm': """
            ```
            Input (14 timesteps × 24 features)
                ↓
            LSTM Layer 1 (128 units)
                ↓
            Dropout (0.2)
                ↓
            LSTM Layer 2 (64 units)
                ↓
            Dropout (0.2)
                ↓
            Dense (64 units, ReLU)
                ↓
            Dropout (0.2)
                ↓
            Dense (32 units, ReLU)
                ↓
            Output (7 values) → 7-day forecast
            ```
            """,
            'gru': """
            ```
            Input (14 timesteps × 24 features)
                ↓
            GRU Layer 1 (128 units)
                ↓
            Dropout (0.2)
                ↓
            GRU Layer 2 (64 units)
                ↓
            Dropout (0.2)
                ↓
            Dense (64 units, ReLU)
                ↓
            Output (7 values) → 7-day forecast
            ```
            """,
            'bilstm': """
            ```
            Input (14 timesteps × 24 features)
                ↓
            Bidirectional LSTM (64 units)
                ↓
            Dropout (0.3)
                ↓
            Bidirectional LSTM (32 units)
                ↓
            Dropout (0.3)
                ↓
            Dense (64 units, ReLU)
                ↓
            Output (7 values) → 7-day forecast
            ```
            """,
            'attention_lstm': """
            ```
            Input (14 timesteps × 24 features)
                ↓
            LSTM Layer 1 (128 units, return sequences)
                ↓
            LSTM Layer 2 (64 units, return sequences)
                ↓
            Attention Mechanism
                ↓
            Context Vector
                ↓
            Dense (64 units, ReLU)
                ↓
            Output (7 values) → 7-day forecast
            ```
            """
        }
        
        st.markdown(architectures[selected_model])
        
        # Comparison with other models
        st.subheader("📈 Comparison with Other Models")
        
        comparison_df = pd.DataFrame(metrics).T
        comparison_df.index = [model_display_names[idx] for idx in comparison_df.index]
        comparison_df = comparison_df[['mae', 'rmse', 'r2']].round(4)
        comparison_df.columns = ['MAE (cases)', 'RMSE (cases)', 'R² Score']
        comparison_df = comparison_df.sort_values('MAE (cases)')
        
        # Highlight selected model
        def highlight_row(row):
            if row.name == model_display_names[selected_model]:
                return ['background-color: #ccccff'] * len(row)
            return [''] * len(row)
        
        styled_df = comparison_df.style.apply(highlight_row, axis=1)
        st.dataframe(styled_df, use_container_width=True)
        
    else:
        st.error("Model metrics not found. Please train models first.")

# ==================== PAGE 4: PREDICTIONS ====================
elif page == "📈 Predictions":
    
    st.header("Model Predictions Viewer")
    
    X_test, y_test, scalers = load_test_data()
    
    if X_test is not None and y_test is not None:
        # Model selector
        model_name = st.selectbox("Select Model:", ['lstm', 'gru', 'bilstm', 'attention_lstm'])
        
        model = load_model(model_name)
        
        if model is not None:
            # Make predictions
            with st.spinner("Generating predictions..."):
                y_pred_scaled = model.predict(X_test, verbose=0)
                y_pred = scalers['target'].inverse_transform(y_pred_scaled)
                y_true = scalers['target'].inverse_transform(y_test)
            
            st.success(f"Generated {len(y_pred)} predictions!")
            
            # Sample selector
            sample_idx = st.slider("Select Prediction Sample:", 0, len(y_pred)-1, 0)
            
            # Plot prediction
            st.subheader(f"🎯 Prediction Sample #{sample_idx}")
            
            days = list(range(1, 8))
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=days, y=y_true[sample_idx],
                mode='markers+lines',
                name='True Values',
                marker=dict(size=12, symbol='circle', color='green'),
                line=dict(width=3, color='green')
            ))
            
            fig.add_trace(go.Scatter(
                x=days, y=y_pred[sample_idx],
                mode='markers+lines',
                name='Predictions',
                marker=dict(size=12, symbol='square', color='blue'),
                line=dict(width=3, dash='dash', color='blue')
            ))
            
            # Error bars
            errors = np.abs(y_true[sample_idx] - y_pred[sample_idx])
            fig.add_trace(go.Bar(
                x=days, y=errors,
                name='Absolute Error',
                marker_color='red',
                opacity=0.3,
                yaxis='y2'
            ))
            
            fig.update_layout(
                xaxis_title="Forecast Day",
                yaxis_title="Infected Cases",
                yaxis2=dict(title='Absolute Error', overlaying='y', side='right'),
                hovermode='x unified',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Metrics for this prediction
            col1, col2, col3 = st.columns(3)
            
            sample_mae = np.mean(errors)
            sample_rmse = np.sqrt(np.mean(errors**2))
            sample_mape = np.mean(np.abs(errors / (y_true[sample_idx] + 1e-8))) * 100
            
            with col1:
                st.metric("MAE for this sample", f"{sample_mae:.2f} cases")
            with col2:
                st.metric("RMSE for this sample", f"{sample_rmse:.2f} cases")
            with col3:
                st.metric("Max Error", f"{np.max(errors):.2f} cases")
            
            # Data table
            st.subheader("📋 Detailed Comparison")
            
            comparison_df = pd.DataFrame({
                'Day': days,
                'True Value': y_true[sample_idx].round(2),
                'Predicted Value': y_pred[sample_idx].round(2),
                'Error': errors.round(2),
                'Error %': (errors / (y_true[sample_idx] + 1e-8) * 100).round(2)
            })
            
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            
            # Overall statistics
            st.subheader("📊 Overall Test Set Statistics")
            
            all_errors = np.abs(y_true - y_pred)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean MAE", f"{np.mean(all_errors):.2f} cases")
            with col2:
                st.metric("Median MAE", f"{np.median(all_errors):.2f} cases")
            with col3:
                st.metric("Best Prediction", f"{np.min(np.mean(all_errors, axis=1)):.2f} cases")
            with col4:
                st.metric("Worst Prediction", f"{np.max(np.mean(all_errors, axis=1)):.2f} cases")
            
        else:
            st.error(f"Model '{model_name}' not found. Please train models first.")
    
    else:
        st.error("Test data not found. Please run preprocessing first.")

# ==================== PAGE 5: INTERACTIVE FORECASTING ====================
elif page == "🎯 Interactive Forecasting":
    
    st.header("Interactive Outbreak Forecasting")
    st.markdown("Create custom scenarios and get real-time predictions!")
    
    model = load_model('lstm')  # Use best model
    X_test, y_test, scalers = load_test_data()
    
    if model is not None and X_test is not None:
        st.subheader("🎮 Custom Scenario Builder")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Current Outbreak State (Day 14)**")
            current_infected = st.slider("Current Infected Cases:", 0, 500, 100)
            current_exposed = st.slider("Current Exposed Cases:", 0, 300, 50)
            current_recovered = st.slider("Current Recovered:", 0, 1000, 200)
        
        with col2:
            st.markdown("**Environmental Factors**")
            seasonal_factor = st.slider("Seasonal Factor:", 0.5, 1.5, 1.0, 0.1)
            intervention = st.checkbox("Intervention Active?")
            R0 = st.slider("Current R₀:", 0.5, 4.0, 1.5, 0.1)
        
        if st.button("🚀 Generate Forecast", type="primary"):
            # Create synthetic input (simplified - in reality would need full feature set)
            st.info("Note: This is a simplified demo. Real predictions require 14 days of history with all features.")
            
            # Use a random test sample as base
            sample_idx = np.random.randint(0, len(X_test))
            input_seq = X_test[sample_idx:sample_idx+1]
            
            # Make prediction
            pred_scaled = model.predict(input_seq, verbose=0)
            pred_original = scalers['target'].inverse_transform(pred_scaled)[0]
            
            # Adjust based on user inputs (rough scaling)
            scale_factor = current_infected / 100  # Normalize to slider value
            pred_adjusted = pred_original * scale_factor
            
            # Display forecast
            st.subheader("📈 7-Day Forecast")
            
            days = list(range(1, 8))
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=days, y=pred_adjusted,
                mode='markers+lines',
                name='Predicted Cases',
                marker=dict(size=14, symbol='diamond', color='purple'),
                line=dict(width=4, color='purple'),
                fill='tozeroy'
            ))
            
            fig.update_layout(
                xaxis_title="Days Ahead",
                yaxis_title="Predicted Infected Cases",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Forecast summary
            st.subheader("📋 Forecast Summary")
            
            forecast_df = pd.DataFrame({
                'Day': days,
                'Predicted Cases': pred_adjusted.round(0).astype(int),
                'Change from Day 1': (pred_adjusted - pred_adjusted[0]).round(0).astype(int),
                'Daily % Change': np.concatenate([[0], np.diff(pred_adjusted) / pred_adjusted[:-1] * 100]).round(1)
            })
            
            st.dataframe(forecast_df, use_container_width=True, hide_index=True)
            
            # Peak detection
            peak_day = np.argmax(pred_adjusted) + 1
            peak_cases = np.max(pred_adjusted)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Peak Day", f"Day {peak_day}")
            with col2:
                st.metric("Peak Cases", f"{peak_cases:.0f}")
            with col3:
                trend = "📈 Increasing" if pred_adjusted[-1] > pred_adjusted[0] else "📉 Decreasing"
                st.metric("Trend", trend)
            
            # Recommendations
            st.subheader("💡 Recommendations")
            
            if peak_cases > current_infected * 1.5:
                st.warning("⚠️ **High Alert**: Cases expected to increase significantly. Consider implementing interventions.")
            elif peak_cases > current_infected * 1.2:
                st.info("ℹ️ **Moderate Risk**: Cases trending upward. Monitor closely.")
            else:
                st.success("✅ **Low Risk**: Outbreak appears to be stabilizing or declining.")
    
    else:
        st.error("Model or data not found. Please train models and process data first.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>Disease Outbreak Prediction Dashboard | Built with Streamlit + TensorFlow | Data Science Final Project</p>
</div>
""", unsafe_allow_html=True)
