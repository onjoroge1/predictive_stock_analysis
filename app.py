import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os
import time
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional

# Import our modules
from src.utils import load_config, load_json, setup_logging
from src.data_ingest import sync_symbol, load_cached_data
from src.serve import PredictionServer
from src.backtest import run_backtest
from src.features import FeatureEngine

# Page config
st.set_page_config(
    page_title="Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Setup logging
@st.cache_resource
def setup_app_logging():
    return setup_logging(logging.INFO)

logger = setup_app_logging()

# Load configuration
@st.cache_resource
def load_app_config():
    return load_config()

config = load_app_config()

# Initialize session state
if 'prediction_server' not in st.session_state:
    st.session_state.prediction_server = None
if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = datetime.now()
if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = False

def load_latest_predictions(symbols: List[str]) -> Dict:
    """Load latest predictions from artifacts."""
    predictions = {}
    
    for symbol in symbols:
        forecast_path = f"artifacts/forecast_{symbol}.json"
        pred_data = load_json(forecast_path)
        if pred_data:
            predictions[symbol] = pred_data
    
    return predictions

def plot_price_with_predictions(df: pd.DataFrame, predictions: Dict, symbol: str):
    """Plot price chart with predictions and uncertainty bands."""
    
    if df.empty:
        st.warning(f"No data available for {symbol}")
        return
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxis=True,
        vertical_spacing=0.1,
        subplot_titles=[f'{symbol} Price with Predictions', 'Volume'],
        row_width=[0.7, 0.3]
    )
    
    # Price chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    # Volume
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df['volume'],
            name='Volume',
            marker_color='lightblue',
            opacity=0.7
        ),
        row=2, col=1
    )
    
    # Add predictions if available
    if predictions and symbol in predictions:
        pred_data = predictions[symbol]
        current_time = pd.to_datetime(pred_data['timestamp'])
        current_price = pred_data['current_price']
        
        # Plot prediction points for different horizons
        colors = ['red', 'orange', 'green']
        interval_minutes = 5  # Assuming 5-minute intervals
        
        for i, horizon in enumerate(pred_data['horizons']):
            horizon_key = f'{horizon}_bars'
            if horizon_key in pred_data['predictions']:
                pred_info = pred_data['predictions'][horizon_key]
                
                # Calculate time offset
                future_time = current_time + timedelta(minutes=horizon * interval_minutes)
                predicted_price = pred_info.get('predicted_price', current_price)
                
                # Add prediction point
                fig.add_trace(
                    go.Scatter(
                        x=[future_time],
                        y=[predicted_price],
                        mode='markers',
                        marker=dict(
                            color=colors[i % len(colors)],
                            size=10,
                            symbol='star'
                        ),
                        name=f'{horizon}-bar prediction',
                        showlegend=True
                    ),
                    row=1, col=1
                )
                
                # Add line from current price to prediction
                fig.add_trace(
                    go.Scatter(
                        x=[current_time, future_time],
                        y=[current_price, predicted_price],
                        mode='lines',
                        line=dict(
                            color=colors[i % len(colors)],
                            dash='dash',
                            width=2
                        ),
                        name=f'{horizon}-bar trend',
                        showlegend=False
                    ),
                    row=1, col=1
                )
    
    fig.update_layout(
        title=f'{symbol} - Live Predictions',
        xaxis_title='Time',
        yaxis_title='Price',
        height=600,
        showlegend=True
    )
    
    fig.update_xaxes(rangeslider_visible=False)
    
    st.plotly_chart(fig, use_container_width=True)

def display_prediction_metrics(predictions: Dict):
    """Display prediction metrics and probabilities."""
    
    if not predictions:
        st.warning("No predictions available")
        return
    
    cols = st.columns(len(predictions))
    
    for i, (symbol, pred_data) in enumerate(predictions.items()):
        with cols[i]:
            st.subheader(f"{symbol}")
            
            # Current price
            current_price = pred_data.get('current_price', 0)
            st.metric("Current Price", f"${current_price:.2f}")
            
            # Predictions for each horizon
            st.write("**Directional Probabilities:**")
            for horizon in pred_data.get('horizons', []):
                prob_key = f'{horizon}_bars_up'
                if prob_key in pred_data.get('probabilities', {}):
                    prob = pred_data['probabilities'][prob_key]
                    direction = "📈" if prob > 0.5 else "📉"
                    confidence = abs(prob - 0.5) * 2  # Convert to 0-1 scale
                    
                    st.write(f"{horizon}-bar: {direction} {prob:.1%} (conf: {confidence:.1%})")
            
            # Regime indicators
            regime = pred_data.get('regime', {})
            if regime:
                st.write("**Market Regime:**")
                st.write(f"Volatility: {regime.get('volatility', 'unknown')}")
                st.write(f"Trend: {regime.get('trend', 'unknown')}")
                if 'trend_r2' in regime:
                    st.write(f"Trend R²: {regime['trend_r2']:.3f}")

def display_feature_importance():
    """Display feature importance from models."""
    
    st.subheader("Feature Importance")
    
    # This is a placeholder - in practice, you'd load from saved models
    # For now, show common important features
    importance_data = {
        'Feature': [
            'return_5', 'rsi', 'macd', 'lr_slope_20', 'realized_vol_20',
            'bb_bandwidth', 'vwap_deviation', 'atr_pct', 'money_flow_sum_10'
        ],
        'Importance': [0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05]
    }
    
    df_importance = pd.DataFrame(importance_data)
    
    fig = px.bar(
        df_importance,
        x='Importance',
        y='Feature',
        orientation='h',
        title='Feature Importance (LightGBM)'
    )
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

def run_backtest_interface():
    """Interface for running backtests."""
    
    st.subheader("Backtesting")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        symbol = st.selectbox(
            "Select Symbol",
            options=['AAPL', 'MSFT', 'SPY', 'TSLA', 'GOOGL'],
            key="backtest_symbol"
        )
    
    with col2:
        interval = st.selectbox(
            "Interval",
            options=['5min', '15min', '1h'],
            key="backtest_interval"
        )
    
    with col3:
        if st.button("Run Backtest", type="primary"):
            with st.spinner(f"Running backtest for {symbol}..."):
                try:
                    # Load market data (SPY) for beta calculation
                    market_df = load_cached_data('SPY', interval) if symbol != 'SPY' else None
                    
                    # Run backtest
                    results_df, summary = run_backtest(symbol, config, market_df)
                    
                    if not results_df.empty:
                        st.success("Backtest completed!")
                        
                        # Display summary metrics
                        st.write("**Summary Metrics:**")
                        for horizon, metrics in summary.items():
                            st.write(f"**{horizon}:**")
                            cols = st.columns(4)
                            
                            with cols[0]:
                                if f'mae_mean' in metrics:
                                    st.metric("MAE", f"{metrics['mae_mean']:.4f}")
                            
                            with cols[1]:
                                if f'direction_accuracy_mean' in metrics:
                                    st.metric("Direction Acc", f"{metrics['direction_accuracy_mean']:.1%}")
                            
                            with cols[2]:
                                if f'classification_accuracy_mean' in metrics:
                                    st.metric("Class Acc", f"{metrics['classification_accuracy_mean']:.1%}")
                            
                            with cols[3]:
                                if f'auc_mean' in metrics:
                                    st.metric("AUC", f"{metrics['auc_mean']:.3f}")
                        
                        # Display detailed results
                        st.write("**Detailed Results:**")
                        st.dataframe(results_df)
                        
                    else:
                        st.error("Backtest failed - no results generated")
                        
                except Exception as e:
                    st.error(f"Backtest failed: {str(e)}")

def display_data_status():
    """Display data availability and freshness."""
    
    st.subheader("Data Status")
    
    symbols = os.getenv('SYMBOLS', 'AAPL,MSFT,SPY').split(',')
    interval = config['data']['interval']
    
    status_data = []
    
    for symbol in symbols:
        df = load_cached_data(symbol, interval)
        
        if df is not None and not df.empty:
            last_update = df.index[-1]
            rows = len(df)
            # Handle timezone-aware timestamps safely
            ts = pd.Timestamp(last_update)
            if ts.tzinfo is not None:
                last_update_naive = ts.tz_convert('UTC').tz_localize(None)
            else:
                last_update_naive = ts
            age_hours = (datetime.now() - last_update_naive).total_seconds() / 3600
            
            status = "🟢 Fresh" if age_hours < 1 else "🟡 Stale" if age_hours < 24 else "🔴 Old"
            
            status_data.append({
                'Symbol': symbol,
                'Last Update': pd.Timestamp(last_update).strftime('%Y-%m-%d %H:%M'),
                'Rows': rows,
                'Age (hours)': f"{age_hours:.1f}",
                'Status': status
            })
        else:
            status_data.append({
                'Symbol': symbol,
                'Last Update': 'N/A',
                'Rows': 0,
                'Age (hours)': 'N/A',
                'Status': '🔴 No Data'
            })
    
    st.dataframe(pd.DataFrame(status_data), use_container_width=True)

def main():
    """Main Streamlit app."""
    
    st.title("📈 Stock Prediction Dashboard")
    st.markdown("Real-time ML-powered stock predictions with uncertainty quantification")
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        # Auto-refresh toggle
        auto_refresh = st.checkbox("Auto Refresh (30s)", value=st.session_state.auto_refresh)
        st.session_state.auto_refresh = auto_refresh
        
        # Manual refresh button
        if st.button("🔄 Refresh Now"):
            st.session_state.last_refresh = datetime.now()
            st.rerun()
        
        # Time since last refresh
        time_since_refresh = (datetime.now() - st.session_state.last_refresh).total_seconds()
        st.caption(f"Last refresh: {time_since_refresh:.0f}s ago")
        
        st.divider()
        
        # Symbol selection
        available_symbols = os.getenv('SYMBOLS', 'AAPL,MSFT,SPY').split(',')
        selected_symbols = st.multiselect(
            "Select Symbols",
            options=available_symbols,
            default=available_symbols[:3]
        )
        
        st.divider()
        
        # Model status
        st.subheader("Model Status")
        
        if st.session_state.prediction_server is None:
            if st.button("Initialize Models", type="primary"):
                with st.spinner("Loading models..."):
                    try:
                        st.session_state.prediction_server = PredictionServer()
                        st.success("Models loaded successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to load models: {str(e)}")
        else:
            st.success("✅ Models loaded")
            
            if st.button("Generate Predictions"):
                with st.spinner("Generating predictions..."):
                    success_count = 0
                    for symbol in selected_symbols:
                        if st.session_state.prediction_server.run_once(symbol):
                            success_count += 1
                    
                    st.success(f"Generated predictions for {success_count}/{len(selected_symbols)} symbols")
                    st.rerun()
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Live Predictions", "🧪 Backtesting", "📈 Feature Analysis", "💾 Data Status"])
    
    with tab1:
        if selected_symbols:
            # Load latest predictions
            predictions = load_latest_predictions(selected_symbols)
            
            if predictions:
                # Display metrics overview
                display_prediction_metrics(predictions)
                
                st.divider()
                
                # Display charts for each symbol
                for symbol in selected_symbols:
                    if symbol in predictions:
                        st.subheader(f"{symbol} Analysis")
                        
                        # Load price data
                        df = load_cached_data(symbol, config['data']['interval'])
                        if df is not None:
                            # Show last 100 bars
                            recent_df = df.tail(100)
                            plot_price_with_predictions(recent_df, predictions, symbol)
                        
                        st.divider()
            else:
                st.info("No predictions available. Click 'Generate Predictions' in the sidebar to create new forecasts.")
        else:
            st.info("Please select symbols in the sidebar to view predictions.")
    
    with tab2:
        run_backtest_interface()
    
    with tab3:
        display_feature_importance()
        
        # Additional feature analysis could go here
        st.info("Feature analysis tools - correlation matrices, feature distributions, etc.")
    
    with tab4:
        display_data_status()
        
        # Data sync controls
        st.subheader("Data Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Sync All Data"):
                with st.spinner("Syncing data from Twelve Data API..."):
                    try:
                        api_key = os.getenv('TWELVE_DATA_API_KEY', 'demo')
                        success_count = 0
                        
                        for symbol in available_symbols:
                            df = sync_symbol(
                                symbol=symbol,
                                interval=config['data']['interval'],
                                lookback_days=config['data']['history_days'],
                                api_key=api_key,
                                tz=config['data']['tz']
                            )
                            
                            if not df.empty:
                                success_count += 1
                        
                        st.success(f"Synced data for {success_count}/{len(available_symbols)} symbols")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Data sync failed: {str(e)}")
        
        with col2:
            if st.button("Clear Cache"):
                # This would clear cached data files
                st.info("Cache clearing functionality would be implemented here")
    
    # Auto-refresh logic
    if st.session_state.auto_refresh:
        time.sleep(30)
        st.session_state.last_refresh = datetime.now()
        st.rerun()

if __name__ == "__main__":
    main()
