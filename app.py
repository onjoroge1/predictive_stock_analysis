"""
Production Stock Prediction Dashboard with Real Models
Shows live forecasts, honest metrics, and trustworthy predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional

# Import our production modules
from src.prediction_service import get_prediction_service
from src.snapshot import MetricsTracker
from src.paths import p_decisions
from src.health import health as check_health
from src.load_fundamentals import load_fundamentals, get_recent_fundamentals
import pathlib

# Page config
st.set_page_config(
    page_title="🚀 Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.metric-card {
    background: white;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}

.bullish { border-left-color: #2ca02c; }
.bearish { border-left-color: #d62728; }
.neutral { border-left-color: #ff7f0e; }

.forecast-card {
    background: linear-gradient(145deg, #f8f9fa, #e9ecef);
    border-radius: 1rem;
    padding: 1.5rem;
    border: 1px solid #dee2e6;
    margin: 0.5rem 0;
}

.confidence-high { color: #28a745; font-weight: bold; }
.confidence-med { color: #ffc107; font-weight: bold; }
.confidence-low { color: #dc3545; font-weight: bold; }

.regime-badge {
    display: inline-block;
    padding: 0.25rem 0.5rem;
    border-radius: 1rem;
    font-size: 0.75rem;
    font-weight: bold;
    text-transform: uppercase;
}

.regime-high { background: #dc3545; color: white; }
.regime-med { background: #ffc107; color: black; }
.regime-low { background: #28a745; color: white; }
</style>
""", unsafe_allow_html=True)

# Initialize services
@st.cache_resource
def init_services():
    """Initialize prediction service and metrics tracker."""
    try:
        pred_service = get_prediction_service()
        metrics_tracker = MetricsTracker()
        return pred_service, metrics_tracker
    except Exception as e:
        st.error(f"Failed to initialize services: {e}")
        import traceback
        st.code(traceback.format_exc())
        raise e

try:
    pred_service, metrics_tracker = init_services()
except Exception as e:
    st.error("Critical error during service initialization")
    st.stop()

def load_decision_bundle(asof: str, symbol: str):
    """Load DecisionBundle JSON with proper error handling."""
    try:
        bundle_path = p_decisions() / f"{asof}_{symbol}.json"
        if not bundle_path.exists():
            return None, "no_decision"
        bundle_data = json.loads(bundle_path.read_text())
        return bundle_data, "ok"
    except Exception as e:
        logging.error(f"Failed to load bundle for {symbol}: {e}")
        return None, f"json_error:{e}"

def render_decision_bundle_card(bundle: Dict, symbol: str) -> None:
    """Render prediction card from DecisionBundle with degraded mode handling."""
    if not bundle:
        st.error("No prediction data available")
        return
        
    h10 = bundle["horizons"]["10"]
    decision = bundle["decision"]
    regime = bundle["regime"]
    
    # Check if we have confidence bands
    has_bands = h10.get("p10_ret") is not None and h10.get("p90_ret") is not None
    
    with st.container():
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.subheader(f"{symbol} — ${bundle['price_close']:.2f}")
            st.caption(f"Vol: {regime['vol'].upper()} | Trend: {regime['trend'].upper()}")
            
        with col2:
            if h10.get("p_up"):
                st.metric("Up Probability", f"{h10['p_up']:.1%}")
                
        with col3:
            st.metric("Decision", f"{decision['decision']} ({decision['size']:.1f}x)")
            
        # Show degraded mode warning
        if not has_bands:
            st.warning("⚠️ Degraded Mode: Uncertainty bands unavailable — showing median path only")
            
        # Show health status
        health_10 = bundle["health"]["10"]
        if health_10.get("coverage"):
            coverage = health_10["coverage"]
            if coverage >= 0.75:
                st.success(f"✅ Model Health: Coverage {coverage:.1%}")
            else:
                st.warning(f"⚠️ Model Health: Coverage {coverage:.1%} (below target)")
                
def create_price_chart_from_bundle(bundle: Dict, symbol: str):
    """Create price chart from DecisionBundle data."""
    if not bundle:
        st.warning("No bundle data for chart")
        return
        
    # Use simple price display for now since we don't have historical data in bundle
    current_price = bundle["price_close"]
    h10 = bundle["horizons"]["10"]
    
    # Create basic forecast visualization
    fig = go.Figure()
    
    # Current price point
    fig.add_trace(go.Scatter(
        x=[0], y=[current_price],
        mode='markers',
        marker=dict(size=10, color='blue'),
        name='Current Price'
    ))
    
    # Prediction at 10d horizon
    pred_price = current_price * (1 + h10["pred_ret"])
    fig.add_trace(go.Scatter(
        x=[10], y=[pred_price],
        mode='markers',
        marker=dict(size=8, color='green'),
        name='10d Prediction'
    ))
    
    # Add uncertainty bands if available
    if h10.get("p10_ret") and h10.get("p90_ret"):
        p10_price = current_price * (1 + h10["p10_ret"])
        p90_price = current_price * (1 + h10["p90_ret"])
        
        fig.add_trace(go.Scatter(
            x=[10, 10], y=[p10_price, p90_price],
            mode='lines',
            line=dict(color='lightgray', width=8),
            name='80% Confidence Band'
        ))
    
    fig.update_layout(
        title=f"{symbol} Price Forecast",
        xaxis_title="Days Ahead",
        yaxis_title="Price ($)",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

def create_forecast_card(symbol: str, prediction_data: Dict) -> None:
    """Create a live forecast card for a symbol."""
    
    if not prediction_data:
        st.error(f"❌ No prediction data available for {symbol}")
        st.info("Prediction service returned None - check model loading and data availability")
        return
        
    if 'predictions' not in prediction_data:
        st.error(f"❌ No predictions in data for {symbol}")
        st.error(f"Available keys: {list(prediction_data.keys())}")
        return
    
    current_price = prediction_data['current_price']
    predictions = prediction_data['predictions']
    baselines = prediction_data.get('baselines', {})
    regime = predictions.get('regime', {})
    
    # Header with symbol and price
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.markdown(f"### {symbol}")
        st.markdown(f"**${current_price:.2f}**")
    
    with col2:
        # Regime badge
        vol_level = regime.get('vol', 'med')
        trend = regime.get('trend', 'neutral')
        regime_color = {'low': 'regime-low', 'med': 'regime-med', 'high': 'regime-high'}.get(vol_level, 'regime-med')
        st.markdown(f'<span class="regime-badge {regime_color}">Vol: {vol_level}</span>', unsafe_allow_html=True)
        st.markdown(f"**Trend:** {trend.upper()}")
    
    with col3:
        # Data freshness
        freshness = prediction_data.get('data_freshness', 'unknown')
        timestamp = prediction_data.get('timestamp', '')
        st.markdown(f"**Data:** {freshness}")
        if timestamp:
            ts = pd.to_datetime(timestamp)
            st.markdown(f"*{ts.strftime('%m/%d %H:%M')}*")
    
    st.markdown("---")
    
    # Enhanced AI Trading Decision Display
    trading_decision = prediction_data.get('trading_decision', {})
    llm_data = trading_decision.get('context', {}).get('llm', {})
    
    # Load Decision Bundle results
    asof_date = prediction_data.get('timestamp', pd.Timestamp.now().strftime('%Y-%m-%d'))[:10]
    decision_bundle, bundle_status = load_decision_bundle(asof_date, symbol)
    policy_decision = decision_bundle.get('decision', {}) if decision_bundle else {}
    
    st.markdown("### 🤖 AI Trading Decision")
    
    # Show Policy Decision prominently at top
    policy_decision_value = trading_decision.get('decision', {}).get('decision', 'NO-TRADE')
    if policy_decision_value:
        decision_emoji = {'LONG': '🟢', 'SHORT': '🔴', 'NO-TRADE': '⚪'}.get(policy_decision_value, '⚪')
        decision_color = {'LONG': '#28a745', 'SHORT': '#dc3545', 'NO-TRADE': '#6c757d'}.get(policy_decision_value, '#6c757d')
        
        st.markdown(f"""
        <div style="background: linear-gradient(90deg, {decision_color}22, {decision_color}11); padding: 15px; border-radius: 10px; border-left: 5px solid {decision_color}; margin-bottom: 20px;">
            <h3 style="margin: 0; color: {decision_color};">
                {decision_emoji} <strong>POLICY DECISION: {policy_decision_value}</strong>
            </h3>
        </div>
        """, unsafe_allow_html=True)
    
    # Check if we have enhanced format (ai_trade.v1) or need to fallback
    if llm_data.get('schema') == 'ai_trade.v1' or (llm_data.get('action') and llm_data.get('entry_price')):
        # Enhanced Professional Format Display
        action = llm_data.get('action', 'PASS')
        entry_price = llm_data.get('entry_price', 0.0)
        stop_loss = llm_data.get('stop_loss')
        take_profit = llm_data.get('take_profit')
        confidence = llm_data.get('confidence', 0.0)
        uncertainty = llm_data.get('uncertainty', 'HIGH')
        risk_reward = llm_data.get('risk_reward')
        rationales = llm_data.get('rationales', [])
        
        # Calculate percentages for display (handle both BUY and SELL)
        if action == 'SELL':
            stop_pct = ((stop_loss - entry_price) / entry_price * 100) if stop_loss and entry_price > 0 else 0
            target_pct = ((entry_price - take_profit) / entry_price * 100) if take_profit and entry_price > 0 else 0
        else:  # BUY or PASS
            stop_pct = ((entry_price - stop_loss) / entry_price * 100) if stop_loss and entry_price > 0 else 0
            target_pct = ((take_profit - entry_price) / entry_price * 100) if take_profit and entry_price > 0 else 0
        
        # Action header with color coding
        action_color = {
            'BUY': '🟢',
            'SELL': '🔴', 
            'PASS': '⚪'
        }.get(action, '⚪')
        
        st.markdown(f"""
        <div style="background: linear-gradient(90deg, #f8f9fa, #e9ecef); padding: 20px; border-radius: 10px; border-left: 4px solid {'#28a745' if action=='BUY' else '#dc3545' if action=='SELL' else '#6c757d'};">
            <h4 style="margin: 0; color: #343a40;">
                {action_color} <strong>{action} {symbol}</strong>
            </h4>
        </div>
        """, unsafe_allow_html=True)
        
        # Trading details in columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if entry_price > 0:
                st.metric("**Entry Price**", f"${entry_price:.2f}", help="Last close price")
            if stop_loss:
                st.metric("**Stop-Loss**", f"${stop_loss:.2f} ({stop_pct:+.1f}%)")
                
        with col2:
            if take_profit:
                st.metric("**Target**", f"${take_profit:.2f} (+{target_pct:.1f}%)")
            st.metric("**Horizon**", "10 days", help="Swing trade timeframe")
                
        with col3:
            confidence_color = "🟢" if confidence >= 0.7 else "🟡" if confidence >= 0.4 else "🔴"
            st.metric("**Confidence**", f"{confidence:.0%} (ML+LLM)", help="Model calibrated + LLM adjusted")
            
            uncertainty_emoji = {"LOW": "🟢", "MED": "🟡", "HIGH": "🔴"}.get(uncertainty, "🟡")
            st.metric("**Uncertainty**", f"{uncertainty_emoji} {uncertainty}")
            
        # Show Decision Bundle Results if available
        if policy_decision:
            st.markdown("---")
            st.markdown("**📊 Policy Decision Results:**")
            
            dcol1, dcol2, dcol3, dcol4 = st.columns(4)
            
            with dcol1:
                policy_action = policy_decision.get('decision', 'NO-TRADE')
                action_emoji = {"LONG": "🟢", "SHORT": "🔴", "NO-TRADE": "⚪"}.get(policy_action, "⚪")
                st.metric("**Policy Action**", f"{action_emoji} {policy_action}")
                
            with dcol2:
                position_size = policy_decision.get('size', 0.0)
                st.metric("**Position Size**", f"{position_size:.2f}")
                
            with dcol3:
                stop_pct = policy_decision.get('stop_pct', 0.0) * 100
                st.metric("**Stop Loss**", f"{stop_pct:.2f}%")
                
            with dcol4:
                tp_pct = policy_decision.get('tp_pct', 0.0) * 100
                st.metric("**Take Profit**", f"{tp_pct:.2f}%")
                
            # Show enhanced reason and final score
            reason = policy_decision.get('reason', 'N/A')
            final_score = policy_decision.get('final_score')
            
            rcol1, rcol2 = st.columns(2)
            with rcol1:
                if final_score is not None:
                    st.metric("**Final Score**", f"{final_score:.3f}")
            with rcol2:
                st.metric("**Decision Reason**", reason)
        
        # Risk/Reward ratio if available
        if risk_reward and risk_reward > 0:
            st.markdown(f"**Risk:Reward Ratio:** {risk_reward:.1f}:1")
            
        # Enhanced rationale with emojis and categories
        if rationales:
            st.markdown("**Rationale:**")
            for i, rationale in enumerate(rationales[:4], 1):
                # Add category emojis based on content
                if any(word in rationale.lower() for word in ['model', 'prediction', 'probability']):
                    emoji = "📊"
                elif any(word in rationale.lower() for word in ['news', 'headline', 'analyst']):
                    emoji = "📰"
                elif any(word in rationale.lower() for word in ['fundamental', 'pe', 'earnings', 'sector']):
                    emoji = "💼"
                elif any(word in rationale.lower() for word in ['stop', 'risk', 'volatility']):
                    emoji = "🛡️"
                else:
                    emoji = "•"
                    
                st.markdown(f"{emoji} {rationale}")
                
    else:
        # Fallback to simpler display for old format
        decision = trading_decision.get('decision', {})
        
        # Handle both dict and str decision formats
        if isinstance(decision, str):
            decision_dir = decision
        else:
            decision_dir = decision.get('decision', 'PASS') if isinstance(decision, dict) else 'PASS'
            
        col1, col2, col3 = st.columns(3)
        
        with col1:
            decision_color = {
                'LONG': 'success',
                'SHORT': 'error', 
                'PASS': 'secondary'
            }.get(decision_dir, 'secondary')
            
            st.markdown(f"**Action:** :{decision_color}[{decision_dir}]")
            
        with col2:
            llm_conf = llm_data.get('confidence', 0.0)
            st.metric("LLM Confidence", f"{llm_conf:.1%}")
            
        with col3:
            st.metric("Status", "Basic Mode", help="Using fallback display")
            
        # Show Decision Bundle Results in fallback mode too
        if policy_decision:
            st.markdown("---")
            st.markdown("**📊 Policy Decision Results:**")
            
            dcol1, dcol2, dcol3 = st.columns(3)
            
            with dcol1:
                policy_action = policy_decision.get('decision', 'NO-TRADE')
                action_emoji = {"LONG": "🟢", "SHORT": "🔴", "NO-TRADE": "⚪"}.get(policy_action, "⚪")
                st.metric("**Policy Action**", f"{action_emoji} {policy_action}")
                position_size = policy_decision.get('size', 0.0)
                st.metric("**Position Size**", f"{position_size:.2f}")
                
            with dcol2:
                stop_pct = policy_decision.get('stop_pct', 0.0) * 100
                tp_pct = policy_decision.get('tp_pct', 0.0) * 100
                st.metric("**Stop Loss**", f"{stop_pct:.2f}%")
                st.metric("**Take Profit**", f"{tp_pct:.2f}%")
                
            with dcol3:
                reason = policy_decision.get('reason', 'N/A')
                final_score = policy_decision.get('final_score')
                st.metric("**Decision Reason**", reason)
                if final_score is not None:
                    st.metric("**Final Score**", f"{final_score:.3f}")
    
    st.markdown("---")
    
    # Show fundamental data independently (moved outside decision conditional)
    fundamentals = get_recent_fundamentals(symbol)
    if fundamentals and any(v != "N/A" for v in fundamentals.values()):
        with st.expander("📊 Company Fundamentals"):
            fund_cols = st.columns(3)
            
            with fund_cols[0]:
                pe = fundamentals.get('pe_ratio', 'N/A')
                market_cap = fundamentals.get('market_cap', 'N/A')
                if pe != 'N/A':
                    st.metric("P/E Ratio", f"{float(pe):.1f}" if pe != 'None' else 'N/A')
                if market_cap != 'N/A' and market_cap != 'None':
                    # Convert to billions for readability
                    try:
                        mc_val = float(market_cap)
                        if mc_val > 1e9:
                            st.metric("Market Cap", f"${mc_val/1e9:.1f}B")
                        else:
                            st.metric("Market Cap", f"${mc_val/1e6:.0f}M")
                    except:
                        st.metric("Market Cap", market_cap)
            
            with fund_cols[1]:
                div_yield = fundamentals.get('dividend_yield', 'N/A')
                profit_margin = fundamentals.get('profit_margin', 'N/A')
                if div_yield != 'N/A' and div_yield != 'None':
                    st.metric("Dividend Yield", f"{float(div_yield)*100:.2f}%" if div_yield != '0' else '0%')
                if profit_margin != 'N/A' and profit_margin != 'None':
                    st.metric("Profit Margin", f"{float(profit_margin)*100:.1f}%")
            
            with fund_cols[2]:
                sector = fundamentals.get('sector', 'N/A')
                beta = fundamentals.get('beta', 'N/A')
                if sector != 'N/A':
                    st.write(f"**Sector:** {sector}")
                if beta != 'N/A' and beta != 'None':
                    st.metric("Beta", f"{float(beta):.2f}")
                    
    st.markdown("---")
    
    # Baseline Comparisons
    if baselines:
        st.markdown("### 📊 Model vs Baseline Performance")
        
        baseline_cols = st.columns(3)
        
        with baseline_cols[0]:
            flat_mae = baselines.get('mae_flat_h10', 0.0)
            # Ensure metrics_data is never None
            metrics_data = {}
            if prediction_data:
                metrics_data = prediction_data.get('metrics') or {}
            model_mae = metrics_data.get('mae_h10', 0.0)
            
            if model_mae > 0 and flat_mae > 0:
                improvement = (flat_mae - model_mae) / flat_mae * 100
                color = "🟢" if improvement > 0 else "🔴"
                st.metric("vs Flat Baseline", f"{improvement:+.1f}%", help="Model improvement over flat prediction")
        
        with baseline_cols[1]:
            slope_mae = baselines.get('mae_slope_h10', 0.0)
            if model_mae > 0 and slope_mae > 0:
                improvement = (slope_mae - model_mae) / slope_mae * 100
                color = "🟢" if improvement > 0 else "🔴"
                st.metric("vs Trend Baseline", f"{improvement:+.1f}%", help="Model improvement over trend following")
                
        with baseline_cols[2]:
            band_width = predictions.get('band_width_norm_h10', 1.0)
            if band_width <= 1.25:
                uncertainty_status = "🟢 Low"
            elif band_width <= 2.0:
                uncertainty_status = "🟡 Medium"  
            else:
                uncertainty_status = "🔴 High"
            st.metric("Uncertainty", uncertainty_status, help="Model prediction uncertainty level")
        
        st.markdown("---")
    
    # Prediction cards for each horizon
    horizons = ['h5', 'h10', 'h20']
    horizon_names = ['5d (1w)', '10d (2w)', '20d (1m)']
    
    cols = st.columns(3)
    
    for i, (horizon, name) in enumerate(zip(horizons, horizon_names)):
        if horizon not in predictions:
            continue
            
        pred = predictions[horizon]
        if not pred:
            continue
            
        with cols[i]:
            # Determine prediction signal
            prob_up = pred.get('probability_up', 0.5)
            confidence = pred.get('confidence', 0.0)
            expected_return = pred.get('expected_return', 0.0)
            
            # Signal classification
            if prob_up >= 0.62 and confidence >= 0.24:  # High confidence bullish
                signal = "📈 STRONG UP"
                signal_class = "bullish"
            elif prob_up >= 0.55:
                signal = "📈 UP"  
                signal_class = "bullish"
            elif prob_up <= 0.38 and confidence >= 0.24:  # High confidence bearish
                signal = "📉 STRONG DOWN"
                signal_class = "bearish"
            elif prob_up <= 0.45:
                signal = "📉 DOWN"
                signal_class = "bearish"
            else:
                signal = "➡️ NEUTRAL"
                signal_class = "neutral"
            
            # Confidence styling
            if confidence >= 0.4:
                conf_class = "confidence-high"
            elif confidence >= 0.2:
                conf_class = "confidence-med" 
            else:
                conf_class = "confidence-low"
            
            # Card content
            st.markdown(f"""
            <div class="forecast-card {signal_class}">
                <h4>{name}</h4>
                <div style="font-size: 1.2rem; margin: 0.5rem 0;">
                    {signal}
                </div>
                <div>
                    <strong>P(Up):</strong> {prob_up:.1%}<br>
                    <strong>Expected Δ:</strong> {expected_return:.1%}<br>
                    <span class="{conf_class}">Confidence: {confidence:.1%}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Baseline comparison
            baseline_h = baselines.get(horizon, {})
            if baseline_h:
                flat_ret = baseline_h.get('flat_return', 0.0)
                slope_ret = baseline_h.get('slope_return', 0.0)
                
                st.markdown(f"""
                <small>
                **Baselines:**<br>
                Flat: {flat_ret:.1%} | Slope: {slope_ret:.1%}
                </small>
                """, unsafe_allow_html=True)

def create_price_chart(symbol: str, prediction_data: Dict) -> None:
    """Create price chart with predictions and uncertainty bands."""
    
    # Load recent price data
    import sys
    import os
    src_path = os.path.join(os.path.dirname(__file__), 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    from data_ingest import load_cached_data
    
    interval = prediction_data.get('interval', '1day')
    df = load_cached_data(symbol, interval)
    
    if df is None or df.empty:
        st.warning(f"No price data available for {symbol}")
        return
    
    # Use last 60 bars for chart
    df_chart = df.tail(60).copy()
    current_price = prediction_data['current_price']
    predictions = prediction_data.get('predictions', {})
    
    # Create plotly chart
    fig = go.Figure()
    
    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=df_chart.index,
        open=df_chart['open'],
        high=df_chart['high'], 
        low=df_chart['low'],
        close=df_chart['close'],
        name='Price',
        increasing_line_color='green',
        decreasing_line_color='red'
    ))
    
    # Add predictions
    if predictions:
        current_time = df_chart.index[-1]
        
        # Prediction points and bands
        for horizon in ['h5', 'h10', 'h20']:
            if horizon not in predictions:
                continue
                
            pred = predictions[horizon]
            if not pred:
                continue
                
            days_ahead = pred.get('horizon_days', 10)
            future_time = current_time + pd.Timedelta(days=days_ahead)
            
            # Prediction bands (p10, p50, p90)
            p10 = pred.get('band_p10', current_price)
            p50 = pred.get('band_p50', current_price)
            p90 = pred.get('band_p90', current_price)
            
            # Add uncertainty band
            fig.add_trace(go.Scatter(
                x=[current_time, future_time, future_time, current_time, current_time],
                y=[current_price, p90, p10, current_price, current_price],
                fill='toself',
                fillcolor=f'rgba(31, 119, 180, {0.1})',
                line=dict(color='rgba(31, 119, 180, 0)'),
                name=f'{horizon} Band',
                showlegend=False
            ))
            
            # Add median prediction
            fig.add_trace(go.Scatter(
                x=[current_time, future_time],
                y=[current_price, p50],
                mode='lines+markers',
                line=dict(dash='dash'),
                name=f'{horizon} Pred',
                marker=dict(size=8)
            ))
    
    fig.update_layout(
        title=f"{symbol} Price with Predictions",
        xaxis_title="Date", 
        yaxis_title="Price ($)",
        height=500,
        xaxis_rangeslider_visible=False
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_metrics_summary(symbol: str) -> None:
    """Show rolling metrics summary."""
    
    try:
        metrics = metrics_tracker.compute_metrics(symbol, '1day', lookback_bars=250)
        
        if not metrics or 'horizons' not in metrics:
            st.info("No metrics history available yet")
            return
            
        st.markdown("### 📊 Performance Metrics (250-day rolling)")
        
        cols = st.columns(3)
        
        for i, horizon in enumerate(['h5', 'h10', 'h20']):
            if horizon not in metrics['horizons']:
                continue
                
            h_metrics = metrics['horizons'][horizon]
            
            with cols[i]:
                st.markdown(f"**{horizon.upper()}**")
                
                # Available metrics
                valid_samples = h_metrics.get('valid_samples', 0)
                mean_conf = h_metrics.get('mean_confidence', 0)
                mean_prob = h_metrics.get('mean_probability', 0.5)
                
                st.metric("Predictions", valid_samples)
                st.metric("Avg Confidence", f"{mean_conf:.1%}" if not np.isnan(mean_conf) else "N/A")
                st.metric("Avg P(Up)", f"{mean_prob:.1%}" if not np.isnan(mean_prob) else "N/A")
    
    except Exception as e:
        st.error(f"Error loading metrics: {e}")

def main():
    """Main dashboard application."""
    
    st.title("🚀 Stock Prediction Dashboard")
    st.markdown("**Real predictions from trained ML models with honest evaluation**")
    
    # Sidebar
    with st.sidebar:
        st.markdown("## Configuration")
        
        # Health check
        health = pred_service.health_check()
        if health['status'] == 'healthy':
            st.success(f"✅ Service Healthy")
            st.info(f"Models loaded: {health['loaded_symbols']}")
        else:
            st.error("❌ Service Unhealthy")
        
        # Symbol selection
        available_symbols = pred_service.get_available_symbols()
        
        if not available_symbols:
            st.error("No trained models available! Please run training first.")
            st.stop()
            
        selected_symbol = st.selectbox(
            "Select Symbol",
            available_symbols,
            index=0 if available_symbols else None
        )
        
        # Refresh controls
        st.markdown("## Data Controls")
        
        auto_refresh = st.checkbox("Auto-refresh (30s)", value=False)
        
        if st.button("🔄 Refresh Predictions", type="primary"):
            st.rerun()
            
        fresh_data = st.checkbox("Fetch fresh data", value=False, 
                               help="Check to fetch latest data from API (slower)")
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📊 Live Forecasts", "📈 Backtest", "🏥 Health"])
    
    with tab1:
        if not selected_symbol:
            st.warning("No symbol selected")
            st.stop()
            
        # Get live predictions
        with st.spinner(f"Generating predictions for {selected_symbol}..."):
            try:
                prediction_data = pred_service.get_live_predictions(selected_symbol, fresh_data=fresh_data)
                
                if prediction_data is None:
                    st.error(f"❌ No prediction data returned for {selected_symbol}")
                    st.info("This could be due to:")
                    st.info("• Missing trained models for this symbol")
                    st.info("• Insufficient market data")
                    st.info("• Feature generation errors")
                    st.info("• API connection issues")
                    
                    # Try to get more detailed error info
                    health_check = pred_service.health_check()
                    st.json(health_check)
                    st.stop()
                    
            except Exception as e:
                st.error(f"❌ Error generating predictions for {selected_symbol}")
                st.error(f"Error details: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
                st.stop()
                
        # Debug info
        if st.checkbox("Show debug info", key="debug_info"):
            st.write(f"Prediction data type: {type(prediction_data)}")
            if prediction_data:
                st.write(f"Keys in prediction data: {list(prediction_data.keys())}")
            else:
                st.write("Prediction data is None")
        
        # Live forecast card
        st.markdown("## 🎯 Live Forecast")
        create_forecast_card(selected_symbol, prediction_data)
        
        # Price chart with predictions
        st.markdown("## 📈 Price Chart with Predictions")
        create_price_chart(selected_symbol, prediction_data)
        
        # Metrics summary
        show_metrics_summary(selected_symbol)
        
        # Raw data (expandable)
        with st.expander("🔍 Raw Prediction Data"):
            st.json(prediction_data)
    
    with tab2:
        st.markdown("## 📈 Backtest Results")
        st.info("Backtesting functionality coming soon...")
        
        # Placeholder for backtest metrics
        if selected_symbol:
            st.markdown(f"### {selected_symbol} Historical Performance")
            
            # Placeholder metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Sharpe Ratio", "1.23", "0.15")
            with col2:
                st.metric("Max Drawdown", "-8.5%", "2.1%")  
            with col3:
                st.metric("Win Rate", "58.3%", "3.2%")
            with col4:
                st.metric("Avg Return", "12.7%", "1.8%")
    
    with tab3:
        st.markdown("## 🏥 System Health")
        
        # Overall health metrics
        health_data = check_health()
        service_status = health_data.get("service", "unknown")
        
        # Status banner
        if service_status == "healthy":
            st.success("🟢 All systems operational")
        elif service_status == "operational":
            st.warning("🟡 Service operational with some issues")
        else:
            st.error("🔴 System degraded")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Decision Bundle Status")
            symbols_status = health_data.get("symbols", {})
            
            for symbol, status_info in symbols_status.items():
                status = status_info.get("status", "unknown")
                if status == "ok":
                    st.success(f"✅ {symbol}: Healthy")
                    if "coverage" in status_info:
                        st.caption(f"Coverage: {status_info['coverage']:.1%}")
                elif status == "degraded":
                    st.warning(f"⚠️ {symbol}: {status_info.get('reason', 'Degraded')}")
                elif status == "missing":
                    st.error(f"❌ {symbol}: No decision bundle")
                else:
                    st.error(f"🚨 {symbol}: {status_info.get('msg', 'Error')}")
        
        with col2:
            st.markdown("### Prediction Service")
            pred_health = pred_service.health_check()
            
            if pred_health.get("status") == "healthy":
                st.success("✅ Models loaded successfully")
                st.write(f"Models: {pred_health.get('models_loaded', 0)}")
            else:
                st.error("❌ Service issues detected")
            
            st.markdown("### Available Symbols")
            for symbol in available_symbols:
                models = pred_service.models.get(symbol, {})
                if models:
                    st.write(f"**{symbol}:** LightGBM + Calibration")
                    
        # Raw health data (expandable)
        with st.expander("🔍 Raw Health Data"):
            st.json(health_data)
    
    # Auto-refresh functionality
    if auto_refresh:
        time.sleep(30)
        st.rerun()

if __name__ == "__main__":
    main()