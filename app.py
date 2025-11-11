# src/app.py
import streamlit as st
import pandas as pd
import numpy as np
import pandas_ta as ta
import plotly.express as px
import yfinance as yf
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error

# --- App Configuration ---
st.set_page_config(
    page_title="Stockformer : Project Demo",
    layout="wide",
)

# --- Sidebar Navigation ---
st.sidebar.title("ML Project (25RK28)")
page = st.sidebar.radio(
    "Navigate",
    ["Project Overview", "Data Exploration", "Training Curves", "Model Results"]
)

# ============================================================
# --- PAGE 1: PROJECT OVERVIEW ---
# ============================================================
if page == "Project Overview":
    st.title("Transformer-Based Financial Time-Series Forecasting")
    st.header("Project Overview and Methodology")

    st.markdown("""
    Welcome to **Stockformer**, a Transformer-based system for financial time-series forecasting.  
    This dashboard presents the results and methodology of your ML project.

    ###  Project Highlights:
    - **Advanced Feature Engineering:** RSI, MACD, ATR, Volume SMA  
    - **Stockformer Model:** Transformer architecture tailored for financial time series  
    - **Sharpe Ratio Objective:** Optimizes for risk-adjusted returns  

    ###  Explore the Dashboard:
    - **Data Exploration:** visualize technical indicators and features  
    - **Training Curves:** inspect model learning progress  
    - **Model Results:** analyze backtested ROI and Sharpe performance  
    """)

# ============================================================
# --- PAGE 2: DATA EXPLORATION ---
# ============================================================
elif page == "Data Exploration":
    st.title("Data Exploration and Feature Engineering")
    st.sidebar.header("Data Controls")
    ticker = st.sidebar.text_input("Enter Stock Ticker", "ICICIBANK.NS")

    if st.sidebar.button("Load Data"):
        data = yf.download(ticker, period="730d", interval="1h")

        if data.empty:
            st.error("No data returned for ticker. Please check the symbol or try another interval.")
        else:
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = [col[0] for col in data.columns]

            st.subheader(f" Raw Data for {ticker}")
            st.dataframe(data.tail())

            # --- Price Chart ---
            fig_price = px.line(data, y="Close", title=f"{ticker} Closing Price")
            st.plotly_chart(fig_price, use_container_width=True)

            # --- Feature Engineering ---
            data["log_return"] = np.log(data["Close"] / data["Open"])
            data["RSI_14"] = ta.rsi(data["Close"], length=14)
            data["ATR_14"] = ta.atr(data["High"], data["Low"], data["Close"], length=14)
            data = data.dropna()

            st.subheader(" Engineered Features (RSI, ATR, Log Returns)")
            st.dataframe(data[["log_return", "RSI_14", "ATR_14"]].tail())

            fig_rsi = px.line(data, y="RSI_14", title=f"{ticker} 14-Hour RSI")
            st.plotly_chart(fig_rsi, use_container_width=True)

# ============================================================
# --- PAGE 3: TRAINING CURVES ---
# ============================================================
elif page == "Training Curves":
    st.title(" Model Training Curves (Stockformer)")
    st.markdown("""
    Visualizing **training** and **validation** loss for the Stockformer model.
    """)

    try:
        with open("reports/loss_history.json", "r") as f:
            history = json.load(f)

        df_stock = pd.DataFrame({
            "Epoch": range(1, len(history["stockformer"]["train"]) + 1),
            "Train Loss": history["stockformer"]["train"],
            "Val Loss": history["stockformer"]["val"]
        })

        st.subheader(" Training vs Validation Loss")
        fig_loss = px.line(
            df_stock.melt(id_vars=["Epoch"], value_vars=["Train Loss", "Val Loss"]),
            x="Epoch", y="value", color="variable",
            title="Training & Validation Loss Curves"
        )
        fig_loss.update_layout(yaxis_title="Loss", xaxis_title="Epoch")
        st.plotly_chart(fig_loss, use_container_width=True)

    except FileNotFoundError:
        st.error(" `loss_history.json` not found. Please run `python src/models/train.py` first.")
    except KeyError as e:
        st.error(f" Missing key in history file: {e}. Check training output structure.")

# ============================================================
# --- PAGE 4: MODEL RESULTS ---
# ============================================================
elif page == "Model Results":
    st.title("Model Results and Demonstration")
    st.markdown("""
    Compare model forecasts and backtested performance on the unseen test set.
    """)

    results_path = "reports/test_results.csv"

    try:
        df = pd.read_csv(results_path, index_col=0, parse_dates=True)
        st.success(f" Loaded model predictions from `{results_path}`")

        # ---------------------------------------------------
        #  Predicted vs Actual
        # ---------------------------------------------------
        st.subheader(" Predicted vs Actual Returns")
        fig_pred = px.line(
            df,
            x=df.index,
            y=["Actual", "Stockformer_Pred"],
            labels={"value": "Return"},
            title="Predicted vs Actual Returns (Test Set)"
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        # ---------------------------------------------------
        #  Stop-Loss / Take-Profit Setup
        # ---------------------------------------------------
        st.sidebar.subheader(" Trading Risk Controls")
        stop_loss = st.sidebar.number_input("Stop-Loss (%)", value=-1.5, step=0.5)
        take_profit = st.sidebar.number_input("Take-Profit (%)", value=3.0, step=0.5)
        stop_loss /= 100.0
        take_profit /= 100.0

        # Compute returns per step
        df["Strategy_Return"] = df["Actual"] * df["Stockformer_Pred"]

        # Apply stop-loss & take-profit clipping
        df["Strategy_Return_SL"] = df["Strategy_Return"].clip(lower=stop_loss, upper=take_profit)

        # Compute cumulative returns
        df["Stockformer_Strategy"] = (1 + df["Strategy_Return"]).cumprod()
        df["Stockformer_Strategy_SL"] = (1 + df["Strategy_Return_SL"]).cumprod()
        df["BuyHold"] = (1 + df["Actual"]).cumprod()

        # ---------------------------------------------------
        #  Cumulative ROI Comparison
        # ---------------------------------------------------
        st.subheader(" Cumulative ROI Comparison (with Stop-Loss)")
        fig_roi = px.line(
            df,
            x=df.index,
            y=["BuyHold", "Stockformer_Strategy", "Stockformer_Strategy_SL"],
            labels={"value": "Cumulative ROI"},
            title=f"Cumulative ROI vs Buy & Hold (Stop-Loss {stop_loss*100:.1f}% / Take-Profit {take_profit*100:.1f}%)"
        )
        st.plotly_chart(fig_roi, use_container_width=True)

        # ---------------------------------------------------
        #  Performance Metrics
        # ---------------------------------------------------
        def compute_metrics(returns):
            sharpe = returns.mean() / (returns.std() + 1e-9)
            roi = (1 + returns).cumprod().iloc[-1] - 1
            mse = mean_squared_error(df["Actual"], df["Stockformer_Pred"])
            mae = mean_absolute_error(df["Actual"], df["Stockformer_Pred"])
            return mse, mae, roi * 100, sharpe

        metrics = {
            "Stockformer (Raw)": compute_metrics(df["Strategy_Return"]),
            "Stockformer (With SL)": compute_metrics(df["Strategy_Return_SL"]),
        }

        metrics_df = pd.DataFrame(metrics, index=["MSE", "MAE", "ROI (%)", "Sharpe Ratio"])
        st.subheader(" Performance Metrics")
        st.table(metrics_df.style.format("{:.6f}"))

        # ---------------------------------------------------
        #  ROI vs Sharpe Trade-Off
        # ---------------------------------------------------
        scatter_df = pd.DataFrame({
            "Model": metrics_df.columns,
            "ROI (%)": metrics_df.loc["ROI (%)"],
            "Sharpe Ratio": metrics_df.loc["Sharpe Ratio"]
        })
        scatter_df["Marker Size"] = scatter_df["ROI (%)"].abs() + 1e-3

        fig_scatter = px.scatter(
            scatter_df,
            x="ROI (%)",
            y="Sharpe Ratio",
            color="Model",
            size="Marker Size",
            text="Model",
            title="Risk-Adjusted Return Comparison (with Stop-Loss)"
        )
        fig_scatter.update_traces(textposition="top center")
        st.plotly_chart(fig_scatter, use_container_width=True)

    except FileNotFoundError:
        st.error(" Results file not found. Please run `python src/models/predict.py` first.")
