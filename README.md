#  Stockformer — Transformer-Based Financial Time-Series Forecasting  

A deep-learning framework that predicts **hourly log returns** of financial assets using a **CNN + Transformer Encoder** hybrid architecture.  
The system is designed specifically for trading applications, optimized using the **Sharpe Ratio** for better risk-adjusted performance.

---

##  Key Features  

###  Stockformer Model  
A custom hybrid architecture combining:  
- **1D Convolutional Layers** → capture short-term local patterns  
- **Transformer Encoder** → capture long-range temporal dependencies  
- **Linear Projection** → predicts next-step log return  

###  Financial Loss Functions  
- **SharpeRatioLoss** → directly maximizes risk-adjusted return  
- **AsymmetricMSELoss** → penalizes wrong-direction predictions more heavily  

###  Advanced Feature Engineering  
Includes technical indicators for multiple bank-sector tickers:  
- Log Return (Close/Open)  
- RSI (14)  
- MACD (12/26/9)  
- ATR (14)  
- Volume SMA (20)  
- Target lags for stronger temporal context  

###  End-to-End Pipeline  
1️ Feature Extraction  
2️ Dataset Construction  
3️ Sequence Building (60-step windows)  
4️ Training (Transformer)  
5️ Prediction & Backtesting  
6️ Streamlit Dashboard Visualization  

---
