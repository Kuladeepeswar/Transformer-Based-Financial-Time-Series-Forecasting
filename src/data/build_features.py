# src/data/build_features.py
import pandas as pd
import numpy as np
from typing import List, Tuple

try:
    import pandas_ta as ta
except Exception as e:
    raise ImportError("pandas_ta is required by build_features.py. "
                      "Install it (or run make_dataset on a machine with it). "
                      "Original error: " + str(e))


def _add_ta(df: pd.DataFrame, price_prefix: str) -> pd.DataFrame:
    """
    Input: df with columns ['Open','High','Low','Close','Volume'] for a single ticker.
    Output: dataframe with engineered columns prefixed by price_prefix.
    """
    out = df.copy()

    # base: intra-period log return
    out[f'{price_prefix}_logret'] = np.log(out['Close'] / out['Open'])

    # RSI
    out[f'{price_prefix}_rsi14'] = ta.rsi(out['Close'], length=14)

    # MACD (returns a DataFrame or None)
    macd = None
    try:
        macd = ta.macd(out['Close'], fast=12, slow=26, signal=9)
    except Exception:
        macd = None

    if macd is not None:
        # macd.columns might be ['MACD_12_26_9', 'MACDs_12_26_9', 'MACDh_12_26_9']
        for c in macd.columns:
            safe_name = c.lower().replace(' ', '_')
            out[f'{price_prefix}_{safe_name}'] = macd[c]

    # ATR
    out[f'{price_prefix}_atr14'] = ta.atr(out['High'], out['Low'], out['Close'], length=14)

    # Volume sma
    out[f'{price_prefix}_vol_sma20'] = out['Volume'].rolling(20).mean()

    # Keep only engineered columns
    keep = [c for c in out.columns if c.startswith(price_prefix + "_")]
    return out[keep]


def build_features_multi(
    tickers: List[str],
    target_ticker: str,
    period: str = "730d",
    interval: str = "1h",
    timeout: int = 30,
    add_target_lags: int = 4
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Returns:
      X: multivariate feature dataframe (aligned across tickers)
      y: next-step target (target_ticker log return shifted -1)
      df_full: merged full frame (for debugging/inspection)
    """

    # Ensure target is first in download list for robustness
    if target_ticker not in tickers:
        tickers = [target_ticker] + list(tickers)
    else:
        # move target to front if present
        tickers = [target_ticker] + [t for t in tickers if t != target_ticker]

    # 1) Download multi-ticker panel
    import yfinance as yf
    df = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        timeout=timeout,
        group_by='ticker',
        auto_adjust=False,
        multi_level_index=False
    )

    if df.empty:
        raise ValueError("No data downloaded. Check tickers, interval or internet connection.")

    engineered = []
    for t in tickers:
        # Construct a per-ticker OHLCV DataFrame robustly
        sub = pd.DataFrame(index=df.index)
        for base in ["Open", "High", "Low", "Close", "Volume"]:
            # Try multiindex like (ticker, base) first, then flat "TICKER base"
            if (t, base) in df.columns:
                sub[base] = df[(t, base)]
            elif f"{t} {base}" in df.columns:
                sub[base] = df[f"{t} {base}"]
            elif base in df.columns and df.columns.nlevels == 1 and base in df:
                # fallback: if single ticker download returned direct OHLCV
                sub[base] = df[base]
            else:
                raise KeyError(f"Missing {t} {base} in downloaded data. Columns: {list(df.columns)[:10]}")

        # drop rows with missing raw OHLCV for this ticker
        sub = sub.dropna()
        feats = _add_ta(sub, price_prefix=t)
        engineered.append(feats)

    # 3) Merge engineered columns on time (inner join)
    X_all = pd.concat(engineered, axis=1).dropna()

    # 4) Target: next-step log return (shift -1)
    y = X_all[f"{target_ticker}_logret"].shift(-1)

    # 5) Optional: add target lags
    if add_target_lags > 0:
        for k in range(1, add_target_lags + 1):
            X_all[f"{target_ticker}_logret_lag{k}"] = X_all[f"{target_ticker}_logret"].shift(k)

    # 6) Final alignment: drop rows with any NaN after lags & target
    df_full = X_all.copy()
    df_full['target'] = y
    df_full = df_full.dropna()

    X = df_full.drop(columns=['target'])
    y = df_full['target']

    return X, y, df_full


if __name__ == "__main__":
    # quick sanity check
    TICKERS = ["ICICIBANK.NS", "HDFCBANK.NS", "AXISBANK.NS", "KOTAKBANK.NS"]
    X, y, df_full = build_features_multi(TICKERS, target_ticker="ICICIBANK.NS")
    print("X shape:", X.shape, "y shape:", y.shape)
    print("Example columns:", X.columns[:12])
