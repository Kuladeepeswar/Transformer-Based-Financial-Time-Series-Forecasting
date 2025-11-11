# src/data/make_dataset.py
import os
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_ROOT)

from src.data.build_features import build_features_multi
 
def main():
    print("Running feature build -> dataset save ...")

    PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
    os.makedirs(PROCESSED, exist_ok=True)
    FEATURES_PATH = os.path.join(PROCESSED, "features.csv")
    TARGET_PATH   = os.path.join(PROCESSED, "target.csv")

    # Choose tickers (you can replace with your Granger-selected list)
    TICKERS = ["ICICIBANK.NS","HDFCBANK.NS","AXISBANK.NS","KOTAKBANK.NS","FEDERALBNK.NS"]
    TARGET  = "ICICIBANK.NS"

    X, y, df_full = build_features_multi(
        tickers=TICKERS,
        target_ticker=TARGET,
        period="730d",
        interval="1h",
        timeout=30,
        add_target_lags=4
    )

    # Save flattened features + target
    X.to_csv(FEATURES_PATH)
    # y is a Series with name 'target' or None -> force a name 'target'
    y_out = y.copy()
    y_out.name = "target"
    y_out.to_csv(TARGET_PATH, header=True)
    print("Saved:", FEATURES_PATH, TARGET_PATH)
    print("X:", X.shape, "y:", y.shape)

if __name__ == "__main__":
    main()
