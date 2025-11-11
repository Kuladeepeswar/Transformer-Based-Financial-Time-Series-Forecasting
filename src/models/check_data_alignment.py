import os
import sys
import pandas as pd
import numpy as np
import random
from datetime import timedelta

# --- Path Setup ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_ROOT)
# --- End Path Setup ---

# --- Function copied from train.py ---
def create_sequences(X_data, y_data, seq_length):
    """
    Create (X, y) pairs for time-series forecasting.
    Predicts the NEXT timestep (i + seq_length).
    """
    X_seq, y_seq = [], []
    for i in range(len(X_data) - seq_length):
        X_seq.append(X_data[i:(i + seq_length)])
        y_seq.append(y_data[i + seq_length])
    return np.array(X_seq), np.array(y_seq)


def main():
    print(" Checking data alignment between sequences and targets...")

    # --- Paths ---
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    FEATURES_PATH = os.path.join(DATA_DIR, "features.csv")
    TARGET_PATH = os.path.join(DATA_DIR, "target.csv")

    # --- Load Data ---
    X_df = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)
    y_df = pd.read_csv(TARGET_PATH, index_col=0, parse_dates=True)

    y_timestamps = y_df.index
    X_data = X_df.values
    y_data = y_df.values.squeeze()

    seq_len = 60  # same as training

    X_seq, y_seq = create_sequences(X_data, y_data, seq_len)
    y_seq_timestamps = y_timestamps[seq_len:]

    print(f" Created {len(X_seq)} sequences of length {seq_len}")
    print(f"Feature shape: {X_seq.shape}, Target shape: {y_seq.shape}\n")

    # --- Random sample check ---
    idx = random.randint(0, len(X_seq) - 1)
    seq_times = y_timestamps[idx:idx + seq_len]
    target_time = y_timestamps[idx + seq_len]

    print(f" Sequence #{idx} time range:")
    print(f"    Start: {seq_times[0]}")
    print(f"    End:   {seq_times[-1]}")
    print(f" Target timestamp: {target_time}")
    print(f" Expected target should be exactly one step after last input timestamp")

    if isinstance(seq_times[-1], pd.Timestamp):
        delta = target_time - seq_times[-1]
        print(f" Gap between last input and target: {delta}")

    # --- Small feature snapshot ---
    print("\n Feature values (last 3 timesteps of the chosen sequence):")
    print(pd.DataFrame(X_seq[idx][-3:], columns=X_df.columns))

    print(f"\n Target value for next step: {y_seq[idx]:.6f}")

    print("\n Alignment check complete.")


if __name__ == "__main__":
    main()
