# src/models/predict.py
import pandas as pd
import torch
import numpy as np
import os
import sys
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# --- Path Setup ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_ROOT)
# --- End Path Setup ---

# Import Stockformer
from src.models.model import Stockformer


# --- Utility: Convert predictions to trading positions ---
def to_position(pred, rule="tanh", k=3.0, threshold_factor=0.5):
    """
    Convert raw model predictions to trading positions.
    - "tanh": smooth position between -1 and +1 (continuous)
    - "threshold": hard long/short depending on std threshold
    """
    pred = np.asarray(pred)
    if rule == "tanh":
        return np.tanh(k * pred)
    elif rule == "threshold":
        thr = np.std(pred) * threshold_factor
        pos = np.zeros_like(pred)
        pos[pred > thr] = 1
        pos[pred < -thr] = -1
        return pos
    else:
        return pred


def run_inference():
    print(" Running Stockformer inference...")

    # --- Paths ---
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
    REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

    os.makedirs(REPORTS_DIR, exist_ok=True)

    TEST_TARGET_PATH = os.path.join(DATA_DIR, "y_test.csv")
    TEST_FEATURES_SCALED_PATH = os.path.join(DATA_DIR, "X_test_scaled.npy")
    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
    STOCKFORMER_PATH = os.path.join(MODEL_DIR, "stockformer_best.pth")
    OUTPUT_PATH = os.path.join(REPORTS_DIR, "test_results.csv")

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" Using device: {device}")

    # --- Load Data ---
    try:
        y_test_df = pd.read_csv(TEST_TARGET_PATH, index_col=0, parse_dates=True)
        X_test_scaled = np.load(TEST_FEATURES_SCALED_PATH)
        scaler = joblib.load(SCALER_PATH)
    except FileNotFoundError as e:
        print(f" Missing file: {e.filename}. Please run `python src/models/train.py` first.")
        return

    y_test = y_test_df.values.squeeze()
    num_features = X_test_scaled.shape[2]
    print(f" Test data loaded — shape: {X_test_scaled.shape}, target: {y_test.shape}")

    # --- Load Stockformer ---
    print("\n Loading Stockformer model...")
    stockformer = Stockformer(num_features=num_features).to(device)
    state_dict = torch.load(STOCKFORMER_PATH, map_location=device)
    stockformer.load_state_dict(state_dict)
    stockformer.eval()
    print(" Model loaded successfully.")

    # --- Inference ---
    preds_stock = []
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

    with torch.no_grad():
        batch_size = 64
        for i in range(0, len(X_test_tensor), batch_size):
            batch_X = X_test_tensor[i:i + batch_size]
            preds_stock.append(stockformer(batch_X).cpu().numpy())

    preds_stock = np.concatenate(preds_stock).flatten()
    print(f" Inference complete: {len(preds_stock)} predictions generated.")

    # --- Combine results ---
    results_df = pd.DataFrame({
        "timestamp": y_test_df.index[:len(preds_stock)],
        "Actual": y_test[:len(preds_stock)],
        "Stockformer_Pred": preds_stock
    }).set_index("timestamp")

    # --- Map predictions to trading positions ---
    results_df["SF_Pos_tanh"] = to_position(results_df["Stockformer_Pred"], rule="tanh", k=3.0)
    results_df["SF_Pos_thr"] = to_position(results_df["Stockformer_Pred"], rule="threshold")

    # --- Save results ---
    results_df.to_csv(OUTPUT_PATH)
    print(f" Saved test results to {OUTPUT_PATH}")

    # --- Evaluation Metrics ---
    print("\n Evaluation Metrics:")

    mse = mean_squared_error(results_df["Actual"], results_df["Stockformer_Pred"])
    mae = mean_absolute_error(results_df["Actual"], results_df["Stockformer_Pred"])

    # Trading metrics (tanh-based strategy)
    strat_ret = results_df["Actual"] * results_df["SF_Pos_tanh"]
    sharpe = strat_ret.mean() / (strat_ret.std() + 1e-9)
    roi = (1 + strat_ret).cumprod().iloc[-1] - 1

    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"ROI (%): {roi * 100:.2f}")
    print(f"Sharpe Ratio: {sharpe:.4f}")

    # --- Plots ---
    print("\n Plotting results...")
    try:
        # Predicted vs Actual
        plt.figure(figsize=(10, 4))
        plt.plot(results_df.index, results_df["Actual"], label="Actual", alpha=0.7)
        plt.plot(results_df.index, results_df["Stockformer_Pred"], label="Stockformer Prediction", alpha=0.7)
        plt.title("Predicted vs Actual Returns")
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Cumulative ROI
        plt.figure(figsize=(10, 4))
        (1 + results_df["Actual"]).cumprod().plot(label="Buy & Hold", linestyle="--")
        (1 + results_df["Actual"] * results_df["SF_Pos_tanh"]).cumprod().plot(label="Stockformer Strategy")
        plt.title("Cumulative ROI (Tanh Strategy)")
        plt.legend()
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(" Plotting skipped (headless environment):", e)

    print("\n Inference & evaluation complete.")


if __name__ == "__main__":
    run_inference()
