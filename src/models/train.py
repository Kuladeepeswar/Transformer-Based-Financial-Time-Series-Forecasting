# src/models/train.py
import pandas as pd
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import sys
import joblib
import json

# --- Path Setup ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_ROOT)
# --- End Path Setup ---

from src.models.model import Stockformer, SharpeRatioLoss


def create_sequences(X_data, y_data, seq_length):
    """
    Create overlapping time windows of features and next-step targets.
    This assumes y is already shifted by one step (target = next timestep),
    so target used is y[i + seq_length - 1] (last row inside window).
    """
    X_seq, y_seq = [], []
    for i in range(len(X_data) - seq_length + 1):
        X_seq.append(X_data[i:(i + seq_length)])
        y_seq.append(y_data[i + seq_length - 1])
    return np.array(X_seq), np.array(y_seq)


def run_training(model, train_loader, val_loader, loss_fn, optimizer, scheduler, device, num_epochs, model_save_path):
    print(f"\n🚀 Starting training for Stockformer...")

    best_val_loss = float('inf')
    loss_history = {'train': [], 'val': []}

    for epoch in range(num_epochs):
        # training
        model.train()
        total_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_train_loss += loss.item() * X_batch.size(0)

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        loss_history['train'].append(avg_train_loss)

        # validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                y_pred = model(X_batch)
                loss = loss_fn(y_pred, y_batch)
                total_val_loss += loss.item() * X_batch.size(0)

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        loss_history['val'].append(avg_val_loss)

        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

        if scheduler:
            scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f" New best model saved to {model_save_path}")

    print(" Training complete.")
    return loss_history


def main():
    print(" Starting main training pipeline (Stockformer only)...")

    SEQ_LENGTH = 60
    TEST_SET_SIZE = 0.2
    VAL_SET_SIZE = 0.15
    BATCH_SIZE = 64
    LEARNING_RATE = 5e-4
    NUM_EPOCHS = 40

    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
    REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

    FEATURES_PATH = os.path.join(DATA_DIR, "features.csv")
    TARGET_PATH = os.path.join(DATA_DIR, "target.csv")

    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
    MODEL_PATH = os.path.join(MODEL_DIR, "stockformer_best.pth")

    TEST_FEATURES_SCALED_PATH = os.path.join(DATA_DIR, "X_test_scaled.npy")
    TEST_FEATURES_RAW_PATH = os.path.join(DATA_DIR, "X_test_raw.npy")
    TEST_TARGET_PATH = os.path.join(DATA_DIR, "y_test.csv")

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" Using device: {device}")

    # Load
    X_df = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)
    y_df = pd.read_csv(TARGET_PATH, index_col=0, parse_dates=True)

    X_data = X_df.values
    y_data = y_df.values.squeeze()
    y_timestamps = y_df.index

    print(f" Loaded data: X shape {X_data.shape}, y shape {y_data.shape}")

    # sequences
    X_seq, y_seq = create_sequences(X_data, y_data, SEQ_LENGTH)
    y_seq_timestamps = y_timestamps[SEQ_LENGTH - 1:]
    assert len(X_seq) == len(y_seq) == len(y_seq_timestamps), "Sequence alignment mismatch"

    # splits
    X_train_val, X_test, y_train_val, y_test, ts_train_val, ts_test = train_test_split(
        X_seq, y_seq, y_seq_timestamps, test_size=TEST_SET_SIZE, shuffle=False
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=VAL_SET_SIZE, shuffle=False
    )

    print(f" Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # normalize (Stockformer expects scaled input)
    num_features = X_train.shape[2]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, num_features))
    joblib.dump(scaler, SCALER_PATH)
    print(f" Saved scaler to {SCALER_PATH}")

    X_train_scaled = scaler.transform(X_train.reshape(-1, num_features)).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape)

    # save test data (both scaled and raw)
    np.save(TEST_FEATURES_SCALED_PATH, X_test_scaled)
    np.save(TEST_FEATURES_RAW_PATH, X_test)
    pd.DataFrame(y_test, index=ts_test, columns=["target_return"]).to_csv(TEST_TARGET_PATH)
    print(f" Saved test datasets in {DATA_DIR}")

    # loaders
    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32),
                                torch.tensor(y_val, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
 
    # model + training
    stockformer = Stockformer(num_features=num_features).to(device)
    loss_fn = SharpeRatioLoss().to(device)
    optimizer = optim.Adam(stockformer.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=3, factor=0.5)

    history = run_training(stockformer, train_loader, val_loader,
                           loss_fn, optimizer, scheduler, device,
                           NUM_EPOCHS, MODEL_PATH)

    # save history
    all_history = {"stockformer": history}
    history_path = os.path.join(REPORTS_DIR, "loss_history.json")
    with open(history_path, "w") as f:
        json.dump(all_history, f, indent=4)

    print(f" Training complete. Loss history saved to {history_path}")


if __name__ == "__main__":
    main()
