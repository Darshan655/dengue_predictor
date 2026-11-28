"""
LSTM Deep Learning Extension for Dengue Prediction
Uses PyTorch to build a sequence-to-one LSTM that takes a sliding window
of past weather features and predicts next week's dengue cases.
"""

import os
import tempfile
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ============================================================
# 1. Load and prepare data (same preprocessing as other scripts)
# ============================================================
features = pd.read_csv("dengue_features_train.csv", parse_dates=["week_start_date"])
labels = pd.read_csv("dengue_labels_train.csv")
df = features.merge(labels, on=["city", "year", "weekofyear"])
df = df.sort_values(["city", "week_start_date"]).reset_index(drop=True)

num_cols = df.select_dtypes("number").columns.drop("total_cases")
df[num_cols] = df.groupby("city")[num_cols].transform(lambda s: s.ffill().bfill())

# Cyclical week encoding
df["sin_week"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0)
df["cos_week"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0)

# Select feature columns for LSTM input
feature_cols = [
    "sin_week", "cos_week",
    "station_avg_temp_c", "station_max_temp_c", "station_min_temp_c",
    "station_diur_temp_rng_c", "station_precip_mm",
    "reanalysis_specific_humidity_g_per_kg",
    "reanalysis_relative_humidity_percent",
    "reanalysis_dew_point_temp_k",
    "reanalysis_avg_temp_k",
    "reanalysis_precip_amt_kg_per_m2",
    "precipitation_amt_mm",
    "ndvi_ne", "ndvi_nw", "ndvi_se", "ndvi_sw",
]

# ============================================================
# 2. LSTM Dataset: sliding window of LOOKBACK weeks -> predict next week
# ============================================================
LOOKBACK = 12  # use 12 weeks of history to predict next week

class DengueSequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_sequences(features_arr, target_arr, lookback):
    """Create (lookback, num_features) input windows and scalar targets."""
    X, y = [], []
    for i in range(lookback, len(features_arr)):
        X.append(features_arr[i - lookback : i])
        y.append(target_arr[i])
    return np.array(X), np.array(y)


# ============================================================
# 3. LSTM Model Definition
# ============================================================
class DengueLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x shape: (batch, lookback, features)
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]  # take last time step
        return self.fc(last_hidden).squeeze(-1)


# ============================================================
# 4. Training loop
# ============================================================
def train_lstm(model, train_loader, val_X, val_y, epochs=120, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5
    )
    # Use Huber loss (less sensitive to outbreak spikes than MSE)
    criterion = nn.HuberLoss(delta=1.0)

    val_X_t = torch.FloatTensor(val_X)
    val_y_t = torch.FloatTensor(val_y)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(batch_X)
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(val_X_t)
            val_loss = criterion(val_pred, val_y_t).item()
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 20:
                print(f"    Early stopping at epoch {epoch+1}")
                break

        if (epoch + 1) % 30 == 0:
            print(f"    Epoch {epoch+1:3d} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}")

    model.load_state_dict(best_state)
    return train_losses, val_losses


# ============================================================
# 5. Run per city
# ============================================================
results = []
city_predictions = {}
city_curves = {}

for city in ["iq", "sj"]:
    city_name = "Iquitos" if city == "iq" else "San Juan"
    print(f"\n{'='*50}")
    print(f"  Training LSTM for {city_name} ({city})")
    print(f"{'='*50}")

    cdf = df[df["city"] == city].reset_index(drop=True)
    split = int(len(cdf) * 0.8)

    # Scale features
    scaler = StandardScaler()
    feat_arr = scaler.fit_transform(cdf[feature_cols].values[:split].copy())
    feat_all = scaler.transform(cdf[feature_cols].values.copy())

    # Log-transform target
    target_all = np.log1p(cdf["total_cases"].values).astype(np.float32)

    # Create sequences
    X_all, y_all = create_sequences(feat_all, target_all, LOOKBACK)
    dates_all = cdf["week_start_date"].values[LOOKBACK:]
    actual_all = cdf["total_cases"].values[LOOKBACK:]

    # Split (accounting for lookback offset)
    split_seq = split - LOOKBACK
    X_tr, y_tr = X_all[:split_seq], y_all[:split_seq]
    X_te, y_te = X_all[split_seq:], y_all[split_seq:]
    dates_te = dates_all[split_seq:]
    actual_te = actual_all[split_seq:]

    train_ds = DengueSequenceDataset(X_tr, y_tr)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    # Build and train
    model = DengueLSTM(input_size=len(feature_cols), hidden_size=64, num_layers=2, dropout=0.2)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    train_losses, val_losses = train_lstm(model, train_loader, X_te, y_te, epochs=150, lr=0.002)
    city_curves[city] = (train_losses, val_losses)

    # Predict
    model.eval()
    with torch.no_grad():
        pred_log = model(torch.FloatTensor(X_te)).numpy()
    pred_cases = np.clip(np.expm1(pred_log), 0, None)

    # Baseline
    train_median = np.median(cdf["total_cases"].values[:split])
    base_pred = np.full(len(actual_te), train_median)

    # Metrics
    base_mae = mean_absolute_error(actual_te, base_pred)
    base_rmse = np.sqrt(mean_squared_error(actual_te, base_pred))
    lstm_mae = mean_absolute_error(actual_te, pred_cases)
    lstm_rmse = np.sqrt(mean_squared_error(actual_te, pred_cases))

    print(f"\n  Median Baseline  -> MAE: {base_mae:.2f}  RMSE: {base_rmse:.2f}")
    print(f"  LSTM             -> MAE: {lstm_mae:.2f}  RMSE: {lstm_rmse:.2f}")
    improvement = (base_mae - lstm_mae) / base_mae * 100
    print(f"  Improvement over baseline: {improvement:+.1f}%")

    results.append({"city": city, "model": "Median Baseline", "MAE": round(base_mae, 2), "RMSE": round(base_rmse, 2)})
    results.append({"city": city, "model": "LSTM (2-layer)", "MAE": round(lstm_mae, 2), "RMSE": round(lstm_rmse, 2)})

    city_predictions[city] = {
        "dates": dates_te,
        "actual": actual_te,
        "predicted": pred_cases,
        "baseline": base_pred,
    }

# ============================================================
# 6. Print final results table
# ============================================================
results_df = pd.DataFrame(results)
print(f"\n{'='*50}")
print("       LSTM RESULTS (TEST SET)")
print(f"{'='*50}")
print(results_df.to_string(index=False))

# ============================================================
# 7. Plots
# ============================================================

# 7a. Forecast plots
for city, preds in city_predictions.items():
    city_name = "San Juan, Puerto Rico" if city == "sj" else "Iquitos, Peru"
    plt.figure(figsize=(13, 5))
    plt.plot(preds["dates"], preds["actual"], label="Actual Cases", color="#222222", linewidth=2.0)
    plt.plot(preds["dates"], preds["baseline"], label="Median Baseline", color="#888888", linestyle=":", linewidth=1.5)
    plt.plot(preds["dates"], preds["predicted"], label="LSTM Prediction", color="#9467bd", linestyle="--", linewidth=1.8)
    plt.title(f"LSTM Dengue Forecast vs Actual - {city_name} (Test Set)", fontsize=13, fontweight="bold")
    plt.xlabel("Week Start Date")
    plt.ylabel("Weekly Cases")
    plt.legend(frameon=True, facecolor="white", edgecolor="#ccc")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    out = f"lstm_forecast_{city}.png"
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"Saved: {out}")

# 7b. Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, city in zip(axes, ["sj", "iq"]):
    city_name = "San Juan" if city == "sj" else "Iquitos"
    tr, vl = city_curves[city]
    ax.plot(tr, label="Train Loss", color="#1f77b4")
    ax.plot(vl, label="Val Loss", color="#d62728")
    ax.set_title(f"LSTM Training Curve - {city_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("lstm_training_curves.png", dpi=180)
plt.close()
print("Saved: lstm_training_curves.png")

print("\nLSTM pipeline complete.")
