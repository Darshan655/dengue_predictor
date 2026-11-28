"""
Predicting Dengue Outbreaks from Weather Patterns Using Machine Learning
Dataset: DengAI (DrivenData) - https://www.drivendata.org/competitions/44/dengai-predicting-disease-spread/
Put these two files in the same folder as this script:
  dengue_features_train.csv
  dengue_labels_train.csv

Install: pip install pandas numpy scikit-learn xgboost matplotlib
Run in Jupyter/VS Code (each "# %%" is a cell) or as a normal script.
"""

# %% 1. Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# %% 2. Load and merge features + labels
features = pd.read_csv("dengue_features_train.csv", parse_dates=["week_start_date"])
labels = pd.read_csv("dengue_labels_train.csv")
df = features.merge(labels, on=["city", "year", "weekofyear"])
df = df.sort_values(["city", "week_start_date"]).reset_index(drop=True)

print("Merged dataset shape:", df.shape)
print("\nTarget summary by city:")
print(df.groupby("city")["total_cases"].describe())
print("\nMissing values per column:\n", df.isna().sum().sort_values(ascending=False).head(10))

# %% 3. Clean: fill missing values forward within each city (time series)
num_cols = df.select_dtypes("number").columns.drop("total_cases")
df[num_cols] = df.groupby("city")[num_cols].transform(lambda s: s.ffill().bfill())

# %% 4. Feature engineering: weather affects dengue with a DELAY, so add lags
weather_cols = [
    "station_avg_temp_c",
    "station_precip_mm",
    "reanalysis_specific_humidity_g_per_kg",
    "reanalysis_relative_humidity_percent",
    "reanalysis_dew_point_temp_k",
]
LAGS = [1, 2, 4, 8]
for col in weather_cols:
    g = df.groupby("city")[col]
    for lag in LAGS:
        df[f"{col}_lag{lag}"] = g.shift(lag)
    df[f"{col}_roll4"] = g.transform(lambda s: s.rolling(4).mean())

df = df.dropna().reset_index(drop=True)  # drops first few weeks per city
feature_cols = [c for c in df.columns
                if c not in ["city", "year", "week_start_date", "total_cases"]]
print(f"\nConstructed {len(feature_cols)} predictor features across lag and rolling windows.")

# %% 5. Train / evaluate per city (time-based split: last 20% of weeks = test)
def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    pred = np.clip(model.predict(X_te), 0, None)
    mae = mean_absolute_error(y_te, pred)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    return {"model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2)}, pred

results, preds, rf_models = [], {}, {}

for city, d in df.groupby("city"):
    split = int(len(d) * 0.8)
    train, test = d.iloc[:split], d.iloc[split:]
    X_tr, y_tr = train[feature_cols], train["total_cases"]
    X_te, y_te = test[feature_cols], test["total_cases"]

    # Naive baseline: always predict the training median
    base_pred = np.full(len(y_te), y_tr.median())
    base_mae = mean_absolute_error(y_te, base_pred)
    base_rmse = np.sqrt(mean_squared_error(y_te, base_pred))
    results.append({
        "city": city,
        "model": "Median baseline",
        "MAE": round(base_mae, 2),
        "RMSE": round(base_rmse, 2)
    })

    models = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                               random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.8, random_state=42),
    }

    for name, model in models.items():
        res, pred = evaluate(name, model, X_tr, y_tr, X_te, y_te)
        res["city"] = city
        results.append(res)
        preds[(city, name)] = (test["week_start_date"], y_te, pred)
        if name == "Random Forest":
            rf_models[city] = model

results_df = pd.DataFrame(results)[["city", "model", "MAE", "RMSE"]]
print("\n=== Results (lower is better) ===")
print(results_df.to_string(index=False))

# %% 6. Plot: actual vs predicted cases (best model per city)
for city in df["city"].unique():
    best = results_df[(results_df.city == city) & (results_df.model != "Median baseline")]
    best_name = best.sort_values("MAE").iloc[0]["model"]
    dates, actual, pred = preds[(city, best_name)]
    plt.figure(figsize=(12, 5))
    plt.plot(dates, actual.values, label="Actual Cases", color="#1f77b4", alpha=0.8, linewidth=1.5)
    plt.plot(dates, pred, label=f"Predicted ({best_name})", color="#ff7f0e", linestyle="--", linewidth=1.5)
    plt.title(f"Dengue Cases Forecast vs Actual - {city} (Test Set)", fontsize=13, fontweight="bold")
    plt.xlabel("Week Start Date", fontsize=11)
    plt.ylabel("Weekly Cases", fontsize=11)
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"actual_vs_predicted_{city}.png", dpi=150)
    plt.close()
    print(f"Saved actual_vs_predicted_{city}.png")

# %% 7. Which weather features matter most? (Random Forest importance)
for city, rf in rf_models.items():
    imp = pd.Series(rf.feature_importances_, index=feature_cols).nlargest(10)
    plt.figure(figsize=(9, 5))
    imp.sort_values().plot.barh(color="#2ca02c", edgecolor="black")
    plt.title(f"Top 10 Most Predictive Features - {city} (Random Forest)", fontsize=13, fontweight="bold")
    plt.xlabel("Feature Importance Score", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"feature_importance_{city}.png", dpi=150)
    plt.close()
    print(f"Saved feature_importance_{city}.png")
