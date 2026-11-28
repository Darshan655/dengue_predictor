"""
Predicting Dengue Outbreaks from Weather Patterns Using Machine Learning
Enhanced & Tuned Pipeline

Improvements over baseline:
1. Log-transformed target modeling (log1p / expm1) to handle extreme outbreak skewness.
2. Seasonal cyclical encodings (sin/cos of weekofyear) to capture annual breeding cycles.
3. Expanded multi-scale weather lags (1, 2, 4, 8, 12 weeks) and rolling statistics (4 and 8-week means).
4. Addition of diurnal temperature range and cumulative rainfall features.
5. Hyperparameter tuning for Random Forest and XGBoost.
6. Clean headless figure generation with publication-quality styling.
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

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# 1. Load and merge
features = pd.read_csv("dengue_features_train.csv", parse_dates=["week_start_date"])
labels = pd.read_csv("dengue_labels_train.csv")
df = features.merge(labels, on=["city", "year", "weekofyear"])
df = df.sort_values(["city", "week_start_date"]).reset_index(drop=True)

# 2. Time-series safe imputation (forward then backward fill within each city)
num_cols = df.select_dtypes("number").columns.drop("total_cases")
df[num_cols] = df.groupby("city")[num_cols].transform(lambda s: s.ffill().bfill())

# 3. Cyclical Seasonal Encodings
df["sin_week"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0)
df["cos_week"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0)

# 4. Multi-scale Weather Lag & Rolling Feature Engineering
weather_cols = [
    "station_avg_temp_c",
    "station_precip_mm",
    "reanalysis_specific_humidity_g_per_kg",
    "reanalysis_relative_humidity_percent",
    "reanalysis_dew_point_temp_k",
    "precipitation_amt_mm",
    "station_diur_temp_rng_c"
]

LAGS = [1, 2, 4, 8, 12]
for col in weather_cols:
    g = df.groupby("city")[col]
    for lag in LAGS:
        df[f"{col}_lag{lag}"] = g.shift(lag)
    df[f"{col}_roll4"] = g.transform(lambda s: s.rolling(4).mean())
    df[f"{col}_roll8"] = g.transform(lambda s: s.rolling(8).mean())

# Vegetation rolling averages
for ndvi_col in ["ndvi_ne", "ndvi_nw", "ndvi_se", "ndvi_sw"]:
    if ndvi_col in df.columns:
        df[f"{ndvi_col}_roll4"] = df.groupby("city")[ndvi_col].transform(lambda s: s.rolling(4).mean())

df = df.dropna().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in ["city", "year", "weekofyear", "week_start_date", "total_cases"]]

# 5. Model Evaluation Setup
results = []
city_predictions = {}
city_rf_models = {}
city_xgb_models = {}

for city, d in df.groupby("city"):
    split = int(len(d) * 0.8)
    train, test = d.iloc[:split], d.iloc[split:]
    
    X_tr, y_tr = train[feature_cols], train["total_cases"]
    X_te, y_te = test[feature_cols], test["total_cases"]
    
    y_tr_log = np.log1p(y_tr)
    
    # 5a. Naive Median Baseline
    base_pred = np.full(len(y_te), y_tr.median())
    base_mae = mean_absolute_error(y_te, base_pred)
    base_rmse = root_mean_squared_error(y_te, base_pred)
    results.append({
        "city": city,
        "model": "Median Baseline",
        "MAE": round(base_mae, 2),
        "RMSE": round(base_rmse, 2)
    })
    
    # 5b. Ridge Regression (with log-target)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=25.0))
    ridge.fit(X_tr, y_tr_log)
    pred_ridge = np.clip(np.expm1(ridge.predict(X_te)), 0, None)
    results.append({
        "city": city,
        "model": "Ridge (log-target)",
        "MAE": round(mean_absolute_error(y_te, pred_ridge), 2),
        "RMSE": round(root_mean_squared_error(y_te, pred_ridge), 2)
    })
    
    # 5c. Tuned Random Forest (log-target)
    rf = RandomForestRegressor(
        n_estimators=350,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=42,
        n_jobs=1
    )
    rf.fit(X_tr, y_tr_log)
    pred_rf = np.clip(np.expm1(rf.predict(X_te)), 0, None)
    results.append({
        "city": city,
        "model": "Tuned Random Forest",
        "MAE": round(mean_absolute_error(y_te, pred_rf), 2),
        "RMSE": round(root_mean_squared_error(y_te, pred_rf), 2)
    })
    city_rf_models[city] = rf
    
    # 5d. Tuned XGBoost (log-target + shrinkage)
    xgb = XGBRegressor(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=1
    )
    xgb.fit(X_tr, y_tr_log)
    pred_xgb = np.clip(np.expm1(xgb.predict(X_te)), 0, None)
    results.append({
        "city": city,
        "model": "Tuned XGBoost",
        "MAE": round(mean_absolute_error(y_te, pred_xgb), 2),
        "RMSE": round(root_mean_squared_error(y_te, pred_xgb), 2)
    })
    city_xgb_models[city] = xgb
    
    city_predictions[city] = {
        "dates": test["week_start_date"],
        "actual": y_te,
        "baseline": base_pred,
        "ridge": pred_ridge,
        "rf": pred_rf,
        "xgb": pred_xgb
    }

results_df = pd.DataFrame(results)
print("\n" + "="*50)
print("       MODEL EVALUATION RESULTS (TEST SET 80/20)")
print("="*50)
print(results_df.to_string(index=False))
results_df.to_csv("model_comparison_results.csv", index=False)

# 6. Plot actual vs predictions for both cities
for city, preds in city_predictions.items():
    plt.figure(figsize=(13, 5))
    plt.plot(preds["dates"], preds["actual"].values, label="Actual Cases", color="#222222", linewidth=2.0, alpha=0.9)
    plt.plot(preds["dates"], preds["baseline"], label="Median Baseline", color="#888888", linestyle=":", linewidth=1.5)
    plt.plot(preds["dates"], preds["rf"], label="Tuned Random Forest", color="#2ca02c", linestyle="--", linewidth=1.8)
    plt.plot(preds["dates"], preds["xgb"], label="Tuned XGBoost", color="#d62728", linestyle="-.", linewidth=1.8)
    
    plt.title(f"Dengue Weekly Cases: Out-of-Sample Test Forecast - {('San Juan, Puerto Rico' if city == 'sj' else 'Iquitos, Peru')}", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Week Start Date", fontsize=11)
    plt.ylabel("Reported Weekly Cases", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    plt.tight_layout()
    out_file = f"tuned_forecast_{city}.png"
    plt.savefig(out_file, dpi=180)
    plt.close()
    print(f"Saved: {out_file}")

# 7. Feature Importance Analysis
for city, rf in city_rf_models.items():
    city_name = "San Juan, PR" if city == "sj" else "Iquitos, Peru"
    imp = pd.Series(rf.feature_importances_, index=feature_cols).nlargest(12)
    imp_sorted = imp.sort_values()
    
    plt.figure(figsize=(10, 5.5))
    colors = plt.cm.viridis(np.linspace(0.3, 0.85, len(imp)))
    plt.barh(range(len(imp_sorted)), imp_sorted.values, color=colors, edgecolor="#333333", height=0.65)
    plt.yticks(range(len(imp_sorted)), imp_sorted.index, fontsize=10)
    plt.title(f"Top 12 Most Predictive Features - {city_name} (Random Forest)", fontsize=13, fontweight="bold", pad=10)
    plt.xlabel("Relative Feature Importance (Gini Impurity Reduction)", fontsize=11)
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()
    out_file = f"tuned_feature_importance_{city}.png"
    plt.savefig(out_file, dpi=180)
    plt.close()
    print(f"Saved: {out_file}")

print("\nPipeline execution and visualization generation completed successfully.")
