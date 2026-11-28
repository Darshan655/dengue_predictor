"""
Dengue Outbreak Early-Warning System: Interactive Streamlit Dashboard
ML Class Project: Predicting Dengue Outbreaks from Weather Patterns
"""

import os
import tempfile
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

# -------------------------------------------------------------
# Page Configuration & Styling
# -------------------------------------------------------------
st.set_page_config(
    page_title="Dengue Outbreak Predictor",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1A365D;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4A5568;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .risk-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.95rem;
        margin-top: 8px;
    }
    .risk-low { background-color: #C6F6D5; color: #22543D; }
    .risk-mod { background-color: #FEFCBF; color: #744210; }
    .risk-high { background-color: #FEEBC8; color: #7B341E; }
    .risk-critical { background-color: #FED7D7; color: #742A2A; }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Data Ingestion & Model Training (Cached)
# -------------------------------------------------------------
@st.cache_resource(show_spinner="Training machine learning models on DengAI dataset...")
def load_data_and_train():
    features = pd.read_csv("dengue_features_train.csv", parse_dates=["week_start_date"])
    labels = pd.read_csv("dengue_labels_train.csv")
    df = features.merge(labels, on=["city", "year", "weekofyear"]).sort_values(["city", "week_start_date"]).reset_index(drop=True)

    # Imputation within city
    num_cols = df.select_dtypes("number").columns.drop("total_cases")
    df[num_cols] = df.groupby("city")[num_cols].transform(lambda s: s.ffill().bfill())

    # Seasonality
    df["sin_week"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0)
    df["cos_week"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0)

    # Lags & Rolling
    weather_cols = [
        "station_avg_temp_c", "station_precip_mm", "reanalysis_specific_humidity_g_per_kg",
        "reanalysis_relative_humidity_percent", "reanalysis_dew_point_temp_k",
        "precipitation_amt_mm", "station_diur_temp_rng_c"
    ]
    LAGS = [1, 2, 4, 8, 12]
    for col in weather_cols:
        g = df.groupby("city")[col]
        for lag in LAGS:
            df[f"{col}_lag{lag}"] = g.shift(lag)
        df[f"{col}_roll4"] = g.transform(lambda s: s.rolling(4).mean())
        df[f"{col}_roll8"] = g.transform(lambda s: s.rolling(8).mean())

    df_clean = df.dropna().reset_index(drop=True)
    feature_cols = [c for c in df_clean.columns if c not in ["city", "year", "weekofyear", "week_start_date", "total_cases"]]

    trained_models = {}
    city_data = {}

    for city in ["sj", "iq"]:
        cdf = df_clean[df_clean["city"] == city].reset_index(drop=True)
        split = int(len(cdf) * 0.8)
        train = cdf.iloc[:split]
        test = cdf.iloc[split:]

        X_tr = train[feature_cols]
        y_tr = train["total_cases"]
        y_tr_log = np.log1p(y_tr)

        # 1. Random Forest
        rf = RandomForestRegressor(n_estimators=250, min_samples_leaf=4, max_features="sqrt", random_state=42, n_jobs=1)
        rf.fit(X_tr, y_tr_log)

        # 2. XGBoost
        xgb = XGBRegressor(n_estimators=150, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.75, random_state=42, n_jobs=1)
        xgb.fit(X_tr, y_tr_log)

        # 3. Ridge
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=25.0))
        ridge.fit(X_tr, y_tr_log)

        trained_models[city] = {
            "Random Forest": rf,
            "XGBoost": xgb,
            "Ridge Regression": ridge,
            "baseline_median": float(y_tr.median())
        }

        city_data[city] = {
            "full_df": cdf,
            "train_df": train,
            "test_df": test,
            "feature_cols": feature_cols,
            "defaults": cdf[feature_cols].median().to_dict()
        }

    return trained_models, city_data, df_clean

models_dict, city_info, df_all = load_data_and_train()

# -------------------------------------------------------------
# Header
# -------------------------------------------------------------
st.markdown('<div class="main-title">🦟 Dengue Outbreak Early-Warning System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Machine Learning Class Project: Predicting Dengue Outbreaks from Weather Patterns | San Juan (Puerto Rico) & Iquitos (Peru)</div>', unsafe_allow_html=True)

# -------------------------------------------------------------
# Sidebar Controls
# -------------------------------------------------------------
st.sidebar.header("🕹️ Simulation Settings")

city_choice = st.sidebar.selectbox(
    "Select Target City:",
    options=["San Juan, Puerto Rico (sj)", "Iquitos, Peru (iq)"],
    index=0
)
city_code = "sj" if "sj" in city_choice else "iq"

model_choice = st.sidebar.selectbox(
    "Choose Prediction Model:",
    options=["XGBoost (Recommended)", "Random Forest", "Ridge Regression"],
    index=0
)
model_name = model_choice.replace(" (Recommended)", "")

st.sidebar.markdown("---")
st.sidebar.subheader("🌤️ Weather Presets")
preset = st.sidebar.radio(
    "Quick Climate Scenario:",
    ["Historical Median Conditions", "Hot & Humid Mosquito Peak", "Cool & Dry Low-Risk Season", "Custom Adjustment"],
    index=0
)

# Reference defaults for the selected city
city_defaults = city_info[city_code]["defaults"]

# Determine preset offsets
if preset == "Hot & Humid Mosquito Peak":
    temp_default = 28.5 if city_code == "sj" else 29.5
    humidity_default = 18.0 if city_code == "sj" else 19.5
    precip_default = 65.0
    week_default = 42 if city_code == "sj" else 8
elif preset == "Cool & Dry Low-Risk Season":
    temp_default = 24.0 if city_code == "sj" else 25.5
    humidity_default = 13.0 if city_code == "sj" else 15.0
    precip_default = 8.0
    week_default = 14 if city_code == "sj" else 26
else:
    temp_default = float(city_defaults.get("station_avg_temp_c", 27.0))
    humidity_default = float(city_defaults.get("reanalysis_specific_humidity_g_per_kg", 16.5))
    precip_default = float(city_defaults.get("station_precip_mm", 25.0))
    week_default = 26

st.sidebar.markdown("---")
st.sidebar.subheader("🌡️ Environmental Parameters")

week_val = st.sidebar.slider("Week of Year (Season)", min_value=1, max_value=52, value=int(week_default))
avg_temp = st.sidebar.slider("Station Avg Temp (°C)", min_value=20.0, max_value=34.0, value=float(temp_default), step=0.1)
spec_hum = st.sidebar.slider("Specific Humidity (g/kg)", min_value=10.0, max_value=23.0, value=float(humidity_default), step=0.1)
weekly_precip = st.sidebar.slider("Weekly Precipitation (mm)", min_value=0.0, max_value=150.0, value=float(precip_default), step=1.0)
dew_point_k = st.sidebar.slider("Dew Point Temp (K)", min_value=288.0, max_value=302.0, value=295.5, step=0.2)
diur_rng = st.sidebar.slider("Diurnal Temp Range (°C)", min_value=3.0, max_value=15.0, value=6.5 if city_code == "sj" else 9.5, step=0.1)

# -------------------------------------------------------------
# Construct Feature Vector & Predict
# -------------------------------------------------------------
feature_cols = city_info[city_code]["feature_cols"]
input_features = dict(city_defaults)

# Apply user overrides
input_features["sin_week"] = np.sin(2 * np.pi * week_val / 52.0)
input_features["cos_week"] = np.cos(2 * np.pi * week_val / 52.0)
input_features["station_avg_temp_c"] = avg_temp
input_features["reanalysis_specific_humidity_g_per_kg"] = spec_hum
input_features["station_precip_mm"] = weekly_precip
input_features["precipitation_amt_mm"] = weekly_precip
input_features["reanalysis_dew_point_temp_k"] = dew_point_k
input_features["station_diur_temp_rng_c"] = diur_rng

# Propagate to lags to reflect sustained conditions
for lag in [1, 2, 4, 8, 12]:
    input_features[f"station_avg_temp_c_lag{lag}"] = avg_temp
    input_features[f"reanalysis_specific_humidity_g_per_kg_lag{lag}"] = spec_hum
    input_features[f"station_precip_mm_lag{lag}"] = weekly_precip
    input_features[f"precipitation_amt_mm_lag{lag}"] = weekly_precip
    input_features[f"reanalysis_dew_point_temp_k_lag{lag}"] = dew_point_k
    input_features[f"station_diur_temp_rng_c_lag{lag}"] = diur_rng

for col in ["station_avg_temp_c", "reanalysis_specific_humidity_g_per_kg", "station_precip_mm", "precipitation_amt_mm", "reanalysis_dew_point_temp_k", "station_diur_temp_rng_c"]:
    if f"{col}_roll4" in input_features:
        input_features[f"{col}_roll4"] = input_features[col]
    if f"{col}_roll8" in input_features:
        input_features[f"{col}_roll8"] = input_features[col]

input_df = pd.DataFrame([input_features])[feature_cols]

# Inference
selected_model = models_dict[city_code][model_name]
pred_log = selected_model.predict(input_df)[0]
predicted_cases = float(np.clip(np.expm1(pred_log), 0, None))
baseline_cases = models_dict[city_code]["baseline_median"]

# Determine Risk Status
if city_code == "sj":
    if predicted_cases < 20:
        risk_label = "LOW (Baseline Endemic)"
        risk_class = "risk-low"
        advice = "Routine municipal vector surveillance. No abnormal spike detected."
    elif predicted_cases < 45:
        risk_label = "MODERATE (Elevated Transmission)"
        risk_class = "risk-mod"
        advice = "Intensify public awareness campaigns and clear standing water puddles in residential zones."
    elif predicted_cases < 80:
        risk_label = "HIGH (Outbreak Likely)"
        risk_class = "risk-high"
        advice = "Mobilize hospital emergency staff, deploy targeted adulticide fogging, and distribute repellent."
    else:
        risk_label = "CRITICAL (Severe Epidemic Spike)"
        risk_class = "risk-critical"
        advice = "Declare regional public health emergency. Deploy intensive vector eradication and triage centers."
else:
    if predicted_cases < 6:
        risk_label = "LOW (Baseline Endemic)"
        risk_class = "risk-low"
        advice = "Routine river basin monitoring. Low vector activity."
    elif predicted_cases < 15:
        risk_label = "MODERATE (Elevated Transmission)"
        risk_class = "risk-mod"
        advice = "Inspect water storage drums and encourage domestic bed net usage."
    elif predicted_cases < 30:
        risk_label = "HIGH (Outbreak Likely)"
        risk_class = "risk-high"
        advice = "Active larvicidal treatment of municipal water vessels and clinical preparedness."
    else:
        risk_label = "CRITICAL (Severe Epidemic Spike)"
        risk_class = "risk-critical"
        advice = "Community-wide eradication campaign and emergency medical supply distribution."

# -------------------------------------------------------------
# Main Dashboard Layout
# -------------------------------------------------------------
col1, col2, col3 = st.columns([1.3, 1.2, 1.5])

with col1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown("### 🔮 Predicted Cases")
    st.markdown(f"<h1 style='color: #2B6CB0; font-size: 3.4rem; margin: 0;'>{predicted_cases:.1f}</h1>", unsafe_allow_html=True)
    st.write(f"**Expected Weekly Dengue Infections** ({city_code.upper()})")
    diff = predicted_cases - baseline_cases
    st.caption(f"{diff:+.1f} cases vs. training median ({baseline_cases:.0f})")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown("### ⚠️ Epidemic Risk Status")
    st.markdown(f'<div class="risk-badge {risk_class}">{risk_label}</div>', unsafe_allow_html=True)
    st.write("")
    st.write(f"**Current Model:** `{model_name}`")
    st.write(f"**Target Season:** Week {week_val} of 52")
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="metric-card" style="text-align: left;">', unsafe_allow_html=True)
    st.markdown("### 📋 Public Health Action")
    st.info(advice)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# -------------------------------------------------------------
# Interactive Tabs: Visualizations & Analysis
# -------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Out-of-Sample Test Forecast",
    "🎯 Environmental Feature Drivers",
    "📊 City Climate Profiles (EDA)",
    "📖 Model Benchmark & Metrics"
])

with tab1:
    st.subheader(f"Test Set Prediction Trajectory ({'San Juan' if city_code == 'sj' else 'Iquitos'})")
    st.write("Evaluating the model on the chronological 20% test holdout (no lookahead leakage):")
    
    test_dates = city_info[city_code]["test_df"]["week_start_date"]
    actual_test = city_info[city_code]["test_df"]["total_cases"]
    
    # Predict on entire test set
    X_test_all = city_info[city_code]["test_df"][feature_cols]
    model_preds_all = np.clip(np.expm1(selected_model.predict(X_test_all)), 0, None)
    
    chart_df = pd.DataFrame({
        "Actual Cases": actual_test.values,
        f"{model_name} Forecast": model_preds_all,
        "Median Baseline": baseline_cases
    }, index=test_dates)
    
    st.line_chart(chart_df, color=["#222222", "#d62728", "#888888"], height=380)

with tab2:
    st.subheader(f"Top Weather Predictors for {'San Juan' if city_code == 'sj' else 'Iquitos'}")
    st.write("Ranking environmental features by Gini importance from Random Forest ensemble:")
    
    rf_model = models_dict[city_code]["Random Forest"]
    imp = pd.Series(rf_model.feature_importances_, index=feature_cols).nlargest(12)
    
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(imp)))
    imp_sorted = imp.sort_values()
    ax.barh(range(len(imp_sorted)), imp_sorted.values, color=colors, edgecolor="#2d3748", height=0.65)
    ax.set_yticks(range(len(imp_sorted)))
    ax.set_yticklabels(imp_sorted.index, fontsize=9.5)
    ax.set_xlabel("Feature Importance Score (Impurity Reduction)", fontsize=10)
    ax.set_title(f"Top 12 Features - {city_choice.split('(')[0]}", fontweight="bold", fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with tab3:
    st.subheader("Historical Weather & Outbreak Comparison")
    colA, colB = st.columns(2)
    with colA:
        st.write("**Exploratory Data Analysis Overview:**")
        if os.path.exists("dengue_eda_overview.png"):
            st.image("dengue_eda_overview.png", use_container_width=True)
    with colB:
        st.write("**Epidemiological Context:**")
        st.markdown("""
        * **Mosquito Life Cycle Delay**: Eggs take 7-10 days to reach adult stage in standing water pools after rainfall.
        * **Extrinsic Incubation Period (EIP)**: After a female mosquito ingests infected human blood, the dengue virus requires 8 to 12 days to replicate and migrate to the salivary glands.
        * **Reporting Lag**: From mosquito bite to fever onset (4-7 days) plus clinical visit and laboratory confirmation (1-2 weeks).
        * **Total Delay**: Weather events typically peak **4 to 12 weeks** before hospital case registrations spike.
        """)

with tab4:
    st.subheader("Benchmark Comparison: Baseline vs. Tuned Models vs. LSTM")
    
    summary_data = [
        {"City": "Iquitos (iq)", "Model": "Median Baseline", "MAE": "7.11", "RMSE": "12.39", "Architecture": "Naive Benchmark"},
        {"City": "Iquitos (iq)", "Model": "Ridge (log-target)", "MAE": "6.89", "RMSE": "12.22", "Architecture": "Linear L2"},
        {"City": "Iquitos (iq)", "Model": "Tuned Random Forest", "MAE": "6.99", "RMSE": "12.61", "Architecture": "Ensemble (350 trees)"},
        {"City": "Iquitos (iq)", "Model": "Tuned XGBoost", "MAE": "6.89", "RMSE": "12.56", "Architecture": "Gradient Boosted"},
        {"City": "Iquitos (iq)", "Model": "PyTorch 2-Layer LSTM", "MAE": "6.89", "RMSE": "12.25", "Architecture": "Recurrent Sequence NN"},
        {"City": "San Juan (sj)", "Model": "Median Baseline", "MAE": "20.32", "RMSE": "31.53", "Architecture": "Naive Benchmark"},
        {"City": "San Juan (sj)", "Model": "Ridge (log-target)", "MAE": "17.52", "RMSE": "30.22", "Architecture": "Linear L2"},
        {"City": "San Juan (sj)", "Model": "Tuned Random Forest", "MAE": "16.62", "RMSE": "29.31", "Architecture": "Ensemble (350 trees)"},
        {"City": "San Juan (sj)", "Model": "Tuned XGBoost", "MAE": "16.47", "RMSE": "30.28", "Architecture": "Gradient Boosted"},
        {"City": "San Juan (sj)", "Model": "PyTorch 2-Layer LSTM", "MAE": "16.04", "RMSE": "27.65", "Architecture": "Recurrent Sequence NN (Best Overall)"},
    ]
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True)

st.markdown("---")
st.caption("Dengue Outbreak Predictor | Machine Learning Class Project | Built with Streamlit, Scikit-Learn, XGBoost & PyTorch")
