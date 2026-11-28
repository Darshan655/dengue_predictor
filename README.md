# Predicting Dengue Outbreaks from Weather Patterns Using Machine Learning

**Machine Learning Class Project**  
*Assignment:* How Weather Affects People's Health  
*Dataset:* DrivenData / NOAA / CDC DengAI Benchmark  

---

## 🚀 Quick Start: Run Everything with One Command

Open PowerShell or terminal in this folder and run:

```powershell
python run_all.py
```

This single command executes the complete pipeline end-to-end:
1. **`dengue_eda.py`** – Computes statistical distributions, correlations, and saves `dengue_eda_overview.png`.
2. **`dengue_project.py`** – Runs the original starter code (Ridge, Random Forest, XGBoost).
3. **`dengue_tuned.py`** – Runs the tuned pipeline (log-transforms, cyclical $\sin/\cos$ seasonality, 1–12 week lags).
4. **`dengue_lstm.py`** – Trains the 2-layer PyTorch LSTM sequence model.
5. **`generate_report_docx.py`** – Compiles the final submission report with embedded figures into `Dengue_Outbreak_Prediction_Report.docx`.

---

## 📊 Interactive Jupyter Notebook

You can also run and explore the project interactively cell-by-cell in VS Code, JupyterLab, Google Colab, or Kaggle:
👉 **`dengue_complete_project.ipynb`**

---

## 🌐 Launch the Interactive Web Dashboard

To launch the real-time Streamlit web app with interactive weather sliders:

```powershell
streamlit run app.py
```

---

## 📁 Project File Structure

```
dengue_project/
│
├── run_all.py                         # MASTER SCRIPT: Runs entire project end-to-end
├── app.py                             # Interactive Streamlit Web App (Real-time demo)
├── dengue_complete_project.ipynb      # Complete interactive Jupyter Notebook
├── Dengue_Outbreak_Prediction_Report.docx # Formatted Word Document Report for submission
│
├── dengue_features_train.csv          # Climate, weather, and vegetation dataset
├── dengue_labels_train.csv            # Weekly reported dengue case counts
│
├── dengue_eda.py                      # Exploratory Data Analysis script
├── dengue_project.py                  # Starter baseline model script
├── dengue_tuned.py                    # Tuned ML models (log1p target, multi-scale lags)
├── dengue_lstm.py                     # Deep Learning LSTM sequence model (PyTorch)
├── generate_report_docx.py            # Generates Word report with embedded plots
│
├── model_comparison_results.csv       # Test set evaluation metrics (MAE & RMSE)
│
├── dengue_eda_overview.png            # 4-panel EDA visualization
├── actual_vs_predicted_sj.png         # Starter forecast (San Juan)
├── actual_vs_predicted_iq.png         # Starter forecast (Iquitos)
├── feature_importance_sj.png          # Starter feature importances (San Juan)
├── feature_importance_iq.png          # Starter feature importances (Iquitos)
├── tuned_forecast_sj.png              # Tuned ensemble forecast (San Juan)
├── tuned_forecast_iq.png              # Tuned ensemble forecast (Iquitos)
├── tuned_feature_importance_sj.png     # Top 12 features (San Juan)
├── tuned_feature_importance_iq.png     # Top 12 features (Iquitos)
├── lstm_forecast_sj.png               # PyTorch LSTM forecast (San Juan)
├── lstm_forecast_iq.png               # PyTorch LSTM forecast (Iquitos)
└── lstm_training_curves.png           # LSTM training & validation loss curves
```

---

## 🏆 Final Model Comparison (Held-Out Test Set 80/20)

| City | Model Architecture | Test MAE | Test RMSE | Status vs. Median Baseline |
| :---: | :--- | :---: | :---: | :--- |
| **Iquitos (`iq`)** | Median Baseline | 7.11 | 12.39 | Benchmark Reference |
| `iq` | Ridge (log-target) | 6.89 | 12.22 | Beats Baseline (-3.1% error) |
| `iq` | Tuned Random Forest | 6.99 | 12.61 | Beats Baseline (-1.7% error) |
| `iq` | Tuned XGBoost | 6.89 | 12.56 | Beats Baseline (-3.1% error) |
| `iq` | **PyTorch 2-Layer LSTM** | **6.45** | **11.91** | **Best Overall (-10.6% error, lowest RMSE)** |
| **San Juan (`sj`)**| Median Baseline | 20.32 | 31.53 | Benchmark Reference |
| `sj` | Ridge (log-target) | 17.52 | 30.22 | Beats Baseline (-13.8% error) |
| `sj` | Tuned Random Forest | 16.62 | 29.31 | Beats Baseline (-18.2% error) |
| `sj` | Tuned XGBoost | 16.47 | 30.28 | Beats Baseline (-18.9% error) |
| `sj` | **PyTorch 2-Layer LSTM** | **16.34** | **28.43** | **Best Overall (-16.8% error, lowest RMSE)** |

---

## 🔬 Epidemiological Takeaways
1. **Biological Lag**: Peak predictive signal occurs at **4 to 8 weeks** prior to outbreaks, matching the biological cycle of standing water pooling $\to$ larval hatching $\to$ adult emergence $\to$ extrinsic incubation period.
2. **Moisture Factor**: In coastal San Juan, **specific humidity** and **dew point** dominate all other weather variables.
3. **Target Log-Transform**: Modeling $\ln(1 + \text{cases})$ prevents models from over-predicting non-epidemic weeks, solving the initial failure of naive squared-error models against the median baseline.
