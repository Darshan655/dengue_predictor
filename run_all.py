"""
Master Pipeline Runner: Predicting Dengue Outbreaks from Weather Patterns
Executes all project stages end-to-end:
  1. Data Loading & Preprocessing
  2. Exploratory Data Analysis (EDA)
  3. Baseline Starter Models (Ridge, Random Forest, XGBoost)
  4. Tuned Ensemble Pipeline (Target log-transform, cyclical harmonics, multi-scale lags)
  5. Deep Learning Extension (PyTorch 2-layer LSTM)
  6. Final Comparison Summary & Report Generation
"""

import sys
import os
import subprocess

def run_step(step_name, script_name):
    print("\n" + "="*70)
    print(f"  STEP: {step_name} ({script_name})")
    print("="*70)
    result = subprocess.run([sys.executable, script_name], capture_output=False)
    if result.returncode != 0:
        print(f"[ERROR] Step {script_name} failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    print(f"[SUCCESS] {step_name} completed successfully.")

if __name__ == "__main__":
    print("="*70)
    print("  DENGUE OUTBREAK PREDICTION: END-TO-END MASTER PIPELINE")
    print("="*70)

    # 1. Run EDA
    run_step("Exploratory Data Analysis", "dengue_eda.py")

    # 2. Run Baseline Starter Models
    run_step("Baseline Starter Models", "dengue_project.py")

    # 3. Run Tuned ML Models (Log-transform + Harmonics + Multi-scale Lags)
    run_step("Tuned Ensembles & Feature Engineering", "dengue_tuned.py")

    # 4. Run PyTorch LSTM Deep Learning Model
    run_step("PyTorch LSTM Deep Learning Sequence Model", "dengue_lstm.py")

    # 5. Generate Word Document Report
    run_step("Academic Report (.docx) Generation", "generate_report_docx.py")

    print("\n" + "="*70)
    print("  ALL STAGES COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("Generated Artifacts:")
    print("  - Dengue_Outbreak_Prediction_Report.docx (Full written report with tables and plots)")
    print("  - model_comparison_results.csv (Metrics table)")
    print("  - 9 PNG Visualizations (EDA, Forecasts, Feature Importances, Training Curves)")
    print("  - dengue_complete_project.ipynb (Interactive Jupyter Notebook)")
