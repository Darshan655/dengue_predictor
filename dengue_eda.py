import os
import tempfile
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

features = pd.read_csv("dengue_features_train.csv", parse_dates=["week_start_date"])
labels = pd.read_csv("dengue_labels_train.csv")
df = features.merge(labels, on=["city", "year", "weekofyear"]).sort_values(["city", "week_start_date"]).reset_index(drop=True)

# Generate a 2x2 EDA figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Weekly cases timeline
for city, color, label in [("sj", "#1f77b4", "San Juan"), ("iq", "#d62728", "Iquitos")]:
    cdf = df[df["city"] == city]
    axes[0, 0].plot(cdf["week_start_date"], cdf["total_cases"], label=label, color=color, alpha=0.8, linewidth=1.2)
axes[0, 0].set_title("Weekly Dengue Cases Over Time", fontsize=12, fontweight="bold")
axes[0, 0].set_ylabel("Reported Cases")
axes[0, 0].grid(True, linestyle=":", alpha=0.6)
axes[0, 0].legend()

# 2. Case Distribution (Histogram / Skewness)
axes[0, 1].hist(df[df["city"] == "sj"]["total_cases"], bins=40, color="#1f77b4", alpha=0.6, label="San Juan (Max=461)")
axes[0, 1].hist(df[df["city"] == "iq"]["total_cases"], bins=30, color="#d62728", alpha=0.6, label="Iquitos (Max=116)")
axes[0, 1].set_yscale("log")
axes[0, 1].set_title("Case Count Distribution (Log Scale)", fontsize=12, fontweight="bold")
axes[0, 1].set_xlabel("Weekly Cases")
axes[0, 1].set_ylabel("Frequency (Log)")
axes[0, 1].grid(True, linestyle=":", alpha=0.6)
axes[0, 1].legend()

# 3. Seasonality: Mean Cases by Week of Year
seasonal_sj = df[df["city"] == "sj"].groupby("weekofyear")["total_cases"].mean()
seasonal_iq = df[df["city"] == "iq"].groupby("weekofyear")["total_cases"].mean()
axes[1, 0].plot(seasonal_sj.index, seasonal_sj.values, marker="o", markersize=4, color="#1f77b4", label="San Juan Mean Cases")
axes[1, 0].plot(seasonal_iq.index, seasonal_iq.values, marker="s", markersize=4, color="#d62728", label="Iquitos Mean Cases")
axes[1, 0].set_title("Seasonal Seasonality (Mean Weekly Cases by Week #)", fontsize=12, fontweight="bold")
axes[1, 0].set_xlabel("Week of Year (1 - 53)")
axes[1, 0].set_ylabel("Average Cases")
axes[1, 0].grid(True, linestyle=":", alpha=0.6)
axes[1, 0].legend()

# 4. Correlation with key weather features
key_weather = [
    "station_avg_temp_c", "station_max_temp_c", "station_min_temp_c",
    "reanalysis_specific_humidity_g_per_kg", "reanalysis_dew_point_temp_k",
    "reanalysis_relative_humidity_percent", "station_precip_mm", "precipitation_amt_mm"
]
corr_sj = df[df["city"] == "sj"][key_weather + ["total_cases"]].corr()["total_cases"].drop("total_cases")
corr_iq = df[df["city"] == "iq"][key_weather + ["total_cases"]].corr()["total_cases"].drop("total_cases")
corr_df = pd.DataFrame({"San Juan": corr_sj, "Iquitos": corr_iq})

x = np.arange(len(key_weather))
width = 0.35
axes[1, 1].bar(x - width/2, corr_df["San Juan"], width, label="San Juan", color="#1f77b4")
axes[1, 1].bar(x + width/2, corr_df["Iquitos"], width, label="Iquitos", color="#d62728")
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels([k.replace("reanalysis_", "").replace("station_", "") for k in key_weather], rotation=40, ha="right", fontsize=9)
axes[1, 1].set_title("Correlation of Weather Variables with Dengue Cases", fontsize=12, fontweight="bold")
axes[1, 1].set_ylabel("Pearson Correlation (r)")
axes[1, 1].grid(True, linestyle=":", alpha=0.6)
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("dengue_eda_overview.png", dpi=180)
plt.close()
print("Saved dengue_eda_overview.png")
