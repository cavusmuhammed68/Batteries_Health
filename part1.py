"""
Figure 1 – Smoothed Energy Dynamics for PV–EV Campus
----------------------------------------------------
Clean, smoothed and publication-ready 2×2 figure.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# =====================================================
# PATHS
# =====================================================
BASE_DIR = r"C:\Users\nfpm5\OneDrive - Northumbria University - Production Azure AD\Desktop\Batteries-MDPI"
DATA_PATH = os.path.join(BASE_DIR, "PV_EV_Charging_Dataset.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# =====================================================
# LOAD & PREPROCESS
# =====================================================
df = pd.read_csv(DATA_PATH)
df = df.dropna(axis=1, how="all")  # remove empty columns
df = df.reset_index(drop=True)

# find a time-like column
time_col = next((c for c in df.columns if "time" in c.lower()), None)
if time_col:
    try:
        df["Time"] = pd.to_datetime(df[time_col])
    except:
        df["Time"] = np.arange(len(df))
else:
    df["Time"] = np.arange(len(df))

# =====================================================
# SELECT COLUMNS & NORMALISE
# =====================================================
features = [c for c in [
    "Solar_Power_kW",
    "Solar_Irradiance_Wm2",
    "Residential_Load_kW",
    "Business_Load_kW",
    "Charging_Power_kW",
    "Num_EVs_Charging"
] if c in df.columns]

scaler = MinMaxScaler()
df_scaled = df.copy()
df_scaled[features] = scaler.fit_transform(df_scaled[features])

# Rolling mean (smoothing)
window = max(10, len(df_scaled)//200)
df_smooth = df_scaled.copy()
df_smooth[features] = df_scaled[features].rolling(window, min_periods=1, center=True).mean()

# =====================================================
# STYLE
# =====================================================
plt.rcParams.update({
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "font.size": 13,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": "Helvetica",
})

fig, axs = plt.subplots(2, 2, figsize=(11, 7))
fig.subplots_adjust(hspace=0.4, wspace=0.28)
fig.suptitle("Figure 1 – Smoothed Energy Dynamics of PV–EV Campus Microgrid", fontsize=15, fontweight="bold", y=0.98)

x = np.arange(len(df_smooth))

# -----------------------------------------------------
# (a) PV generation vs irradiance (STAIRS)
# -----------------------------------------------------
ax = axs[0, 0]
if "Solar_Power_kW" in df_smooth.columns:
    ax.step(x, df_smooth["Solar_Power_kW"], color="#2C7BB6", lw=2.5, where='mid', label="PV Power")
if "Solar_Irradiance_Wm2" in df_smooth.columns:
    ax.step(x, df_smooth["Solar_Irradiance_Wm2"], color="#FDAE61", lw=2.5, where='mid', label="Irradiance")
ax.set_title("(a) Solar generation dynamics", loc="left", fontweight="bold")
ax.set_xlabel("Time index")
ax.set_ylabel("Normalised value")
ax.legend(frameon=False)
ax.grid(alpha=0.3)

# -----------------------------------------------------
# (b) Load profiles (STAIRS)
# -----------------------------------------------------
ax = axs[0, 1]
if "Residential_Load_kW" in df_smooth.columns:
    ax.step(x, df_smooth["Residential_Load_kW"], color="#D7191C", lw=2.5, where='mid', label="Residential")
if "Business_Load_kW" in df_smooth.columns:
    ax.step(x, df_smooth["Business_Load_kW"], color="#1A9641", lw=2.5, where='mid', label="Business")
ax.set_title("(b) Load demand profiles", loc="left", fontweight="bold")
ax.set_xlabel("Time index")
ax.set_ylabel("Normalised load")
ax.legend(frameon=False)
ax.grid(alpha=0.3)

# -----------------------------------------------------
# (c) EV fleet charging (STAIRS)
# -----------------------------------------------------
ax = axs[1, 0]
yname = "Num_EVs_Charging" if "Num_EVs_Charging" in df_smooth.columns else "Charging_Power_kW"
if yname in df_smooth.columns:
    ax.step(x, df_smooth[yname], color="#542788", lw=2.5, where='mid')
ax.set_title("(c) EV charging behaviour", loc="left", fontweight="bold")
ax.set_xlabel("Time index")
ax.set_ylabel("Normalised activity")
ax.grid(alpha=0.3)


# -----------------------------------------------------
# (d) PV efficiency correlation
# -----------------------------------------------------
ax = axs[1, 1]
if "Solar_Power_kW" in df_smooth.columns and "Solar_Irradiance_Wm2" in df_smooth.columns:
    ax.scatter(df_smooth["Solar_Irradiance_Wm2"], df_smooth["Solar_Power_kW"],
               s=10, alpha=0.6, color="#2C7BB6", edgecolors="none")
    ax.set_xlabel("Normalised irradiance")
    ax.set_ylabel("Normalised PV power")
ax.set_title("(d) PV efficiency correlation", loc="left", fontweight="bold")
ax.grid(alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out_path = os.path.join(RESULTS_DIR, "Fig01_Smoothed_EnergyDynamics.png")
plt.savefig(out_path, dpi=600)
plt.close()
print(f" Figure saved at: {out_path}")
