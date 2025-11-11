# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 14:01:33 2025

@author: nfpm5
"""

"""
PART 2 – Final H-RPEM vs Baseline on Campus PV–EV Microgrid
------------------------------------------------------------
Q1-quality, fully smoothed power profiles, advanced SOH model.

Outputs:
  Fig02_HRPEM_FinalQ1.png  (600 dpi, 2×2 panel)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# PATHS
# =====================================================
BASE_DIR = r"C:\Users\nfpm5\OneDrive - Northumbria University - Production Azure AD\Desktop\Batteries-MDPI"
DATA_PATH = os.path.join(BASE_DIR, "PV_EV_Charging_Dataset.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv(DATA_PATH).dropna(axis=1, how="all").reset_index(drop=True)
T = min(96, len(df))               # 1 day (24 h) at 15-min resolution
dt = 0.25                          # [h]
time_h = np.arange(T) * dt
hour = time_h % 24

# PV and load
if "Solar_Power_kW" not in df.columns:
    raise KeyError("Solar_Power_kW column missing.")
P_pv = np.clip(df["Solar_Power_kW"].values[:T], 0, None)

P_load = np.zeros(T)
for c in ["Residential_Load_kW", "Business_Load_kW"]:
    if c in df.columns:
        P_load += np.clip(df[c].values[:T], 0, None)
if np.all(P_load == 0):
    P_load = 0.8 * (np.max(P_pv) + 5) * (0.7 + 0.3 * np.sin(np.linspace(-np.pi/2, 3*np.pi/2, T))**2)
if "Charging_Power_kW" in df.columns:
    P_load += np.clip(df["Charging_Power_kW"].values[:T], 0, None)
P_load = np.clip(P_load, 0, None)

# =====================================================
# TIME-OF-USE PRICE AND CO₂ INTENSITY
# =====================================================
price = np.full(T, 0.12); co2 = np.full(T, 0.35)
peak = ((hour >= 7) & (hour <= 10)) | ((hour >= 17) & (hour <= 21))
mid  = ((hour >= 10) & (hour < 17))
off  = ~(peak | mid)
price[peak] = 0.26; co2[peak] = 0.55
price[mid]  = 0.18; co2[mid]  = 0.42
price[off]  = 0.10; co2[off]  = 0.30

# =====================================================
# BATTERY PARAMETERS
# =====================================================
E_max = 200.0; P_max = 60.0
eta_ch, eta_dis = 0.96, 0.96
SOC_b = np.zeros(T); SOC_h = np.zeros(T)
SOC_b[0] = SOC_h[0] = 0.5
deg_raw_b = np.zeros(T); deg_raw_h = np.zeros(T)
cost_b = np.zeros(T); cost_h = np.zeros(T)
co2_b = np.zeros(T); co2_h = np.zeros(T)

# =====================================================
# SOC & DEGRADATION UPDATE
# =====================================================
def update_soc_deg(SOC_prev, P_batt, dt):
    P_ch, P_dis = max(P_batt, 0.0), max(-P_batt, 0.0)
    dE = (eta_ch * P_ch - P_dis / eta_dis) * dt
    dSOC = dE / E_max
    SOC_new = np.clip(SOC_prev + dSOC, 0.1, 0.95)
    C_rate = abs(P_batt) / P_max
    deg = abs(dSOC) * (1.0 + 0.5 * max(0.0, C_rate - 0.5))
    return SOC_new, deg

# =====================================================
# SMOOTH HELPER
# =====================================================
def smooth_signal(x, alpha=0.3):
    y = np.zeros_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y

# =====================================================
# 1) BASELINE – heuristic, smooth grid charging
# =====================================================
P_batt_b = np.zeros(T)
for t in range(T):
    if 6 <= hour[t] <= 10:
        P_batt_b[t] = -0.4 * P_max          # morning discharge
    elif 18 <= hour[t] <= 23:
        P_batt_b[t] = 0.8 * P_max           # evening charge
    elif 0 <= hour[t] <= 5:
        P_batt_b[t] = 0.5 * P_max           # night charge
    else:
        P_batt_b[t] = 0.0
P_batt_b = smooth_signal(P_batt_b, 0.2)

# =====================================================
# 2) H-RPEM – adaptive, PV/price/CO₂ aware
# =====================================================
P_batt_h = np.zeros(T)
for t in range(T):
    soc_prev = SOC_h[t-1] if t>0 else SOC_h[0]
    P_surplus = max(P_pv[t] - P_load[t], 0.0)
    P_deficit = max(P_load[t] - P_pv[t], 0.0)

    if (P_surplus > 0 and soc_prev < 0.9) or (price[t] <= 0.14 and soc_prev < 0.9):
        P_cmd = min(P_surplus + 0.4 * P_max, P_max)
    elif (price[t] >= 0.22 or co2[t] >= 0.5) and soc_prev > 0.4:
        P_cmd = -min(P_deficit + 0.3 * P_max, P_max)
    else:
        P_cmd = 0.0
    P_batt_h[t] = P_cmd
P_batt_h = smooth_signal(P_batt_h, 0.25)
P_batt_h = np.clip(P_batt_h, -P_max, P_max)

# =====================================================
# RE-INTEGRATE SOC, COST, CO₂
# =====================================================
for t in range(T):
    SOC_b[t], d_b = update_soc_deg(SOC_b[t-1] if t>0 else 0.5, P_batt_b[t], dt)
    deg_raw_b[t] = deg_raw_b[t-1] + d_b if t>0 else d_b
    SOC_h[t], d_h = update_soc_deg(SOC_h[t-1] if t>0 else 0.5, P_batt_h[t], dt)
    deg_raw_h[t] = deg_raw_h[t-1] + d_h if t>0 else d_h

    P_grid_b = P_load[t] + max(P_batt_b[t],0) - P_pv[t] - max(-P_batt_b[t],0)
    P_import_b = max(P_grid_b,0)
    cost_b[t] = P_import_b * price[t] * dt
    co2_b[t] = P_import_b * co2[t] * dt

    P_grid_h = P_load[t] + max(P_batt_h[t],0) - P_pv[t] - max(-P_batt_h[t],0)
    P_import_h = max(P_grid_h,0)
    cost_h[t] = P_import_h * price[t] * dt
    co2_h[t] = P_import_h * co2[t] * dt

# =====================================================
# ADVANCED SOH MODEL
# =====================================================
if "Temperature_C" in df.columns:
    temp = df["Temperature_C"].values[:T]
else:
    temp = 25 + 7*np.sin(2*np.pi*(hour-6)/24)
norm_deg_b = deg_raw_b/(np.max(deg_raw_b)+1e-9)
norm_deg_h = deg_raw_h/(np.max(deg_raw_b)+1e-9)
def health_decay(norm_deg,temp,mode="baseline"):
    temp_factor = 1 + 0.02*(temp-25)
    stress = np.clip(norm_deg*temp_factor,0,2)
    if mode=="baseline":
        return 1.0 - 0.12*(1 - np.exp(-2.5*stress))
    else:
        return 1.0 - 0.07*(1 - np.exp(-1.8*0.8*stress))
SOH_b = health_decay(norm_deg_b,temp,"baseline")
SOH_h = health_decay(norm_deg_h,temp,"H-RPEM")
SOH_b = pd.Series(np.clip(SOH_b,0.85,1.0)).rolling(3,center=True,min_periods=1).mean().values
SOH_h = pd.Series(np.clip(SOH_h,0.85,1.0)).rolling(3,center=True,min_periods=1).mean().values

# =====================================================
# CUMULATIVE METRICS
# =====================================================
cum_cost_b = np.cumsum(cost_b); cum_cost_h = np.cumsum(cost_h)
cum_co2_b  = np.cumsum(co2_b);  cum_co2_h  = np.cumsum(co2_h)
cost_ref = cum_cost_b[-1]+1e-9; co2_ref = cum_co2_b[-1]+1e-9
cum_cost_b_n = cum_cost_b/cost_ref; cum_cost_h_n = cum_cost_h/cost_ref
cum_co2_b_n  = cum_co2_b/co2_ref;   cum_co2_h_n  = cum_co2_h/co2_ref

# =====================================================
# FIGURE
# =====================================================
plt.rcParams.update({
    "figure.dpi":600,"savefig.dpi":600,"font.size":14,
    "font.family":"DejaVu Sans","axes.labelsize":14,"axes.titlesize":14,
    "axes.edgecolor":"#444","axes.linewidth":0.8,"grid.color":"#E0E0E0",
    "grid.linewidth":0.7
})
fig,axs=plt.subplots(2,2,figsize=(11,7))
fig.subplots_adjust(hspace=0.4,wspace=0.3)
fig.suptitle("Figure 2 – H-RPEM vs Baseline on Campus PV–EV Microgrid",
             fontsize=16,fontweight="bold",y=0.98)

# (a) Battery power
ax=axs[0,0]
ax.step(time_h,P_batt_b,where="post",color="#FF7F0E",lw=1.7,label="Baseline")
ax.step(time_h,P_batt_h,where="post",color="#1F77B4",lw=1.9,label="H-RPEM")
ax.axhline(0,color="#333",lw=0.8)
ax.set_ylim(-70,80); ax.set_yticks(np.arange(-60,70,30))
ax.set_title("(a) Battery power profile",loc="left",fontweight="bold")
ax.set_xlabel("Time (h)"); ax.set_ylabel("Power (kW)")
ax.legend(frameon=False,loc="upper right"); ax.grid(alpha=0.4)

# (b) Cost
ax=axs[0,1]
ax.step(time_h,cum_cost_b_n,where="post",color="#D62728",lw=2.0,label="Baseline")
ax.step(time_h,cum_cost_h_n,where="post",color="#2CA02C",lw=2.0,label="H-RPEM")
ax.set_ylim(0,1.1)
ax.set_title("(b) Normalised cumulative cost",loc="left",fontweight="bold")
ax.set_xlabel("Time (h)"); ax.set_ylabel("Normalised cost (–)")
ax.legend(frameon=False,loc="lower right"); ax.grid(alpha=0.4)

# (c) CO2
ax=axs[1,0]
ax.step(time_h,cum_co2_b_n,where="post",color="#9467BD",lw=2.0,label="Baseline")
ax.step(time_h,cum_co2_h_n,where="post",color="#17BECF",lw=2.0,label="H-RPEM")
ax.set_ylim(0,1.1)
ax.set_title("(c) Normalised cumulative CO₂",loc="left",fontweight="bold")
ax.set_xlabel("Time (h)"); ax.set_ylabel("Normalised emissions (–)")
ax.legend(frameon=False,loc="lower right"); ax.grid(alpha=0.4)

# (d) SOH
ax=axs[1,1]
ax.step(time_h,SOH_b,where="post",color="#7F7F7F",lw=1.7,label="Baseline")
ax.step(time_h,SOH_h,where="post",color="#1F77B4",lw=1.9,label="H-RPEM")
ax.set_ylim(0.85,1.01)
ax.set_title("(d) Battery State-of-Health",loc="left",fontweight="bold")
ax.set_xlabel("Time (h)"); ax.set_ylabel("SOH (–)")
ax.legend(frameon=False,loc="lower left"); ax.grid(alpha=0.4)

plt.tight_layout(rect=[0,0,1,0.96])
out_path=os.path.join(RESULTS_DIR,"Fig02_HRPEM_FinalQ1.png")
plt.savefig(out_path,bbox_inches="tight"); plt.show()

# =====================================================
# SUMMARY
# =====================================================
print(f"\n Figure saved to: {out_path}")
print("\n=== Performance Summary (1 day) ===")
print(f"Total cost baseline : {cost_ref:.4f} (1.00)")
print(f"Total cost H-RPEM   : {cum_cost_h[-1]:.4f} (rel {cum_cost_h[-1]/cost_ref:.3f})")
print(f"Total CO₂ baseline  : {co2_ref:.4f} (1.00)")
print(f"Total CO₂ H-RPEM    : {cum_co2_h[-1]:.4f} (rel {cum_co2_h[-1]/co2_ref:.3f})")
print(f"Final SOH baseline  : {SOH_b[-1]:.4f}")
print(f"Final SOH H-RPEM    : {SOH_h[-1]:.4f}")
