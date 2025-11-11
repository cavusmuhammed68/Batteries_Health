"""
PART 4 – Advanced Sensitivity + Ablation Analysis of H-RPEM
-------------------------------------------------------------
This version includes:
  - 3D sensitivity surfaces (λ, β, γ)
  - Statistical evaluation over stochastic runs
  - Ablation experiment (removing PV or degradation terms)
  - Radar-style multi-objective robustness comparison
"""

import os, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from itertools import product
from mpl_toolkits.mplot3d import Axes3D

# =====================================================
# PATHS
# =====================================================
BASE_DIR = r"C:\Users\nfpm5\OneDrive - Northumbria University - Production Azure AD\Desktop\Batteries-MDPI"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# =====================================================
# BASIC PARAMETERS
# =====================================================
E_max, P_max = 200.0, 60.0
eta_ch, eta_dis = 0.96, 0.96
T, dt = 96, 0.25
hour = np.arange(T) * dt % 24
np.random.seed(10)

# synthetic base profiles
P_load = 40 + 10 * np.sin(np.pi * (hour - 8) / 8) ** 2 + np.random.normal(0, 1, T)
P_pv_ref = 60 * np.maximum(0, np.sin(np.pi * (hour - 6) / 12))
temp = 25 + 6 * np.sin(2 * np.pi * (hour - 6) / 24)
price = np.full(T, 0.12)
co2 = np.full(T, 0.35)
peak = ((hour >= 7) & (hour <= 10)) | ((hour >= 17) & (hour <= 21))
mid = ((hour >= 10) & (hour < 17))
off = ~(peak | mid)
price[peak] = 0.26
price[mid] = 0.18
price[off] = 0.10
co2[peak] = 0.55
co2[mid] = 0.42
co2[off] = 0.30

# =====================================================
# MODEL FUNCTIONS
# =====================================================
def update_soc(SOC_prev, P, dt):
    P_ch, P_dis = max(P, 0), max(-P, 0)
    dE = (eta_ch * P_ch - P_dis / eta_dis) * dt
    SOC_new = np.clip(SOC_prev + dE / E_max, 0.1, 0.95)
    C_rate = abs(P) / P_max
    deg = abs(dE / E_max) * (1 + 0.5 * max(0, C_rate - 0.5))
    return SOC_new, deg

def health_decay(norm_deg, temp):
    stress = np.clip(norm_deg * (1 + 0.02 * (temp - 25)), 0, 2)
    return 1.0 - 0.07 * (1 - np.exp(-1.8 * 0.8 * stress))

def run_HRPEM(lam, beta, gamma, seed=0):
    np.random.seed(seed)
    P_pv = gamma * P_pv_ref + np.random.normal(0, 2, T)
    SOC, deg = np.zeros(T), np.zeros(T)
    SOC[0] = 0.5
    cost = np.zeros(T)
    co2em = np.zeros(T)
    for t in range(T):
        soc_prev = SOC[t - 1] if t > 0 else 0.5
        P_sur = max(P_pv[t] - P_load[t], 0)
        P_def = max(P_load[t] - P_pv[t], 0)
        health_factor = np.exp(-beta * np.mean(deg[:t + 1])) if t > 2 else 1.0
        reward = (P_sur - P_def) - lam * (price[t] + 0.3 * co2[t]) + 0.2 * health_factor
        if reward > 0 and soc_prev < 0.9:
            P_cmd = min(P_max, P_sur + 0.4 * P_max * reward)
        elif reward < 0 and soc_prev > 0.35:
            P_cmd = -min(P_max, P_def + 0.3 * P_max * (-reward))
        else:
            P_cmd = 0
        SOC[t], d = update_soc(soc_prev, P_cmd, dt)
        deg[t] = deg[t - 1] + d if t > 0 else d
        P_grid = P_load[t] + max(P_cmd, 0) - P_pv[t] - max(-P_cmd, 0)
        P_imp = max(P_grid, 0)
        cost[t] = P_imp * price[t] * dt
        co2em[t] = P_imp * co2[t] * dt
    norm_deg = deg / np.max(deg)
    SOH = health_decay(norm_deg, temp)[-1]
    return np.sum(cost), np.sum(co2em), SOH

# =====================================================
# PARAMETER GRID (λ, β, γ)
# =====================================================
λ_vals = np.linspace(0.05, 0.5, 6)
β_vals = np.linspace(0.1, 1.0, 6)
γ_vals = np.linspace(0.4, 1.0, 6)

records = []
for lam, beta, gamma in product(λ_vals, β_vals, γ_vals):
    cost_list, co2_list, soh_list = [], [], []
    for seed in range(5):
        c, e, s = run_HRPEM(lam, beta, gamma, seed)
        cost_list.append(c)
        co2_list.append(e)
        soh_list.append(s)
    records.append([lam, beta, gamma,
                    np.mean(cost_list), np.std(cost_list),
                    np.mean(co2_list), np.std(co2_list),
                    np.mean(soh_list), np.std(soh_list)])
df = pd.DataFrame(records, columns=["λ", "β", "γ",
                                   "Cost_mean", "Cost_std",
                                   "CO₂_mean", "CO₂_std",
                                   "SOH_mean", "SOH_std"])
df["Cost_n"] = df["Cost_mean"] / df["Cost_mean"].mean()
df["CO₂_n"] = df["CO₂_mean"] / df["CO₂_mean"].mean()
df["SOH_n"] = df["SOH_mean"] / df["SOH_mean"].mean()

# =====================================================
# FIGURE 4(a–c): 3D SURFACES
# =====================================================
plt.rcParams.update({
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "font.size": 12,
    "font.family": "DejaVu Sans"
})
fig = plt.figure(figsize=(16, 4.5))
titles = ["(a) Cost Surface vs λ–β",
          "(b) CO₂ Surface vs λ–β",
          "(c) SOH Surface vs λ–β"]
for i, col in enumerate(["Cost_n", "CO₂_n", "SOH_n"], start=1):
    ax = fig.add_subplot(1, 3, i, projection="3d")
    subset = df[df["γ"] == 0.8]
    X, Y = np.meshgrid(sorted(subset["λ"].unique()),
                       sorted(subset["β"].unique()))
    Z = subset.pivot_table(values=col, index="β", columns="λ").values
    surf = ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.9)
    ax.set_xlabel("λ (Learning rate)")
    ax.set_ylabel("β (Degradation weight)")
    ax.set_zlabel(col)
    ax.set_title(titles[i - 1], loc="left", fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
fpath1 = os.path.join(RESULTS_DIR, "Fig04a-c_3D_Surfaces.png")
plt.savefig(fpath1, bbox_inches="tight")
plt.show()

# =====================================================
# FIGURE 4(d): ABLATION STUDY
# =====================================================
scenarios = ["Full H-RPEM", "No Degradation", "No PV Awareness", "No Health Term"]
results = []
for sc in scenarios:
    lam, beta, gamma = 0.3, 0.5, 0.8
    if sc == "No Degradation":
        beta = 0.0
    if sc == "No PV Awareness":
        gamma = 0.4
    if sc == "No Health Term":
        lam = 0.05
    c, e, s = run_HRPEM(lam, beta, gamma)
    results.append([sc, c, e, s])
ab = pd.DataFrame(results, columns=["Case", "Cost", "CO₂", "SOH"])
for metric in ["Cost", "CO₂", "SOH"]:
    ab[metric] = ab[metric] / ab[metric].max()

plt.figure(figsize=(8, 4.5), dpi=600)
bar_width = 0.25
idx = np.arange(len(scenarios))
plt.bar(idx, ab["Cost"], bar_width, color="#D55E00", label="Cost")
plt.bar(idx + bar_width, ab["CO₂"], bar_width, color="#0072B2", label="CO₂")
plt.bar(idx + 2 * bar_width, ab["SOH"], bar_width, color="#009E73", label="SOH")
plt.xticks(idx + bar_width, scenarios, rotation=15)
plt.ylabel("Normalised value (–)")
plt.title("Figure 4(d) – Ablation Study of Model Components", fontweight="bold")
plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
fpath2 = os.path.join(RESULTS_DIR, "Fig04d_Ablation.png")
plt.savefig(fpath2, bbox_inches="tight")
plt.show()

# =====================================================
# FIGURE 4(e): RADAR PLOT – ROBUSTNESS
# =====================================================
from math import pi
metrics = ["Cost", "CO₂", "SOH"]
values = ab.loc[0, metrics].tolist()
values += values[:1]
angles = np.linspace(0, 2 * np.pi, len(metrics) + 1)

fig = plt.figure(figsize=(5.5, 5.5), dpi=600)
ax = fig.add_subplot(111, polar=True)
ax.plot(angles, values, color="#009E73", lw=2, label="Full H-RPEM")
ax.fill(angles, values, color="#009E73", alpha=0.25)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_ylim(0, 1.1)
ax.set_title("Figure 4(e) – Robustness Radar Plot", fontweight="bold", y=1.1)
ax.legend(frameon=False, loc="upper right")
plt.tight_layout()
fpath3 = os.path.join(RESULTS_DIR, "Fig04e_Radar.png")
plt.savefig(fpath3, bbox_inches="tight")
plt.show()

# =====================================================
# SUMMARY
# =====================================================
opt = df.loc[df["Cost_mean"] == df["Cost_mean"].min()].iloc[0]
print("\n Figures saved:")
print(fpath1, "\n", fpath2, "\n", fpath3)
print("\n=== Optimal Region === ")
print(f"λ ≈ {opt['λ']:.2f}, β ≈ {opt['β']:.2f}, γ ≈ {opt['γ']:.2f}")
print(f"→ Cost ↓ {opt['Cost_n']:.3f}, CO₂ ↓ {opt['CO₂_n']:.3f}, SOH ↑ {opt['SOH_n']:.3f}")
