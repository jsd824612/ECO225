import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Paths
# =========================
DATA_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_merged/merged_county_data.csv"
OUT_DIR   = "/Users/tianyu/Desktop/eco225-project-jsd824612/Figures"
os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# Helpers
# =========================
def winsorize(s, p=0.01):
    s = pd.to_numeric(s, errors="coerce")
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)

def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def add_trendline(ax, x, y, color="red", lw=2.8, ls="--"):
    """
    Fit OLS internally but only draw the fitted line.
    DO NOT display equation.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return
    b, a = np.polyfit(x, y, 1)  # y = b*x + a
    xgrid = np.linspace(x.min(), x.max(), 250)
    yhat  = b * xgrid + a
    ax.plot(xgrid, yhat, color=color, linewidth=lw, linestyle=ls)

# =========================
# Load
# =========================
df = pd.read_csv(DATA_PATH, dtype={"FIPS": str})

# Convert everything except id/name to numeric (fix "BDS as strings" issue)
id_cols = {"FIPS", "county_name"}
for c in df.columns:
    if c not in id_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# =========================
# Build working-age pop
# =========================
need_workingage = ["male_19to64_total", "female_19to64_total"]
missing = [c for c in need_workingage if c not in df.columns]
if missing:
    raise KeyError(f"Missing required columns for working-age pop: {missing}")

df["workingage_pop"] = df["male_19to64_total"] + df["female_19to64_total"]

# =========================
# Y: PPP jobs retained per 1,000 working-age
# =========================
if "PPP_JobsRetained" not in df.columns:
    raise KeyError("Missing PPP_JobsRetained in merged file")

df["Y_jobs_per_1k_workingage"] = (df["PPP_JobsRetained"] / df["workingage_pop"]) * 1000

# =========================
# X1: ESI working-age coverage rate (formal employment proxy)
# =========================
need_esi = ["male_19to64_with_esi", "female_19to64_with_esi"]
missing = [c for c in need_esi if c not in df.columns]
if missing:
    raise KeyError(f"Missing required ESI columns: {missing}")

df["x_esi_workingage_rate"] = (
    (df["male_19to64_with_esi"] + df["female_19to64_with_esi"]) / df["workingage_pop"]
)

# =========================
# X2 (你要的企业规模 proxy): log(emp/estabs)
# =========================
need_bds = ["emp", "estabs"]
missing = [c for c in need_bds if c not in df.columns]
if missing:
    raise KeyError(f"Missing required BDS columns: {missing}")

df["x_emp_per_estab"] = df["emp"] / df["estabs"]
df["x_log_emp_per_estab"] = np.log(df["x_emp_per_estab"])

# =========================
# Keep a list of 5 X candidates for writeup (same Z mechanism: firm formality/scale)
# (你写作可以说：这些都是“企业更正规/规模更大”的 proxy)
# =========================
# 1) ESI coverage rate
# 2) log(emp/estab)  <-- 你选来做 X2
# 3) PPP avg loan size
# 4) PPP loans per establishment
# 5) PPP funding per working-age person
df["x_avg_loan_size"]       = df["PPP_TotalAmount"] / df["PPP_LoanCount"]
df["x_loans_per_estab"]     = df["PPP_LoanCount"] / df["estabs"]
df["x_funding_per_workingage"] = df["PPP_TotalAmount"] / df["workingage_pop"]

X_CANDIDATES = [
    "x_esi_workingage_rate",
    "x_log_emp_per_estab",
    "x_avg_loan_size",
    "x_loans_per_estab",
    "x_funding_per_workingage",
]

# =========================
# Choose X1, X2 for plots
# =========================
X1 = "x_esi_workingage_rate"
X2 = "x_log_emp_per_estab"   # 企业规模（你要的）

# =========================
# Filter + winsorize for plotting
# =========================
use = df[["FIPS", "county_name", "workingage_pop", "Y_jobs_per_1k_workingage"] + X_CANDIDATES].copy()

# validity
use = use.dropna(subset=["Y_jobs_per_1k_workingage", X1, X2, "workingage_pop"])
use = use[use["workingage_pop"] > 0].copy()

# avoid nonsense values
use = use[np.isfinite(use["Y_jobs_per_1k_workingage"]) & np.isfinite(use[X1]) & np.isfinite(use[X2])].copy()

# winsorize (cleaner visuals)
use["Y_w"]  = winsorize(use["Y_jobs_per_1k_workingage"], p=0.01)
use["X1_w"] = winsorize(use[X1], p=0.01)
use["X2_w"] = winsorize(use[X2], p=0.01)

use = use.dropna(subset=["Y_w", "X1_w", "X2_w"]).copy()

print(f"N used for plots = {len(use)}")
print("X candidates (5) =", X_CANDIDATES)
print("Chosen for visualization: X1 =", X1, "| X2 =", X2)

# =========================
# FIG 1 — Scatter Y vs X1 + red trendline
# =========================
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(use["X1_w"], use["Y_w"], s=18, alpha=0.55, color="tab:blue")
add_trendline(ax, use["X1_w"], use["Y_w"], color="red", lw=2.8, ls="--")
ax.set_xlabel("ESI working-age coverage rate (19–64)")
ax.set_ylabel("PPP jobs retained per 1,000 working-age")
ax.set_title("Y vs X1: Formal employment proxy (ESI coverage)")
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "01_scatter_Y_vs_X1.png"), dpi=220)
plt.close(fig)

# =========================
# FIG 2 — Scatter Y vs X2 + red trendline
# =========================
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(use["X2_w"], use["Y_w"], s=18, alpha=0.55, color="tab:blue")
add_trendline(ax, use["X2_w"], use["Y_w"], color="red", lw=2.8, ls="--")
ax.set_xlabel("log(employment per establishment)")
ax.set_ylabel("PPP jobs retained per 1,000 working-age")
ax.set_title("Y vs X2: Firm size proxy (log emp/estabs)")
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "02_scatter_Y_vs_X2.png"), dpi=220)
plt.close(fig)

# =========================
# FIG 3 — Boxplot Y by X2 quintiles (style like your example)
# =========================
use_box = use[["Y_w", "X2_w"]].copy()
use_box["X2_q"] = pd.qcut(use_box["X2_w"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])

groups = [use_box.loc[use_box["X2_q"] == q, "Y_w"].to_numpy()
          for q in ["Q1","Q2","Q3","Q4","Q5"]]

fig, ax = plt.subplots(figsize=(10, 7))
bp = ax.boxplot(
    groups,
    tick_labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
    patch_artist=True,
    showfliers=True,
    medianprops=dict(color="orange", linewidth=2),
    boxprops=dict(linewidth=1.5),
    whiskerprops=dict(linewidth=1.5),
    capprops=dict(linewidth=1.5),
    flierprops=dict(marker="o", markerfacecolor="none", markeredgecolor="black",
                    markersize=6, linestyle="none")
)

# Dark ends, light middle
colors = ["#1f77b4", "#cfe3f2", "#cfe3f2", "#cfe3f2", "#1f77b4"]
alphas = [0.85, 0.35, 0.35, 0.35, 0.85]
for patch, color, a in zip(bp["boxes"], colors, alphas):
    patch.set_facecolor(color)
    patch.set_alpha(a)

ax.set_title("Y by X2 quintiles (Firm size proxy)", fontsize=20, pad=15)
ax.set_xlabel("X2 quintile: log(emp/estabs)", fontsize=14)
ax.set_ylabel("Y: jobs retained per 1,000 working-age (winsorized)", fontsize=14)
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "03_box_Y_by_X2_quintile.png"), dpi=220)
plt.close(fig)

# =========================
# FIG 4 — Bar: Combination groups (High/Low X1 × High/Low X2)
# =========================
use_combo = use.copy()
use_combo["X1_hi"] = (use_combo["X1_w"] >= use_combo["X1_w"].median()).astype(int)
use_combo["X2_hi"] = (use_combo["X2_w"] >= use_combo["X2_w"].median()).astype(int)

combo_map = {
    (0, 0): "Low X1, Low X2",
    (0, 1): "Low X1, High X2",
    (1, 0): "High X1, Low X2",
    (1, 1): "High X1, High X2",
}
use_combo["combo"] = [combo_map[(a,b)] for a,b in zip(use_combo["X1_hi"], use_combo["X2_hi"])]

bar = (use_combo
       .groupby("combo", observed=True)["Y_w"]
       .mean()
       .reindex(["Low X1, Low X2", "Low X1, High X2", "High X1, Low X2", "High X1, High X2"]))

fig, ax = plt.subplots(figsize=(9, 5.8))
ax.bar(bar.index, bar.values, color="tab:blue", alpha=0.75)
ax.set_ylabel("Mean Y (jobs per 1,000 working-age)")
ax.set_title("Combination groups: median split on X1 (ESI) and X2 (firm size)")
ax.set_xticks(range(len(bar.index)))
ax.set_xticklabels(bar.index, rotation=20, ha="right")
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "04_bar_combo_X1_X2.png"), dpi=220)
plt.close(fig)

print("\nSaved 4 figures to:", OUT_DIR)
print(" - 01_scatter_Y_vs_X1.png")
print(" - 02_scatter_Y_vs_X2.png")
print(" - 03_box_Y_by_X2_quintile.png")
print(" - 04_bar_combo_X1_X2.png")