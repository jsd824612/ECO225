import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Paths
# =========================
DATA_PATH = "/Users/tianyu/Desktop/ECO225/Project/ppp_x_acs_county_merged.csv"
OUT_DIR = "/Users/tianyu/Desktop/ECO225/Project/viz"
os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# Helpers
# =========================
def winsorize(s, p=0.01):
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)

def clean_axes(ax):
    # keep it simple / reduce clutter (matches notebook style)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# =========================
# Load + clean
# =========================
df = pd.read_csv(DATA_PATH)

needed = ["n_loans", "total_jobs", "pop_19_64", "uninsured_rate_19_64"]
for c in needed:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=["n_loans", "total_jobs", "pop_19_64", "uninsured_rate_19_64"]).copy()
df = df[df["pop_19_64"] > 0].copy()

# uninsured unit guard: if it looks like percent (0-100), convert to 0-1
if df["uninsured_rate_19_64"].max() > 1.5:
    df["uninsured_rate_19_64"] = df["uninsured_rate_19_64"] / 100.0

# Construct intensity measures (share/rate is what TA wants you to think about)
df["ppp_jobs_per_1k_workage"]  = df["total_jobs"] / df["pop_19_64"] * 1000
df["ppp_loans_per_1k_workage"] = df["n_loans"]    / df["pop_19_64"] * 1000

# Winsorize for clearer visuals (prevents a few counties dominating scales)
df["ppp_jobs_per_1k_w"] = winsorize(df["ppp_jobs_per_1k_workage"], p=0.01)
df["uninsured_w"]       = winsorize(df["uninsured_rate_19_64"], p=0.01)

# Quintiles for grouped plots
df["ppp_q"] = pd.qcut(df["ppp_jobs_per_1k_workage"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])

# =========================
# Plot 1: Histogram (Outcome distribution)
# =========================
fig, ax = plt.subplots()
ax.hist(df["uninsured_rate_19_64"], bins=40)

mu = df["uninsured_rate_19_64"].mean()
med = df["uninsured_rate_19_64"].median()
ax.axvline(mu,  linewidth=2)
ax.axvline(med, linewidth=2)

ax.set_xlabel("Working-age uninsured rate (19–64)")
ax.set_ylabel("Number of counties")
ax.set_title("Distribution of uninsured rate (ACS, county)")
clean_axes(ax)
fig.tight_layout()
p1 = os.path.join(OUT_DIR, "01_hist_uninsured.png")
fig.savefig(p1, dpi=200)
plt.close(fig)

# =========================
# Plot 2: Scatter (PPP intensity vs uninsured) with meaningful color + colorbar
# =========================
x = df["ppp_jobs_per_1k_w"].to_numpy()
y = df["uninsured_w"].to_numpy()

# Regression line + correlation (a “takeaway” you can cite in critique)
b1, b0 = np.polyfit(x, y, 1)
corr = np.corrcoef(x, y)[0, 1]

# Color encodes log(pop_19_64) to avoid meaningless colors (matches notebook rule)
c = np.log(df["pop_19_64"].to_numpy())

x_line = np.linspace(np.nanmin(x), np.nanmax(x), 200)
y_line = b1 * x_line + b0

fig, ax = plt.subplots()
sc = ax.scatter(x, y, c=c, s=14, alpha=0.6)  # alpha reduces overplotting
ax.plot(x_line, y_line, linewidth=2)

cb = fig.colorbar(sc, ax=ax)
cb.set_label("log(working-age population)")

ax.set_xlabel("PPP jobs per 1,000 working-age (winsorized)")
ax.set_ylabel("Uninsured rate 19–64 (winsorized)")
ax.set_title(f"PPP intensity vs uninsured (corr={corr:.3f}, slope={b1:.4f})")
clean_axes(ax)
fig.tight_layout()
p2 = os.path.join(OUT_DIR, "02_scatter_ppp_vs_uninsured.png")
fig.savefig(p2, dpi=200)
plt.close(fig)

# =========================
# Plot 3: Boxplot (Uninsured by PPP quintiles) with “attention” colors on extremes
# =========================
groups = [df.loc[df["ppp_q"] == q, "uninsured_rate_19_64"].dropna().to_numpy()
          for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]]

fig, ax = plt.subplots()
bp = ax.boxplot(groups, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], patch_artist=True)

# Make most boxes neutral; highlight extremes (color used to draw attention)
for i, patch in enumerate(bp["boxes"]):
    if i == 0:       # Q1 low PPP
        patch.set_alpha(0.8)
    elif i == 4:     # Q5 high PPP
        patch.set_alpha(0.8)
    else:
        patch.set_alpha(0.25)

ax.set_xlabel("PPP intensity quintile (jobs per 1k working-age)")
ax.set_ylabel("Uninsured rate (19–64)")
ax.set_title("Uninsured rate by PPP intensity quintiles")
clean_axes(ax)
fig.tight_layout()
p3 = os.path.join(OUT_DIR, "03_box_uninsured_by_ppp_quintile.png")
fig.savefig(p3, dpi=200)
plt.close(fig)

# =========================
# Plot 4: Line plot (Mean uninsured by quintile) with 95% CI
# =========================
tmp = (df.groupby("ppp_q")["uninsured_rate_19_64"]
         .agg(["mean", "std", "count"])
         .reindex(["Q1", "Q2", "Q3", "Q4", "Q5"]))
tmp["se"] = tmp["std"] / np.sqrt(tmp["count"])
xpos = np.arange(len(tmp.index))

fig, ax = plt.subplots()
ax.errorbar(xpos, tmp["mean"], yerr=1.96 * tmp["se"], marker="o", linestyle="-")

ax.set_xticks(xpos)
ax.set_xticklabels(tmp.index)
ax.set_xlabel("PPP intensity quintile")
ax.set_ylabel("Mean uninsured rate (19–64)")
ax.set_title("Mean uninsured rate across PPP quintiles (95% CI)")
clean_axes(ax)
fig.tight_layout()
p4 = os.path.join(OUT_DIR, "04_line_mean_uninsured_by_quintile.png")
fig.savefig(p4, dpi=200)
plt.close(fig)

# =========================
# OPTIONAL: build a 2-page PDF (2 plots per page, each with short critique text)
# =========================
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec

def critique_text(plot_name):
    # keep short (TA grading) per rubric: variable / plot / color / takeaway
    if plot_name == "hist":
        return (
            "Choice of variable: Uninsured rate is a %; consider uninsured count or change over time if available.\n"
            "Choice of plot: Histogram fits a single-variable distribution; bin choice can change appearance.\n"
            "Choice of color: Minimal color; vertical lines highlight mean/median (meaningful).\n"
            "Takeaway: Shows dispersion/skewness and whether outliers exist."
        )
    if plot_name == "scatter":
        return (
            "Choice of variable: PPP intensity uses jobs per 1k working-age; alternative: loans per 1k, $ per 1k.\n"
            "Choice of plot: Scatter shows association; does not imply causality.\n"
            "Choice of color: Color encodes log(pop) + colorbar, so color has meaning (no arbitrary palette).\n"
            f"Takeaway: corr={corr:.3f}, slope={b1:.4f} suggests (weak/strong) association to discuss."
        )
    if plot_name == "box":
        q_means = df.groupby("ppp_q")["uninsured_rate_19_64"].mean()
        return (
            "Choice of variable: Grouping by PPP quintiles may hide within-quintile variation.\n"
            "Choice of plot: Boxplot is good for medians/IQR/outliers across groups.\n"
            "Choice of color: Neutral middle + highlighted extremes draws attention without clutter.\n"
            f"Takeaway: Mean uninsured differs across quintiles (Q1={q_means['Q1']:.3f}, Q5={q_means['Q5']:.3f})."
        )
    if plot_name == "line":
        return (
            "Choice of variable: Uses mean uninsured; consider weighting by population if appropriate.\n"
            "Choice of plot: Line highlights monotonic trend across ordered groups; CI shows uncertainty.\n"
            "Choice of color: Single series avoids legend issues and keeps one message.\n"
            "Takeaway: Whether uninsured is increasing/decreasing with PPP intensity becomes visually clear."
        )
    return ""

imgs = [(p1, "hist"), (p2, "scatter"), (p3, "box"), (p4, "line")]

pdf_path = os.path.join(OUT_DIR, "week4_visualizations.pdf")
with PdfPages(pdf_path) as pdf:
    for page in range(2):
        fig = plt.figure(figsize=(8.5, 11))
        gs = GridSpec(4, 1, height_ratios=[6, 2, 6, 2], figure=fig)

        # top plot
        ax_img1 = fig.add_subplot(gs[0])
        ax_txt1 = fig.add_subplot(gs[1])
        # bottom plot
        ax_img2 = fig.add_subplot(gs[2])
        ax_txt2 = fig.add_subplot(gs[3])

        for ax in [ax_img1, ax_img2]:
            ax.axis("off")
        for ax in [ax_txt1, ax_txt2]:
            ax.axis("off")

        (img_a, key_a) = imgs[page * 2]
        (img_b, key_b) = imgs[page * 2 + 1]

        ax_img1.imshow(mpimg.imread(img_a))
        ax_txt1.text(0, 1, critique_text(key_a), va="top", fontsize=9)

        ax_img2.imshow(mpimg.imread(img_b))
        ax_txt2.text(0, 1, critique_text(key_b), va="top", fontsize=9)

        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

print("Saved figures to:", OUT_DIR)
print("Saved 2-page PDF report to:", pdf_path)
print("Rows used:", len(df))
print("Corr(ppp_jobs_per_1k_workage, uninsured_rate_19_64):",
      df["ppp_jobs_per_1k_workage"].corr(df["uninsured_rate_19_64"]))