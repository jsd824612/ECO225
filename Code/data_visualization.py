import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_merged/merged_county_data.csv"
OUT_DIR = "/Users/tianyu/Desktop/eco225-project-jsd824612/Figures"
os.makedirs(OUT_DIR, exist_ok=True)

def winsorize(s, p=0.01):
    return s.clip(s.quantile(p), s.quantile(1 - p))

def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

df = pd.read_csv(DATA_PATH, dtype={'FIPS': str})

for col in ['PPP_TotalAmount', 'PPP_JobsRetained', 'PPP_LoanCount', 'emp',
            'C27004_006E', 'C27004_008E', 'C27004_016E', 'C27004_018E']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df['pop_19_64'] = df['C27004_006E'] + df['C27004_016E']
df['no_esi_19_64'] = df['C27004_008E'] + df['C27004_018E']
df['no_esi_rate'] = df['no_esi_19_64'] / df['pop_19_64']

df = df.dropna(subset=['PPP_TotalAmount', 'PPP_JobsRetained', 'pop_19_64', 'no_esi_rate'])
df = df[df['pop_19_64'] > 0].copy()

df['X'] = df['PPP_TotalAmount'] / df['pop_19_64']
df['Z'] = df['PPP_JobsRetained'] / df['pop_19_64'] * 1000
df['Y'] = df['no_esi_rate']

df['X_w'] = winsorize(df['X'])
df['Z_w'] = winsorize(df['Z'])
df['Y_w'] = winsorize(df['Y'])
df['X_quintile'] = pd.qcut(df['X'], 5, labels=['Q1\n(Low)', 'Q2', 'Q3', 'Q4', 'Q5\n(High)'])

# Plot 1: X to Y
x, y = df['X_w'].to_numpy(), df['Y_w'].to_numpy()
b1, b0 = np.polyfit(x, y, 1)
corr_xy = np.corrcoef(x, y)[0, 1]
c = np.log(df['pop_19_64'].to_numpy())

fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(x, y, c=c, cmap='viridis', s=18, alpha=0.6)
ax.plot(np.linspace(x.min(), x.max(), 100), 
        b1 * np.linspace(x.min(), x.max(), 100) + b0, 
        color='red', linewidth=2, linestyle='--')
cb = fig.colorbar(sc, ax=ax)
cb.set_label("log(working-age population)")
ax.set_xlabel("PPP loan amount per working-age person ($) (X)")
ax.set_ylabel("No employer-based coverage rate, ages 19-64 (Y)")
ax.set_title(f"X to Y: PPP Funding vs No-ESI Rate (corr = {corr_xy:.3f})")
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "01_scatter_X_to_Y.png"), dpi=200)
plt.close(fig)

# Plot 2: X to Z
x_val, z_val = df['X_w'].to_numpy(), df['Z_w'].to_numpy()
b1_xz, b0_xz = np.polyfit(x_val, z_val, 1)
corr_xz = np.corrcoef(x_val, z_val)[0, 1]
c_y = df['Y'].to_numpy()

fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(x_val, z_val, c=c_y, cmap='RdYlGn_r', s=18, alpha=0.6)
ax.plot(np.linspace(x_val.min(), x_val.max(), 100), 
        b1_xz * np.linspace(x_val.min(), x_val.max(), 100) + b0_xz, 
        color='black', linewidth=2, linestyle='--')
cb = fig.colorbar(sc, ax=ax)
cb.set_label("No-ESI rate (Y)")
ax.set_xlabel("PPP loan amount per working-age person ($) (X)")
ax.set_ylabel("PPP jobs retained per 1,000 working-age (Z)")
ax.set_title(f"X to Z: PPP Funding vs Job Retention (corr = {corr_xz:.3f})")
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "02_scatter_X_to_Z.png"), dpi=200)
plt.close(fig)

# Plot 3: Z to Y
z_plot, y_plot = df['Z_w'].to_numpy(), df['Y_w'].to_numpy()
b1_zy, b0_zy = np.polyfit(z_plot, y_plot, 1)
corr_zy = np.corrcoef(z_plot, y_plot)[0, 1]
c_x = df['X'].to_numpy()

fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(z_plot, y_plot, c=c_x, cmap='Blues', s=18, alpha=0.6)
ax.plot(np.linspace(z_plot.min(), z_plot.max(), 100),
        b1_zy * np.linspace(z_plot.min(), z_plot.max(), 100) + b0_zy,
        color='red', linewidth=2, linestyle='--')
cb = fig.colorbar(sc, ax=ax)
cb.set_label("PPP funding per person ($) (X)")
ax.set_xlabel("PPP jobs retained per 1,000 working-age (Z)")
ax.set_ylabel("No employer-based coverage rate, ages 19-64 (Y)")
ax.set_title(f"Z to Y: Job Retention vs No-ESI Rate (corr = {corr_zy:.3f})")
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "03_scatter_Z_to_Y.png"), dpi=200)
plt.close(fig)

# Plot 4: Boxplot Y by X
groups = [df.loc[df['X_quintile'] == q, 'Y'].dropna().to_numpy()
          for q in ['Q1\n(Low)', 'Q2', 'Q3', 'Q4', 'Q5\n(High)']]

fig, ax = plt.subplots(figsize=(9, 5.5))
bp = ax.boxplot(groups, tick_labels=['Q1\n(Low)', 'Q2', 'Q3', 'Q4', 'Q5\n(High)'], 
                patch_artist=True)

colors = ['#C44E52', '#AAAAAA', '#AAAAAA', '#AAAAAA', '#4C72B0']
alphas = [0.8, 0.3, 0.3, 0.3, 0.8]
for patch, color, alpha in zip(bp['boxes'], colors, alphas):
    patch.set_facecolor(color)
    patch.set_alpha(alpha)

for median in bp['medians']:
    median.set_color('#DD8452')
    median.set_linewidth(2)

means = [g.mean() for g in groups]
ax.scatter(range(1, 6), means, color='black', marker='D', s=50, zorder=5, label='Mean')

ax.set_xlabel("PPP Funding Quintile (X: Q1=Low $, Q5=High $)")
ax.set_ylabel("No employer-based coverage rate, ages 19-64 (Y)")
ax.set_title("Y by X Quintiles: No-ESI Rate by PPP Funding Level")
ax.legend(loc='upper right')
clean_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "04_boxplot_Y_by_X.png"), dpi=200)
plt.close(fig)

print(f"Data: {len(df)} counties")
print(f"Plot 1: corr(X,Y) = {corr_xy:.3f}")
print(f"Plot 2: corr(X,Z) = {corr_xz:.3f}")
print(f"Plot 3: corr(Z,Y) = {corr_zy:.3f}")
print(f"Plot 4: Q1={means[0]:.4f}, Q5={means[4]:.4f}, diff={means[0]-means[4]:.4f}")
print(f"Saved to: {OUT_DIR}")