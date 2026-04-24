"""
ECO225 Project 2 — Maps (Section 2.2)
Tianyu Zhang

OUTPUT: Outputs/maps/

    Map 1: Y — PPP Jobs Retained per 1,000 Working-Age (choropleth)
    Map 2: X — ESI Coverage Rate (choropleth)
    Map 3: PPP Loans as Points — firm-level, dark background
    Map 4: Z — Log Firm Size, mechanism variable (choropleth)
    Map 5: Loans per Establishment — PPP penetration (choropleth)
    Map 6: Job Creation Rate — pre-pandemic labor dynamics (choropleth)

Requirements:
    pip install pandas geopandas matplotlib numpy
"""

from pathlib import Path
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import BoundaryNorm

# ============================================================
# 0)  PATHS
# ============================================================
PROJECT_ROOT = Path("/Users/tianyu/Desktop/eco225-project-jsd824612")
MERGED_CSV   = PROJECT_ROOT / "Data_merged" / "merged_county_data.csv"
PPP_CSV      = PROJECT_ROOT / "Data_raw"    / "PPP_data_150k_plus.csv"
ZIP_CSV      = PROJECT_ROOT / "Data_raw"    / "simplemaps_uszips_basicv1.94" / "uszips.csv"
SHAPEFILE    = PROJECT_ROOT / "Data_raw"    / "cb_2021_us_county_20m" / "cb_2021_us_county_20m.shp"

OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "maps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_FIPS = {"02", "15", "60", "66", "69", "72", "78"}
EXCLUDE_ABBR = {"AK", "HI", "PR", "GU", "VI", "AS", "MP"}


# ============================================================
# 1)  LOAD COUNTY DATA
# ============================================================
print("=" * 60)
print("LOADING DATA")
print("=" * 60)

print("Loading merged county data...")
df = pd.read_csv(MERGED_CSV, dtype={"FIPS": str})
df["FIPS"] = df["FIPS"].astype(str).str.zfill(5)
for col in df.columns:
    if col not in ("FIPS", "county_name"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

df["workingage_pop"] = df["male_19to64_total"] + df["female_19to64_total"]
df["Y"]  = (df["PPP_JobsRetained"] / df["workingage_pop"]) * 1000
df["X"]  = (df["male_19to64_with_esi"] + df["female_19to64_with_esi"]) / df["workingage_pop"]
df["Z"]  = np.log(df["emp"] / df["estabs"])
df["loans_per_estab"] = df["PPP_LoanCount"] / df["estabs"]
print(f"  Counties loaded: {len(df)}")


# ============================================================
# 2)  LOAD SHAPEFILE & MERGE
# ============================================================
print("Loading shapefile...")
shp = gpd.read_file(SHAPEFILE)
if "GEOID" in shp.columns:
    shp["FIPS"] = shp["GEOID"].astype(str).str.zfill(5)
else:
    shp["FIPS"] = shp["STATEFP"].str.zfill(2) + shp["COUNTYFP"].str.zfill(3)

merged_geo = shp.merge(
    df[["FIPS", "Y", "X", "Z", "loans_per_estab", "job_creation_rate"]],
    on="FIPS", how="left"
)
merged_geo["st"] = merged_geo["FIPS"].str[:2]
conus = merged_geo[~merged_geo["st"].isin(EXCLUDE_FIPS)].copy()
states = conus.dissolve(by="st").reset_index()
print(f"  CONUS counties: {len(conus)}")


# ============================================================
# 3)  CHOROPLETH HELPER
# ============================================================
def make_choropleth(gdf, column, title, cmap, legend_label, filepath,
                    n_bins=5, pct_format=False, decimal_format=False):
    """Quantile choropleth with manual legend."""
    data = gdf[gdf[column].notna()].copy()
    no_data = gdf[gdf[column].isna()].copy()

    breaks = list(data[column].quantile(np.linspace(0, 1, n_bins + 1)))
    breaks[0] = data[column].min() - 0.001
    norm = BoundaryNorm(breaks, ncolors=256)
    colormap = plt.colormaps.get_cmap(cmap)

    fig, ax = plt.subplots(1, 1, figsize=(16, 10))

    if len(no_data) > 0:
        no_data.plot(ax=ax, color="#d9d9d9", edgecolor="white", linewidth=0.15)

    data.plot(ax=ax, column=column, cmap=cmap, edgecolor="white",
              linewidth=0.15, norm=norm)
    states.boundary.plot(ax=ax, color="black", linewidth=0.8)

    handles = []
    for i in range(n_bins):
        lo, hi = breaks[i], breaks[i + 1]
        color = colormap(norm((lo + hi) / 2))
        if pct_format:
            label = f"{lo * 100:.1f}% \u2013 {hi * 100:.1f}%"
        elif decimal_format:
            label = f"{lo:.2f} \u2013 {hi:.2f}"
        else:
            label = f"{lo:.0f} \u2013 {hi:.0f}"
        handles.append(mpatches.Patch(facecolor=color, edgecolor="gray", label=label))
    handles.append(mpatches.Patch(facecolor="#d9d9d9", edgecolor="gray", label="No data"))

    ax.legend(handles=handles, title=legend_label, loc="lower left",
              fontsize=9, title_fontsize=10, frameon=True, framealpha=0.9,
              edgecolor="gray")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {filepath}")


# ============================================================
# MAP 1 — Y: PPP Jobs Retained per 1,000 Working-Age
# ============================================================
print("\n" + "=" * 60)
print("MAP 1: Y — Jobs Retained per 1,000")
print("=" * 60)

make_choropleth(
    gdf=conus, column="Y",
    title="PPP Jobs Retained per 1,000 Working-Age Residents by County",
    cmap="YlOrRd", legend_label="Jobs per 1,000",
    filepath=OUTPUT_DIR / "map1_Y_jobs_retained.png",
)


# ============================================================
# MAP 2 — X: ESI Coverage Rate
# ============================================================
print("\n" + "=" * 60)
print("MAP 2: X — ESI Coverage Rate")
print("=" * 60)

make_choropleth(
    gdf=conus, column="X",
    title="Employer-Sponsored Insurance Coverage Rate by County",
    cmap="YlGnBu", legend_label="ESI Coverage Rate",
    filepath=OUTPUT_DIR / "map2_X_esi_coverage.png",
    pct_format=True,
)


# ============================================================
# MAP 3 — PPP Loans as Points (firm-level, dark background)
# ============================================================
print("\n" + "=" * 60)
print("MAP 3: PPP Loan Points (firm-level)")
print("=" * 60)

print("  Loading PPP loan-level data...")
ppp = pd.read_csv(PPP_CSV)
ppp["Zip"]  = ppp["Zip"].astype(str).str.split(".").str[0].str.zfill(5)
ppp["Zip5"] = ppp["Zip"].str[:5]
ppp["JobsRetained"] = pd.to_numeric(ppp["JobsRetained"], errors="coerce").fillna(0)
ppp = ppp[~ppp["State"].isin(EXCLUDE_ABBR)].copy()
print(f"  CONUS loans: {len(ppp)}")

print("  Loading ZIP centroids...")
zips = pd.read_csv(ZIP_CSV, dtype={"zip": str})[["zip", "lat", "lng"]]
zips = zips.rename(columns={"zip": "Zip5", "lng": "lon"})
ppp = ppp.merge(zips, on="Zip5", how="left")
ppp_geo = ppp.dropna(subset=["lat", "lon"]).copy()
print(f"  Loans with coordinates: {len(ppp_geo)}")

# Log transform + winsorize at 99th percentile
ppp_geo["jobs_log"] = np.log1p(ppp_geo["JobsRetained"])
p99 = ppp_geo["jobs_log"].quantile(0.99)
ppp_geo["jobs_log_w"] = ppp_geo["jobs_log"].clip(upper=p99)

# Sort so high-retention firms drawn last (on top)
ppp_sorted = ppp_geo.sort_values("jobs_log_w", ascending=True)

fig, ax = plt.subplots(1, 1, figsize=(18, 12))
states.plot(ax=ax, color="#1a1a2e", edgecolor="#444466", linewidth=0.4)

scatter = ax.scatter(
    ppp_sorted["lon"], ppp_sorted["lat"],
    c=ppp_sorted["jobs_log_w"], cmap="plasma",
    s=1.5, alpha=0.50, edgecolors="none", rasterized=True,
)

cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, pad=0.02)
raw_ticks = [0, 10, 25, 50, 100, 250, 500]
log_ticks = [np.log1p(t) for t in raw_ticks if np.log1p(t) <= p99]
raw_labels = [str(t) for t in raw_ticks[:len(log_ticks)]]
cbar.set_ticks(log_ticks)
cbar.set_ticklabels(raw_labels)
cbar.set_label("Jobs Retained per Firm", fontsize=11, color="white")
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=9)

ax.set_title(
    "PPP Loan Recipients ($150K+) \u2014 Firm Locations\n"
    "Color = Jobs Retained (log-transformed; winsorized at 99th percentile)",
    fontsize=15, fontweight="bold", color="white", pad=15,
)
ax.set_xlim(-125, -66)
ax.set_ylim(24, 50)
ax.set_facecolor("#1a1a2e")
fig.set_facecolor("#1a1a2e")
ax.set_axis_off()
plt.tight_layout()

outpath = OUTPUT_DIR / "map3_ppp_loans_points.png"
plt.savefig(outpath, dpi=300, bbox_inches="tight", facecolor="#1a1a2e")
plt.close()
print(f"  Saved: {outpath}")


# ============================================================
# MAP 4 — Z: Log Firm Size (mechanism variable)
# ============================================================
print("\n" + "=" * 60)
print("MAP 4: Z — Log Firm Size")
print("=" * 60)

make_choropleth(
    gdf=conus, column="Z",
    title="Log Average Firm Size (Employees per Establishment) by County\n"
          "Mechanism Variable: Larger Firms \u2192 Greater PPP Administrative Capacity",
    cmap="Purples", legend_label="Log(Emp/Estab)",
    filepath=OUTPUT_DIR / "map4_Z_firmsize.png",
    decimal_format=True,
)


# ============================================================
# MAP 5 — Loans per Establishment (PPP penetration)
# ============================================================
print("\n" + "=" * 60)
print("MAP 5: Loans per Establishment")
print("=" * 60)

make_choropleth(
    gdf=conus, column="loans_per_estab",
    title="PPP Loans per Establishment by County\n"
          "Key Control Variable: Direct Measure of PPP Program Penetration",
    cmap="OrRd", legend_label="Loans / Estab",
    filepath=OUTPUT_DIR / "map5_loans_per_estab.png",
    decimal_format=True,
)


# ============================================================
# MAP 6 — Job Creation Rate
# ============================================================
print("\n" + "=" * 60)
print("MAP 6: Job Creation Rate")
print("=" * 60)

make_choropleth(
    gdf=conus, column="job_creation_rate",
    title="Job Creation Rate by County (BDS 2020)\n"
          "Control Variable: Pre-Pandemic Labor Market Dynamism",
    cmap="BuGn", legend_label="Job Creation Rate",
    filepath=OUTPUT_DIR / "map6_job_creation_rate.png",
    decimal_format=True,
)


# ============================================================
# DONE
# ============================================================
print("\n" + "=" * 60)
print("ALL 6 MAPS COMPLETE!")
print("=" * 60)
print(f"""
Saved to {OUTPUT_DIR}:
  1. map1_Y_jobs_retained.png       Y choropleth (outcome)
  2. map2_X_esi_coverage.png        X choropleth (main explanatory)
  3. map3_ppp_loans_points.png      Firm-level PPP points
  4. map4_Z_firmsize.png            Z choropleth (mechanism)
  5. map5_loans_per_estab.png       PPP penetration (key control)
  6. map6_job_creation_rate.png     Labor dynamics (control)
""")