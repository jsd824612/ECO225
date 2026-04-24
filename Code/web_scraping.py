"""
ECO225 Final Project — Web Scraping: FDIC BankFind Suite
Tianyu Zhang

DATA SOURCE: FDIC BankFind Suite Locations API
    https://banks.data.fdic.gov/api/locations

PURPOSE:
    Scrape all FDIC-insured bank branch locations across the U.S.,
    aggregate to county level, and create a 'branches_per_1k' variable
    measuring banking infrastructure density.

WHY THIS MATTERS:
    OLS regressions show loans_per_estab is the strongest predictor of
    PPP job retention (R-squared jumps from 0.10 to 0.44). Bank branch
    density directly measures the banking infrastructure channel through
    which PPP funds flow to firms.

OUTPUT:
    Data_cleaned/fdic_branches_county.csv
    Outputs/scraping/map_bank_density.png
    Outputs/scraping/scatter_branches_vs_Y.png
    Outputs/scraping/bar_Y_by_branch_quintile.png
"""

import time
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import BoundaryNorm
from pathlib import Path

# ============================================================
# 0)  PATHS
# ============================================================
PROJECT_ROOT = Path("/Users/tianyu/Desktop/eco225-project-jsd824612")
MERGED_CSV   = PROJECT_ROOT / "Data_merged" / "merged_county_data.csv"
SHAPEFILE    = PROJECT_ROOT / "Data_raw" / "cb_2021_us_county_20m" / "cb_2021_us_county_20m.shp"
OUTPUT_CSV   = PROJECT_ROOT / "Data_cleaned" / "fdic_branches_county.csv"
OUTPUT_DIR   = PROJECT_ROOT / "Outputs" / "scraping"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_FIPS = {"02", "15", "60", "66", "69", "72", "78"}

# All 50 states + DC abbreviations
US_STATES = [
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA",
    "HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
    "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
    "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","DC"
]


# ============================================================
# 1)  SCRAPE FDIC BANK BRANCH DATA (API-based)
# ============================================================
print("=" * 60)
print("STEP 1: SCRAPING FDIC BANK BRANCH LOCATIONS")
print("=" * 60)

API_URL = "https://banks.data.fdic.gov/api/locations"
FIELDS  = "OFFNAME,STALP,CITY,COUNTY,STCNTY,ZIP"
LIMIT   = 10000  # Max records per request

all_branches = []

for state in US_STATES:
    offset = 0
    state_count = 0

    while True:
        params = {
            "filters": f'STALP:"{state}"',  # Quotes needed for "OR" (Oregon)
            "fields": FIELDS,
            "limit": LIMIT,
            "offset": offset,
        }

        try:
            response = requests.get(API_URL, params=params, timeout=60,
                                    allow_redirects=True)
            if response.status_code != 200:
                print(f"  WARNING: {state} offset={offset} returned status {response.status_code}")
                break
        except requests.exceptions.RequestException as e:
            print(f"  ERROR fetching {state} (offset={offset}): {e}")
            break

        data = response.json()
        records = data.get("data", [])

        if not records:
            break

        for rec in records:
            d = rec.get("data", {})
            all_branches.append({
                "institution": d.get("OFFNAME", ""),
                "state": d.get("STALP", ""),
                "city": d.get("CITY", ""),
                "county": d.get("COUNTY", ""),
                "fips": str(d.get("STCNTY", "")).zfill(5),
                "zip": str(d.get("ZIP", "")),
            })

        state_count += len(records)
        offset += LIMIT

        # If fewer records returned than limit, we have all data
        if len(records) < LIMIT:
            break

        # Brief pause to respect API rate limits
        time.sleep(0.3)

    print(f"  {state}: {state_count} branches scraped")

print(f"\nTotal branches scraped: {len(all_branches)}")


# ============================================================
# 2)  CLEAN AND AGGREGATE TO COUNTY LEVEL
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: AGGREGATING TO COUNTY LEVEL")
print("=" * 60)

branches_df = pd.DataFrame(all_branches)

# Remove records with missing or invalid FIPS (e.g., '00000' or state-level '39000')
branches_df = branches_df[branches_df["fips"].str.len() == 5].copy()
branches_df = branches_df[~branches_df["fips"].str.endswith("000")].copy()
branches_df = branches_df[branches_df["fips"] != "00000"].copy()

print(f"  Valid branch records after cleaning: {len(branches_df)}")

# Aggregate: count branches per county
county_branches = (
    branches_df
    .groupby("fips")
    .agg(
        branch_count=("institution", "size"),
        unique_institutions=("institution", "nunique"),
    )
    .reset_index()
)
county_branches.rename(columns={"fips": "FIPS"}, inplace=True)

print(f"  Counties with bank branches: {len(county_branches)}")
print(f"  Total branches (county-level): {county_branches['branch_count'].sum()}")

# Save raw scraped county-level data
county_branches.to_csv(OUTPUT_CSV, index=False)
print(f"  Saved: {OUTPUT_CSV}")


# ============================================================
# 3)  MERGE WITH MAIN DATASET
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: MERGING WITH MAIN DATASET")
print("=" * 60)

df = pd.read_csv(MERGED_CSV, dtype={"FIPS": str})
df["FIPS"] = df["FIPS"].str.zfill(5)
for col in df.columns:
    if col not in ("FIPS", "county_name"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Construct working-age population and key variables
df["workingage_pop"] = df["male_19to64_total"] + df["female_19to64_total"]
df["Y"] = (df["PPP_JobsRetained"] / df["workingage_pop"]) * 1000

# Left join to preserve all observations in main dataset
n_before = len(df)
df = df.merge(county_branches, on="FIPS", how="left")
n_after = len(df)

# Fill counties with no branches as 0
df["branch_count"] = df["branch_count"].fillna(0).astype(int)
df["unique_institutions"] = df["unique_institutions"].fillna(0).astype(int)

# Create normalized variable: branches per 1,000 working-age residents
df["branches_per_1k"] = (df["branch_count"] / df["workingage_pop"]) * 1000

print(f"  Observations before merge: {n_before}")
print(f"  Observations after merge:  {n_after}")
print(f"  Counties with branches:    {(df['branch_count'] > 0).sum()}")
print(f"  Counties with zero branches: {(df['branch_count'] == 0).sum()}")
print(f"\n  branches_per_1k summary:")
print(f"    Mean:   {df['branches_per_1k'].mean():.2f}")
print(f"    Median: {df['branches_per_1k'].median():.2f}")
print(f"    Std:    {df['branches_per_1k'].std():.2f}")


# ============================================================
# 4)  VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: VISUALIZING SCRAPED DATA")
print("=" * 60)

# --- Helper: winsorize for cleaner plots ---
def winsorize(s, p=0.01):
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)


# ---- FIGURE 1: Choropleth Map of Bank Branch Density ----
print("  Generating bank density choropleth map...")

import geopandas as gpd

shp = gpd.read_file(SHAPEFILE)
if "GEOID" in shp.columns:
    shp["FIPS"] = shp["GEOID"].astype(str).str.zfill(5)
else:
    shp["FIPS"] = shp["STATEFP"].str.zfill(2) + shp["COUNTYFP"].str.zfill(3)

geo = shp.merge(df[["FIPS", "branches_per_1k"]], on="FIPS", how="left")
geo["st"] = geo["FIPS"].str[:2]
conus = geo[~geo["st"].isin(EXCLUDE_FIPS)].copy()
states = conus.dissolve(by="st").reset_index()

# Quantile choropleth
data_map = conus[conus["branches_per_1k"].notna()].copy()
no_data  = conus[conus["branches_per_1k"].isna()].copy()
n_bins = 5
breaks = list(data_map["branches_per_1k"].quantile(np.linspace(0, 1, n_bins + 1)))
breaks[0] = data_map["branches_per_1k"].min() - 0.001
norm = BoundaryNorm(breaks, ncolors=256)
cmap = plt.colormaps.get_cmap("YlOrBr")

fig, ax = plt.subplots(1, 1, figsize=(16, 10))
if len(no_data) > 0:
    no_data.plot(ax=ax, color="#d9d9d9", edgecolor="white", linewidth=0.15)
data_map.plot(ax=ax, column="branches_per_1k", cmap="YlOrBr", edgecolor="white",
              linewidth=0.15, norm=norm)
states.boundary.plot(ax=ax, color="black", linewidth=0.8)

handles = []
for i in range(n_bins):
    lo, hi = breaks[i], breaks[i + 1]
    color = cmap(norm((lo + hi) / 2))
    label = f"{lo:.1f} - {hi:.1f}"
    handles.append(mpatches.Patch(facecolor=color, edgecolor="gray", label=label))
handles.append(mpatches.Patch(facecolor="#d9d9d9", edgecolor="gray", label="No data"))
ax.legend(handles=handles, title="Branches per 1,000\nWorking-Age Pop",
          loc="lower left", fontsize=9, title_fontsize=10,
          frameon=True, framealpha=0.9, edgecolor="gray")
ax.set_title("FDIC Bank Branch Density by County\n"
             "Scraped from FDIC BankFind Suite API — Proxy for Banking Infrastructure",
             fontsize=15, fontweight="bold", pad=15)
ax.set_axis_off()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "map_bank_density.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'map_bank_density.png'}")


# ---- FIGURE 2: Scatter — branches_per_1k vs Y ----
print("  Generating scatter plot...")

plot_df = df.dropna(subset=["branches_per_1k", "Y"]).copy()
plot_df = plot_df[np.isfinite(plot_df["Y"]) & np.isfinite(plot_df["branches_per_1k"])].copy()
plot_df["Y_w"] = winsorize(plot_df["Y"])
plot_df["B_w"] = winsorize(plot_df["branches_per_1k"])

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(plot_df["B_w"], plot_df["Y_w"], s=15, alpha=0.4, color="steelblue", edgecolors="none")

# Trendline
z = np.polyfit(plot_df["B_w"], plot_df["Y_w"], 1)
x_line = np.linspace(plot_df["B_w"].min(), plot_df["B_w"].max(), 100)
ax.plot(x_line, z[0] * x_line + z[1], "r--", linewidth=2.5)

ax.set_xlabel("Bank Branches per 1,000 Working-Age Residents (Scraped from FDIC)", fontsize=11)
ax.set_ylabel("PPP Jobs Retained per 1,000 Working-Age Residents", fontsize=11)
ax.set_title("Banking Infrastructure and PPP Job Retention\n"
             "County-Level Relationship Between Bank Density and Retention",
             fontsize=13, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "scatter_branches_vs_Y.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'scatter_branches_vs_Y.png'}")


# ---- FIGURE 3: Bar chart — mean Y by branch density quintile ----
print("  Generating quintile bar chart...")

plot_df["B_quintile"] = pd.qcut(plot_df["branches_per_1k"], 5, labels=["Q1","Q2","Q3","Q4","Q5"])
bar_data = plot_df.groupby("B_quintile", observed=True)["Y"].mean()

fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#fee8c8", "#fdbb84", "#fc8d59", "#e34a33", "#b30000"]
ax.bar(bar_data.index, bar_data.values, color=colors, edgecolor="gray", alpha=0.9)
ax.set_xlabel("Bank Branch Density Quintile (Q1=Lowest, Q5=Highest)", fontsize=12)
ax.set_ylabel("Mean PPP Jobs Retained per 1,000 Working-Age", fontsize=12)
ax.set_title("PPP Job Retention by Banking Infrastructure Density\n"
             "Counties with More Bank Branches Retain More PPP Jobs",
             fontsize=13, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for i, (q, val) in enumerate(bar_data.items()):
    ax.text(i, val + 1.5, f"{val:.1f}", ha="center", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "bar_Y_by_branch_quintile.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'bar_Y_by_branch_quintile.png'}")


# ============================================================
# DONE
# ============================================================
print("\n" + "=" * 60)
print("WEB SCRAPING COMPLETE!")
print("=" * 60)
print(f"""
Outputs:
  {OUTPUT_CSV}
  {OUTPUT_DIR / 'map_bank_density.png'}
  {OUTPUT_DIR / 'scatter_branches_vs_Y.png'}
  {OUTPUT_DIR / 'bar_Y_by_branch_quintile.png'}
""")
