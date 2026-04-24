"""
ECO225 Project 2 — Causal Analysis Attempt (Cross-Border Pairs + Geo-RDD)
Tianyu Zhang

OUTPUT: Outputs/causal/
    fig_border_scatter.png       Scatter: dX vs dY
    fig_border_direction.png     Bar chart: % same direction
    map7_border_counties_Y.png   Border counties colored by Y (Safe Title)
    map8_border_counties_X.png   Border counties colored by X (Safe Title)
    table3_border_pairs.html     3-column regression table
    fig_firm_level_rdd.png       [NEW] True Geographic RDD Plot at OH-PA border
    table_rdd_bonus.html         [NEW] RDD Formal Regression Table
"""

from pathlib import Path
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from stargazer.stargazer import Stargazer

# ============================================================
# 0)  PATHS
# ============================================================
PROJECT_ROOT = Path("/Users/tianyu/Desktop/eco225-project-jsd824612")
MERGED_CSV   = PROJECT_ROOT / "Data_merged" / "merged_county_data.csv"
SHAPEFILE    = PROJECT_ROOT / "Data_raw" / "cb_2021_us_county_20m" / "cb_2021_us_county_20m.shp"
OUTPUT_DIR   = PROJECT_ROOT / "Outputs" / "causal"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXCLUDE_FIPS = {"02", "15", "60", "66", "69", "72", "78"}

# ============================================================
# 1)  LOAD COUNTY DATA
# ============================================================
print("=" * 60)
print("LOADING DATA")
print("=" * 60)

print("Loading county data...")
df = pd.read_csv(MERGED_CSV, dtype={"FIPS": str})
df["FIPS"] = df["FIPS"].str.zfill(5)
for col in df.columns:
    if col not in ("FIPS", "county_name"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

df["workingage_pop"] = df["male_19to64_total"] + df["female_19to64_total"]
df["Y"] = (df["PPP_JobsRetained"] / df["workingage_pop"]) * 1000
df["X"] = (df["male_19to64_with_esi"] + df["female_19to64_with_esi"]) / df["workingage_pop"]
df["Z"] = np.log(df["emp"] / df["estabs"])
df["loans_per_estab"] = df["PPP_LoanCount"] / df["estabs"]
df["state_fips"] = df["FIPS"].str[:2]
print(f"  Counties loaded: {len(df)}")

# ============================================================
# 2)  LOAD SHAPEFILE & FIND CROSS-BORDER PAIRS
# ============================================================
print("\nLoading shapefile...")
shp = gpd.read_file(SHAPEFILE)
if "GEOID" in shp.columns:
    shp["FIPS"] = shp["GEOID"].astype(str).str.zfill(5)
else:
    shp["FIPS"] = shp["STATEFP"].str.zfill(2) + shp["COUNTYFP"].str.zfill(3)

shp["st"] = shp["FIPS"].str[:2]
conus = shp[~shp["st"].isin(EXCLUDE_FIPS)].copy()

conus = conus.merge(df[["FIPS", "Y", "X"]], on="FIPS", how="left")
states = conus.dissolve(by="st").reset_index()

print("Finding cross-border pairs (spatial join, may take 60 sec)...")
left  = conus[["FIPS", "st", "geometry"]].copy()
right = conus[["FIPS", "st", "geometry"]].copy()
right.columns = ["FIPS_n", "st_n", "geometry"]

touching = gpd.sjoin(left, right, how="inner", predicate="intersects")
cross = touching[(touching["st"] != touching["st_n"]) &
                  (touching["FIPS"] < touching["FIPS_n"])].copy()

print(f"  Cross-border pairs found: {len(cross)}")
border_fips = set(cross["FIPS"].unique()) | set(cross["FIPS_n"].unique())
conus["is_border"] = conus["FIPS"].isin(border_fips).astype(int)

# ============================================================
# 3)  BUILD PAIR-LEVEL DATASET
# ============================================================
print("\nBuilding pair dataset...")
county_vars = df[["FIPS", "Y", "X", "Z", "loans_per_estab",
                   "job_creation_rate", "state_fips"]].dropna().copy()

pairs = cross[["FIPS", "FIPS_n"]].merge(county_vars, on="FIPS", how="inner").rename(
    columns={"Y": "Y_A", "X": "X_A", "Z": "Z_A", "loans_per_estab": "loans_A", "job_creation_rate": "jcr_A", "state_fips": "st_A"})
pairs = pairs.merge(county_vars.rename(columns={"FIPS": "FIPS_n"}), on="FIPS_n", how="inner").rename(
    columns={"Y": "Y_B", "X": "X_B", "Z": "Z_B", "loans_per_estab": "loans_B", "job_creation_rate": "jcr_B", "state_fips": "st_B"})

pairs["dY"] = pairs["Y_A"] - pairs["Y_B"]
pairs["dX"] = pairs["X_A"] - pairs["X_B"]
pairs["dZ"] = pairs["Z_A"] - pairs["Z_B"]
pairs["dLoans"] = pairs["loans_A"] - pairs["loans_B"]
pairs["dJCR"] = pairs["jcr_A"] - pairs["jcr_B"]
pairs["same_direction"] = ((pairs["dX"] > 0) & (pairs["dY"] > 0)) | ((pairs["dX"] < 0) & (pairs["dY"] < 0))

n_consistent = pairs["same_direction"].sum()
n_total = len(pairs)
pct = n_consistent / n_total * 100

# ============================================================
# 4 & 5) FIGURES A & B
# ============================================================
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(pairs["dX"], pairs["dY"], alpha=0.3, s=15, color="steelblue", edgecolors="none")
z_coef = np.polyfit(pairs["dX"], pairs["dY"], 1)
x_line = np.linspace(pairs["dX"].min(), pairs["dX"].max(), 100)
ax.plot(x_line, z_coef[0] * x_line + z_coef[1], "r-", linewidth=2)
ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
ax.set_xlabel("ΔESI Coverage Rate (County A − County B)", fontsize=12)
ax.set_ylabel("ΔJobs Retained per 1,000 (County A − County B)", fontsize=12)
ax.set_title("Cross-Border County Pairs:\nDifference in ESI vs Difference in Job Retention", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_border_scatter.png", dpi=300, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(["Same Direction\n(supports X→Y)", "Opposite Direction"], [pct, 100 - pct], color=["steelblue", "lightcoral"], alpha=0.8)
ax.set_ylabel("% of Border County Pairs", fontsize=12)
ax.set_title(f"Do Higher-ESI Counties Retain More Jobs?\n({n_consistent}/{n_total} pairs = {pct:.1f}%)", fontsize=13, fontweight="bold")
ax.set_ylim(0, 100)
for bar, val in zip(bars, [pct, 100 - pct]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{val:.1f}%", ha="center", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_border_direction.png", dpi=300, bbox_inches="tight")
plt.close()

# ============================================================
# 6 & 7) MAP 7 & 8 
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(16, 10))
conus[conus["is_border"] == 0].plot(ax=ax, color="#e8e8e8", edgecolor="white", linewidth=0.15)
border_y = conus[(conus["is_border"] == 1) & (conus["Y"].notna())].copy()
border_y.plot(ax=ax, column="Y", cmap="YlOrRd", edgecolor="white", linewidth=0.15, scheme="quantiles", k=5, legend=True,
    legend_kwds={"title": "Jobs per 1,000\n(border counties only)", "loc": "lower left", "fontsize": 9})
states.boundary.plot(ax=ax, color="black", linewidth=1.0)
ax.set_title("PPP Job Retention in State-Border Counties\nCross-Border Sample for Tighter Geographic Comparison", fontsize=15, fontweight="bold", pad=15)
ax.set_axis_off()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "map7_border_counties_Y.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

fig, ax = plt.subplots(1, 1, figsize=(16, 10))
conus[conus["is_border"] == 0].plot(ax=ax, color="#e8e8e8", edgecolor="white", linewidth=0.15)
border_x = conus[(conus["is_border"] == 1) & (conus["X"].notna())].copy()
border_x.plot(ax=ax, column="X", cmap="YlGnBu", edgecolor="white", linewidth=0.15, scheme="quantiles", k=5, legend=True,
    legend_kwds={"title": "ESI Coverage Rate\n(border counties only)", "loc": "lower left", "fontsize": 9})
states.boundary.plot(ax=ax, color="black", linewidth=1.0)
ax.set_title("ESI Coverage in State-Border Counties\nAdjacent Counties Highlight State-Level Policy Variation", fontsize=15, fontweight="bold", pad=15)
ax.set_axis_off()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "map8_border_counties_X.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

# ============================================================
# 8)  TABLE 3 — Cross-Border Pair Regressions
# ============================================================
p1 = sm.OLS(pairs["dY"], sm.add_constant(pairs[["dX"]])).fit(cov_type="HC1")
p2 = sm.OLS(pairs["dY"], sm.add_constant(pairs[["dX", "dZ"]])).fit(cov_type="HC1")
p3 = sm.OLS(pairs["dY"], sm.add_constant(pairs[["dX", "dZ", "dLoans", "dJCR"]])).fit(cov_type="HC1")
star3 = Stargazer([p1, p2, p3])
star3.title("Table 3: Cross-Border Pair Regressions (ΔY on ΔX)")
star3.custom_columns(["Bivariate", "+ ΔFirm Size", "+ All Controls"], [1, 1, 1])
star3.covariate_order(["dX", "dZ", "dLoans", "dJCR"])
star3.rename_covariates({"dX": "ΔESI Coverage Rate", "dZ": "ΔLog Firm Size", "dLoans": "ΔPPP Loans per Estab", "dJCR": "ΔJob Creation Rate"})
star3.show_model_numbers(False)
with open(OUTPUT_DIR / "table3_border_pairs.html", "w") as f:
    f.write(star3.render_html())

# ============================================================
# 9)  BONUS: TRUE GEOGRAPHIC RDD (FIRM-LEVEL OH vs PA)
# ============================================================
print("\n" + "=" * 60)
print("BONUS: FIRM-LEVEL GEOGRAPHIC RDD (OHIO vs PENNSYLVANIA)")
print("=" * 60)

PPP_CSV = PROJECT_ROOT / "Data_raw" / "PPP_data_150k_plus.csv"
ZIP_CSV = PROJECT_ROOT / "Data_raw" / "simplemaps_uszips_basicv1.94" / "uszips.csv"

if PPP_CSV.exists() and ZIP_CSV.exists():
    print("Loading firm-level PPP data and ZIP coordinates...")
    ppp = pd.read_csv(PPP_CSV, usecols=["Zip", "State", "JobsRetained"])
    ppp["Zip5"] = ppp["Zip"].astype(str).str.split(".").str[0].str.zfill(5).str[:5]
    ppp["JobsRetained"] = pd.to_numeric(ppp["JobsRetained"], errors="coerce").fillna(0)

    zips = pd.read_csv(ZIP_CSV, dtype={"zip": str})[["zip", "lat", "lng"]].rename(columns={"zip": "Zip5"})

    # Merge and filter to OH and PA
    ppp_rdd = ppp[ppp["State"].isin(["OH", "PA"])].merge(zips, on="Zip5", how="inner")
    ppp_rdd = ppp_rdd.dropna(subset=["lat", "lng"]).copy()

    # Convert to GeoDataFrame and project to EPSG:5070 (meters) for accurate distance calculations
    gdf_rdd = gpd.GeoDataFrame(
        ppp_rdd,
        geometry=gpd.points_from_xy(ppp_rdd.lng, ppp_rdd.lat),
        crs="EPSG:4326"
    ).to_crs("EPSG:5070")

    # Get state polygons for distance calculation
    states_proj = states.to_crs("EPSG:5070")
    ohio_poly = states_proj[states_proj["st"] == "39"].geometry.iloc[0]  # OH FIPS = 39
    penn_poly = states_proj[states_proj["st"] == "42"].geometry.iloc[0]  # PA FIPS = 42

    print("Calculating precise distances to the border...")
    # For OH firms, distance is to PA poly; for PA firms, distance is to OH poly
    oh_firms = gdf_rdd[gdf_rdd["State"] == "OH"].copy()
    oh_firms["dist_km"] = oh_firms.geometry.distance(penn_poly) / 1000
    oh_firms["running_var"] = -oh_firms["dist_km"]  # Ohio is on the negative side of the cutoff

    pa_firms = gdf_rdd[gdf_rdd["State"] == "PA"].copy()
    pa_firms["dist_km"] = pa_firms.geometry.distance(ohio_poly) / 1000
    pa_firms["running_var"] = pa_firms["dist_km"]   # PA is on the positive side of the cutoff

    rdd_sample = pd.concat([oh_firms, pa_firms])

    # Filter Bandwidth (Firms strictly within 50 km of the border)
    BANDWIDTH = 50
    rdd_bw = rdd_sample[rdd_sample["dist_km"] <= BANDWIDTH].copy()
    print(f"Firms within {BANDWIDTH}km of border: {len(rdd_bw)}")

    # Plotting the RDD Jump
    print("Generating RDD plot...")
    fig, ax = plt.subplots(figsize=(10, 6))

    # Bin the data for the scatter plot (every 2 km)
    rdd_bw["bin_center"] = (rdd_bw["running_var"] // 2) * 2 + 1
    binned = rdd_bw.groupby("bin_center")["JobsRetained"].mean().reset_index()

    ax.scatter(binned["bin_center"], binned["JobsRetained"], s=60, alpha=0.7, color="dimgray", edgecolors="white")

    # Fit local linear regression lines for OH (left) and PA (right)
    oh_data = rdd_bw[rdd_bw["running_var"] < 0]
    pa_data = rdd_bw[rdd_bw["running_var"] > 0]

    if len(oh_data) > 10 and len(pa_data) > 10:
        oh_fit = np.polyfit(oh_data["running_var"], oh_data["JobsRetained"], 1)
        pa_fit = np.polyfit(pa_data["running_var"], pa_data["JobsRetained"], 1)

        x_oh = np.linspace(-BANDWIDTH, 0, 100)
        x_pa = np.linspace(0, BANDWIDTH, 100)

        ax.plot(x_oh, np.polyval(oh_fit, x_oh), color="steelblue", lw=3, label="Ohio (OH) Trend")
        ax.plot(x_pa, np.polyval(pa_fit, x_pa), color="firebrick", lw=3, label="Pennsylvania (PA) Trend")

    ax.axvline(0, color="black", linestyle="--", lw=2, label="State Border (Cutoff = 0)")
    ax.set_xlabel("Distance to Border (km)  [ Negative = OH, Positive = PA ]", fontsize=12)
    ax.set_ylabel("Average PPP Jobs Retained per Firm", fontsize=12)
    ax.set_title(f"Firm-Level Geographic RDD: Job Retention at the OH-PA Border\n(Local Linear Fit within {BANDWIDTH}km bandwidth)", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    outpath_rdd = OUTPUT_DIR / "fig_firm_level_rdd.png"
    plt.savefig(outpath_rdd, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved RDD Plot: {outpath_rdd}")

    # ============================================================
    # 10) RDD FORMAL REGRESSION (LOCAL LINEAR)
    # ============================================================
    print("\nRunning formal RDD local linear regression...")
    
    # Create dummy variable: Right (PA) = 1, Left (OH) = 0
    rdd_bw["is_PA"] = (rdd_bw["State"] == "PA").astype(int)
    
    # Create interaction term: allows for different slopes on each side of the border
    rdd_bw["interaction"] = rdd_bw["is_PA"] * rdd_bw["running_var"]
    
    # Run RDD regression with robust standard errors (HC1)
    X_rdd = sm.add_constant(rdd_bw[["is_PA", "running_var", "interaction"]])
    rdd_model = sm.OLS(rdd_bw["JobsRetained"], X_rdd).fit(cov_type="HC1")
    
    print("\n--- RDD Regression Results ---")
    print(f"Jump at Cutoff (is_PA): {rdd_model.params['is_PA']:.2f} jobs")
    print(f"P-value of Jump:        {rdd_model.pvalues['is_PA']:.4f}")
    
    # Export RDD results to an HTML table
    star_rdd = Stargazer([rdd_model])
    star_rdd.title("Bonus: Firm-Level Geographic RDD at OH-PA Border")
    star_rdd.rename_covariates({
        "is_PA": "State Border Jump (PA vs OH)",
        "running_var": "Distance to Border (km)",
        "interaction": "Distance × State Dummy"
    })
    with open(OUTPUT_DIR / "table_rdd_bonus.html", "w") as f:
        f.write(star_rdd.render_html())
    print(f"  Saved RDD Table: {OUTPUT_DIR / 'table_rdd_bonus.html'}")

else:
    print("PPP or ZIP CSV not found. Skipping RDD bonus section.")

print("\n" + "=" * 60)
print("CAUSAL ANALYSIS COMPLETE!")
print("=" * 60)