"""
ECO225 Project 2 — Regressions (Section 2.3)
Tianyu Zhang

OUTPUT: Outputs/regressions/

    Table 1: OLS Progressive Controls (4 columns + benchmark)
    Table 2: Mechanism, Subsamples, Robustness (5 columns)

    Total: 8 OLS regressions + 1 benchmark

Requirements:
    pip install pandas numpy statsmodels stargazer
"""

from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.api as sm
from stargazer.stargazer import Stargazer

# ============================================================
# 0)  PATHS
# ============================================================
PROJECT_ROOT = Path("/Users/tianyu/Desktop/eco225-project-jsd824612")
MERGED_CSV   = PROJECT_ROOT / "Data_merged" / "merged_county_data.csv"

OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "regressions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1)  LOAD & CONSTRUCT VARIABLES
# ============================================================
print("=" * 60)
print("LOADING DATA")
print("=" * 60)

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
df["XZ"]   = df["X"] * df["Z"]
df["X_sq"] = df["X"] ** 2

# Regression sample: drop missing, keep finite
df_reg = df.dropna(subset=["Y", "X", "Z", "loans_per_estab",
                            "job_creation_rate", "estabs_entry_rate"]).copy()
df_reg = df_reg[np.isfinite(df_reg["Y"]) & np.isfinite(df_reg["Z"])].copy()
print(f"  Regression sample: N = {len(df_reg)}")


# ============================================================
# 2)  TABLE 1 — Progressive OLS
# ============================================================
print("\n" + "=" * 60)
print("TABLE 1: OLS — Progressive Controls")
print("=" * 60)

# Benchmark: Y on X only (does not count toward the 8)
m0 = sm.OLS(df_reg["Y"], sm.add_constant(df_reg[["X"]])).fit()

# Col 1: + firm size + job creation rate
m1 = sm.OLS(df_reg["Y"], sm.add_constant(
    df_reg[["X", "Z", "job_creation_rate"]])).fit()

# Col 2: + PPP loan penetration
m2 = sm.OLS(df_reg["Y"], sm.add_constant(
    df_reg[["X", "Z", "loans_per_estab", "job_creation_rate"]])).fit()

# Col 3: + interaction X * Z
m3 = sm.OLS(df_reg["Y"], sm.add_constant(
    df_reg[["X", "Z", "XZ", "loans_per_estab", "job_creation_rate"]])).fit()

star1 = Stargazer([m0, m1, m2, m3])
star1.title("Table 1: OLS Regressions — Does ESI Coverage Predict PPP Job Retention?")
star1.custom_columns(["Benchmark", "+ Firm Size", "+ Controls", "+ Interaction"], [1, 1, 1, 1])
star1.covariate_order(["X", "Z", "XZ", "loans_per_estab", "job_creation_rate"])
star1.rename_covariates({
    "X": "ESI Coverage Rate",
    "Z": "Log Firm Size",
    "XZ": "ESI × Firm Size",
    "loans_per_estab": "PPP Loans per Estab",
    "job_creation_rate": "Job Creation Rate",
})
star1.show_model_numbers(False)

with open(OUTPUT_DIR / "table1_ols.html", "w") as f:
    f.write(star1.render_html())
print(f"  Saved: {OUTPUT_DIR / 'table1_ols.html'}")

for i, (lab, m) in enumerate(zip(
    ["Benchmark", "+Firm Size", "+Controls", "+Interaction"],
    [m0, m1, m2, m3])):
    print(f"    {lab}: R² = {m.rsquared:.4f}")


# ============================================================
# 3)  TABLE 2 — Mechanism, Subsamples, Robustness
# ============================================================
print("\n" + "=" * 60)
print("TABLE 2: Mechanism, Subsamples, Robustness")
print("=" * 60)

# Col 4: Mechanism — does ESI predict firm size? (Dep var = Z)
m4 = sm.OLS(df_reg["Z"], sm.add_constant(
    df_reg[["X", "job_creation_rate", "estabs_entry_rate"]])).fit()

# Col 5: Subsample — high firm size counties only
df_hi = df_reg[df_reg["Z"] >= df_reg["Z"].median()].copy()
m5 = sm.OLS(df_hi["Y"], sm.add_constant(
    df_hi[["X", "Z", "loans_per_estab", "job_creation_rate"]])).fit()

# Col 6: Subsample — low firm size counties only
df_lo = df_reg[df_reg["Z"] < df_reg["Z"].median()].copy()
m6 = sm.OLS(df_lo["Y"], sm.add_constant(
    df_lo[["X", "Z", "loans_per_estab", "job_creation_rate"]])).fit()

# Col 7: Nonlinearity — X + X²
m7 = sm.OLS(df_reg["Y"], sm.add_constant(
    df_reg[["X", "X_sq", "Z", "loans_per_estab", "job_creation_rate"]])).fit()

# Col 8: 3-group dummy interaction (baseline = Small firm counties)
df_reg["Z_tercile"] = pd.qcut(df_reg["Z"], 3, labels=["Small", "Medium", "Large"])
df_reg["D_medium"]   = (df_reg["Z_tercile"] == "Medium").astype(int)
df_reg["D_large"]    = (df_reg["Z_tercile"] == "Large").astype(int)
df_reg["X_D_medium"] = df_reg["X"] * df_reg["D_medium"]
df_reg["X_D_large"]  = df_reg["X"] * df_reg["D_large"]

m8 = sm.OLS(df_reg["Y"], sm.add_constant(
    df_reg[["X", "D_medium", "D_large",
            "X_D_medium", "X_D_large",
            "loans_per_estab", "job_creation_rate"]])).fit()

star2 = Stargazer([m4, m5, m6, m7, m8])
star2.title("Table 2: Mechanism Tests, Subsample Analysis, and Robustness Checks")
star2.custom_columns(
    ["Mechanism\n(Dep: Z)", "High Firm\nSize", "Low Firm\nSize",
     "Nonlinear", "Firm Size\nGroups"],
    [1, 1, 1, 1, 1])
star2.covariate_order([
    "X", "X_sq", "Z",
    "D_medium", "D_large", "X_D_medium", "X_D_large",
    "loans_per_estab", "job_creation_rate", "estabs_entry_rate"])
star2.rename_covariates({
    "X": "ESI Coverage Rate",
    "X_sq": "ESI Coverage Rate²",
    "Z": "Log Firm Size",
    "D_medium": "Medium Firm Dummy",
    "D_large": "Large Firm Dummy",
    "X_D_medium": "ESI × Medium Firm",
    "X_D_large": "ESI × Large Firm",
    "loans_per_estab": "PPP Loans per Estab",
    "job_creation_rate": "Job Creation Rate",
    "estabs_entry_rate": "Estab Entry Rate",
})
star2.show_model_numbers(False)

with open(OUTPUT_DIR / "table2_mechanism.html", "w") as f:
    f.write(star2.render_html())
print(f"  Saved: {OUTPUT_DIR / 'table2_mechanism.html'}")

for lab, m in zip(
    ["Mechanism (Z~X)", "High Z subsample", "Low Z subsample",
     "Nonlinear", "Firm Size Groups"],
    [m4, m5, m6, m7, m8]):
    print(f"    {lab}: R² = {m.rsquared:.4f}, N = {int(m.nobs)}")


# ============================================================
# DONE
# ============================================================
print("\n" + "=" * 60)
print("REGRESSIONS COMPLETE!")
print("=" * 60)
print(f"""
Saved to {OUTPUT_DIR}:
  table1_ols.html          4 columns (benchmark + 3 progressive)
  table2_mechanism.html    5 columns (mechanism + subsamples + robustness)

Total: 8 OLS regressions + 1 benchmark
""")