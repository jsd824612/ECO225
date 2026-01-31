import pandas as pd

PPP_PATH = "/Users/tianyu/Desktop/ECO225/Project/PPP_data_150k_plus.csv"
CW_PATH  = "/Users/tianyu/Desktop/ECO225/Project/ZIP_COUNTY_092025.xlsx"
OUT_PATH = "/Users/tianyu/Desktop/ECO225/Project/ppp_county_agg.csv"

# -----------------------------
# 1) Load PPP
# -----------------------------
ppp = pd.read_csv(PPP_PATH, dtype={"Zip": str, "State": str})
ppp["Zip5"] = ppp["Zip"].astype(str).str.extract(r"(\d{5})")[0]

# drop missing Zip5
ppp = ppp.dropna(subset=["Zip5"])
ppp["Zip5"] = ppp["Zip5"].str.zfill(5)

# -----------------------------
# 2) Load Crosswalk (ZIP -> COUNTY)
# -----------------------------
cw = pd.read_excel(CW_PATH, dtype=str)
cw.columns = [c.strip() for c in cw.columns]

zip_col = [c for c in cw.columns if "ZIP" in c.upper()][0]
county_col = [c for c in cw.columns if "COUNTY" in c.upper()][0]
ratio_cols = [c for c in cw.columns if "RATIO" in c.upper()]

cw[zip_col] = cw[zip_col].astype(str).str.extract(r"(\d{5})")[0].str.zfill(5)

# choose max-ratio county per ZIP if ratio exists (typical main spec)
if ratio_cols:
    r = ratio_cols[0]
    cw[r] = pd.to_numeric(cw[r], errors="coerce")
    cw = cw.sort_values(r, ascending=False).drop_duplicates(zip_col)

cw = cw[[zip_col, county_col]].dropna()

# -----------------------------
# 3) Merge PPP -> County
# -----------------------------
m = ppp.merge(cw, left_on="Zip5", right_on=zip_col, how="left")

# keep only matched counties
m = m.dropna(subset=[county_col]).copy()

# -----------------------------
# 4) Identify numeric columns if present
# -----------------------------
# Common PPP columns you might have (depends on version)
possible_amount_cols = ["LoanAmount", "CurrentApprovalAmount", "InitialApprovalAmount"]
possible_jobs_cols   = ["JobsRetained", "JobsReported"]

amount_col = next((c for c in possible_amount_cols if c in m.columns), None)
jobs_col   = next((c for c in possible_jobs_cols if c in m.columns), None)

if amount_col:
    m[amount_col] = pd.to_numeric(m[amount_col], errors="coerce")
if jobs_col:
    m[jobs_col] = pd.to_numeric(m[jobs_col], errors="coerce")

# -----------------------------
# 5) County-level aggregation
# -----------------------------
agg_dict = {
    "n_loans": ("Zip5", "size"),
}

if amount_col:
    agg_dict.update({
        "total_loan_amount": (amount_col, "sum"),
        "mean_loan_amount": (amount_col, "mean"),
        "median_loan_amount": (amount_col, "median"),
    })

if jobs_col:
    agg_dict.update({
        "total_jobs": (jobs_col, "sum"),
        "mean_jobs": (jobs_col, "mean"),
    })

county_agg = (
    m.groupby(county_col, as_index=False)
     .agg(**agg_dict)
)

# optional: keep county as string, padded if it looks like FIPS
county_agg[county_col] = county_agg[county_col].astype(str).str.strip()

# -----------------------------
# 6) Export
# -----------------------------
county_agg.to_csv(OUT_PATH, index=False)
print("Saved:", OUT_PATH)
print("Rows (counties):", len(county_agg))
print("Columns:", list(county_agg.columns))
