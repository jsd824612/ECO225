import pandas as pd

ACS_PATH  = "/Users/tianyu/Desktop/ECO225/Project/ACSDT5Y2020.C27004_2026-01-30T162308/ACSDT5Y2020.C27004-Data.csv"
PPP_AGG_PATH = "/Users/tianyu/Desktop/ECO225/Project/ppp_county_agg.csv"
OUT_PATH     = "/Users/tianyu/Desktop/ECO225/Project/ppp_x_acs_county_merged.csv"

# --- Load ACS ---
acs = pd.read_csv(ACS_PATH, dtype=str)
acs.columns = [c.strip() for c in acs.columns]
acs["COUNTY_FIPS"] = acs["GEO_ID"].astype(str).str.extract(r"US(\d{5})")[0]
acs = acs.dropna(subset=["COUNTY_FIPS"]).copy()

# Convert needed columns to numeric
cols_19_64 = ["C27004_006E","C27004_007E","C27004_008E","C27004_016E","C27004_017E","C27004_018E"]
for c in cols_19_64:
    acs[c] = pd.to_numeric(acs[c], errors="coerce")

# --- For each sex, pick (total, insured, uninsured) by size ---
male_triplet   = ["C27004_006E","C27004_007E","C27004_008E"]
female_triplet = ["C27004_016E","C27004_017E","C27004_018E"]

def classify_triplet(row, triplet):
    vals = row[triplet]
    # total should be the largest number
    total_col = vals.idxmax()
    other = [c for c in triplet if c != total_col]
    # insured is usually larger than uninsured
    insured_col = vals[other].idxmax()
    uninsured_col = [c for c in other if c != insured_col][0]
    return total_col, insured_col, uninsured_col

# Determine columns using first non-missing row as reference
sample_row = acs[male_triplet + female_triplet].dropna().iloc[0]

m_total, m_ins, m_unins = classify_triplet(sample_row, male_triplet)
f_total, f_ins, f_unins = classify_triplet(sample_row, female_triplet)

print("Male: total/insured/uninsured =", m_total, m_ins, m_unins)
print("Female: total/insured/uninsured =", f_total, f_ins, f_unins)

acs["pop_19_64"] = acs[m_total] + acs[f_total]
acs["uninsured_19_64"] = acs[m_unins] + acs[f_unins]
acs["uninsured_rate_19_64"] = acs["uninsured_19_64"] / acs["pop_19_64"]

acs_keep = acs[["COUNTY_FIPS", "NAME", "uninsured_19_64", "pop_19_64", "uninsured_rate_19_64"]].copy()

# --- Load PPP county agg ---
ppp = pd.read_csv(PPP_AGG_PATH, dtype=str)
ppp.columns = [c.strip() for c in ppp.columns]
ppp["COUNTY_FIPS"] = ppp["COUNTY"].astype(str).str.zfill(5)

for c in ["n_loans", "total_jobs", "mean_jobs"]:
    if c in ppp.columns:
        ppp[c] = pd.to_numeric(ppp[c], errors="coerce")

# --- Merge & export ---
merged = ppp.merge(acs_keep, on="COUNTY_FIPS", how="left")
merged.to_csv(OUT_PATH, index=False)

print("\nSaved:", OUT_PATH)
print("Rows:", len(merged))
print("ACS match rate:", merged["uninsured_rate_19_64"].notna().mean())
