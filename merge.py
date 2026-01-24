import pandas as pd
import numpy as np
from pathlib import Path

# 1) FILE PATHS (keep your paths)
path_demo = "/Users/tianyu/Desktop/ECO225/Project/usa_00003_cleaned.csv"
path_ppp  = "/Users/tianyu/Desktop/ECO225/Project/PPP_data_150k_plus.csv"

# Output folder = same folder as your input files
out_dir = Path(path_demo).resolve().parent

# 2) FIPS -> state abbreviation
fips_to_abbr = {
    1:'AL',2:'AK',4:'AZ',5:'AR',6:'CA',8:'CO',9:'CT',10:'DE',
    11:'DC',12:'FL',13:'GA',15:'HI',16:'ID',17:'IL',18:'IN',
    19:'IA',20:'KS',21:'KY',22:'LA',23:'ME',24:'MD',25:'MA',
    26:'MI',27:'MN',28:'MS',29:'MO',30:'MT',31:'NE',32:'NV',
    33:'NH',34:'NJ',35:'NM',36:'NY',37:'NC',38:'ND',39:'OH',
    40:'OK',41:'OR',42:'PA',44:'RI',45:'SC',46:'SD',47:'TN',
    48:'TX',49:'UT',50:'VT',51:'VA',53:'WA',54:'WV',55:'WI',
    56:'WY'
}
valid_states = set(fips_to_abbr.values())  # 50 states + DC

print("Loading datasets...")
df_demo = pd.read_csv(path_demo)
df_ppp  = pd.read_csv(path_ppp)
print("Data loaded successfully.")

# ---------------------------------------------------------
# 3) CLEAN PPP (PPP as main, drop territories)
# ---------------------------------------------------------
df_ppp["State"] = df_ppp["State"].astype(str).str.strip().str.upper()
df_ppp = df_ppp[df_ppp["State"].isin(valid_states)].copy()   # drop PR/GU/VI/AS/MP/XX automatically

df_ppp["JobsRetained"] = pd.to_numeric(df_ppp["JobsRetained"], errors="coerce").fillna(0)

# PPP aggregated to state exposure (this is what we "attach" to each person)
ppp_state = (
    df_ppp.groupby("State", as_index=False)
          .agg(
              Total_Loans=("LoanRange", "size"),
              JobsRetained=("JobsRetained", "sum")
          )
          .rename(columns={"State": "State_Abbr"})
)

print("PPP aggregation complete.")

# ---------------------------------------------------------
# 4) PREPARE IPUMS (person-level, DO NOT collapse)
# ---------------------------------------------------------
df_demo["State_Abbr"] = df_demo["STATEFIP"].map(fips_to_abbr)
df_demo = df_demo[df_demo["State_Abbr"].isin(valid_states)].copy()

# HINSEMP coding (based on IPUMS codebook: 1=No, 2=Yes)
df_demo["Has_Employer_Ins"] = (df_demo["HINSEMP"] == 2).astype(int)

# ---------------------------------------------------------
# 5) PPP per-capita intensity (need population proxy from IPUMS weights)
# ---------------------------------------------------------
pop_state = (
    df_demo.groupby("State_Abbr", as_index=False)
           .agg(Total_Population_Sample=("PERWT", "sum"))
)

ppp_state = ppp_state.merge(pop_state, on="State_Abbr", how="left", validate="1:1")

ppp_state["Loans_per_100k"] = ppp_state["Total_Loans"] / ppp_state["Total_Population_Sample"] * 100000
ppp_state["Jobs_per_100"]   = ppp_state["JobsRetained"] / ppp_state["Total_Population_Sample"] * 100

# ---------------------------------------------------------
# 6) MERGE: attach PPP exposure to EACH PERSON (PPP as main idea)
#    keep only people in states that exist in PPP_state (inner)
# ---------------------------------------------------------
person_level = df_demo.merge(
    ppp_state[["State_Abbr", "Total_Loans", "JobsRetained", "Loans_per_100k", "Jobs_per_100"]],
    on="State_Abbr",
    how="inner",
    validate="m:1"
)

# ---------------------------------------------------------
# 7) EXPORT to same folder
# ---------------------------------------------------------
out_person = out_dir / "person_level_with_ppp.csv"
out_pppstate = out_dir / "ppp_state_exposure.csv"

person_level.to_csv(out_person, index=False)
ppp_state.to_csv(out_pppstate, index=False)

print("✅ Saved person-level file:", out_person)
print("✅ Saved PPP state exposure file:", out_pppstate)
print("Rows (person-level):", len(person_level), "Cols:", person_level.shape[1])
print("PPP columns missing (should be 0):")
print(person_level[["Total_Loans","JobsRetained","Loans_per_100k","Jobs_per_100"]].isna().sum())