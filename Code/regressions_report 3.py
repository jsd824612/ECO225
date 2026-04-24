import pandas as pd
import numpy as np
import statsmodels.api as sm
from stargazer.stargazer import Stargazer
from IPython.display import display, HTML

# Load data
df = pd.read_csv("/Users/tianyu/Desktop/eco225-project-jsd824612/Data_merged/merged_county_data.csv", dtype={"FIPS": str})

for col in df.columns:
    if col not in ("FIPS", "county_name"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Construct variables
df["workingage_pop"] = df["male_19to64_total"] + df["female_19to64_total"]
df["Y"] = (df["PPP_JobsRetained"] / df["workingage_pop"]) * 1000
df["X"] = (df["male_19to64_with_esi"] + df["female_19to64_with_esi"]) / df["workingage_pop"]
df["Z"] = np.log(df["emp"] / df["estabs"])
df["loans_per_estab"] = df["PPP_LoanCount"] / df["estabs"]
df["XZ"] = df["X"] * df["Z"]

# Clean
df_reg = df.dropna(subset=["Y", "X", "Z", "loans_per_estab", "job_creation_rate"]).copy()
df_reg = df_reg[np.isfinite(df_reg["Y"]) & np.isfinite(df_reg["Z"])]

# Col 0: Y on X (benchmark)
m0 = sm.OLS(df_reg["Y"], sm.add_constant(df_reg[["X"]])).fit()

# Col 1: Y on X + Z + job_creation_rate
m1 = sm.OLS(df_reg["Y"], sm.add_constant(df_reg[["X", "Z", "job_creation_rate"]])).fit()

# Col 2: Y on X + Z + loans_per_estab + job_creation_rate
m2 = sm.OLS(df_reg["Y"], sm.add_constant(df_reg[["X", "Z", "loans_per_estab", "job_creation_rate"]])).fit()

# Col 3: Y on X + Z + X*Z + loans_per_estab + job_creation_rate
m3 = sm.OLS(df_reg["Y"], sm.add_constant(df_reg[["X", "Z", "XZ", "loans_per_estab", "job_creation_rate"]])).fit()

# Stargazer table
star = Stargazer([m0, m1, m2, m3])
star.title("Table 1: OLS Regressions — PPP Job Retention")
star.custom_columns(["Benchmark", "+ Firm Size", "+ Controls", "+ Interaction"], [1, 1, 1, 1])
star.covariate_order(["X", "Z", "XZ", "loans_per_estab", "job_creation_rate"])
star.rename_covariates({
    "X": "ESI Coverage Rate",
    "Z": "Log Firm Size",
    "XZ": "ESI × Firm Size",
    "loans_per_estab": "PPP Loans per Estab",
    "job_creation_rate": "Job Creation Rate",
})
star.show_model_numbers(False)

display(HTML(star.render_html()))
html = star.render_html()
with open("/Users/tianyu/Desktop/eco225-project-jsd824612/Outputs/regression_table.html", "w") as f:
    f.write(html)
print("Table saved! Open Outputs/regression_table.html in Chrome to see it.")