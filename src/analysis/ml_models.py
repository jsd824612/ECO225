"""
ECO225 Final Project — Machine Learning: Regression Tree & Random Forest
Tianyu Zhang

PURPOSE:
    Apply regression trees and random forests to predict PPP job retention,
    compare with OLS results, and extract nonlinear patterns that linear
    models cannot capture.

OUTPUT: Outputs/ml/
    tree_preferred.png          Regression tree (preferred spec)
    tree_kitchensink.png        Regression tree (all variables)
    rf_importance.png           Random forest feature importance
    ols_vs_ml_comparison.png    Performance comparison table/chart

Requirements:
    pip install pandas numpy scikit-learn matplotlib statsmodels
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm

# ============================================================
# 0)  PATHS & DATA
# ============================================================
PROJECT_ROOT = Path("/Users/tianyu/Desktop/eco225-project-jsd824612")
MERGED_CSV   = PROJECT_ROOT / "Data_merged" / "merged_county_data.csv"
BRANCHES_CSV = PROJECT_ROOT / "Data_cleaned" / "fdic_branches_county.csv"
OUTPUT_DIR   = PROJECT_ROOT / "Outputs" / "ml"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

df = pd.read_csv(MERGED_CSV, dtype={"FIPS": str})
df["FIPS"] = df["FIPS"].str.zfill(5)
for col in df.columns:
    if col not in ("FIPS", "county_name"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Construct variables (same as regression_project2.py)
df["workingage_pop"] = df["male_19to64_total"] + df["female_19to64_total"]
df["Y"] = (df["PPP_JobsRetained"] / df["workingage_pop"]) * 1000
df["X"] = (df["male_19to64_with_esi"] + df["female_19to64_with_esi"]) / df["workingage_pop"]
df["Z"] = np.log(df["emp"] / df["estabs"])
df["loans_per_estab"] = df["PPP_LoanCount"] / df["estabs"]

# Merge scraped bank branch data
branches = pd.read_csv(BRANCHES_CSV, dtype={"FIPS": str})
branches["FIPS"] = branches["FIPS"].str.zfill(5)
df = df.merge(branches[["FIPS", "branch_count"]], on="FIPS", how="left")
df["branch_count"] = df["branch_count"].fillna(0)
df["branches_per_1k"] = (df["branch_count"] / df["workingage_pop"]) * 1000

# Prepare regression sample
features_all = [
    "X", "Z", "loans_per_estab", "job_creation_rate",
    "estabs_entry_rate", "job_destruction_rate",
    "net_job_creation_rate", "reallocation_rate",
    "estabs_exit_rate", "branches_per_1k"
]

df_ml = df.dropna(subset=["Y"] + features_all).copy()
df_ml = df_ml[np.isfinite(df_ml["Y"]) & np.isfinite(df_ml["Z"])].copy()
print(f"  ML sample size: N = {len(df_ml)}")


# ============================================================
# 1)  TRAIN/TEST SPLIT
# ============================================================
print("\n" + "=" * 60)
print("STEP 1: TRAIN/TEST SPLIT (80/20)")
print("=" * 60)

y = df_ml["Y"]

# Preferred specification features (matches OLS Table 1, Column 3)
preferred_features = ["X", "Z", "loans_per_estab", "job_creation_rate"]
X_preferred = df_ml[preferred_features]

# Kitchen sink features (all available economic variables)
X_kitchen = df_ml[features_all]

X_pref_train, X_pref_test, y_train, y_test = train_test_split(
    X_preferred, y, test_size=0.2, random_state=42
)
X_kit_train, X_kit_test, _, _ = train_test_split(
    X_kitchen, y, test_size=0.2, random_state=42
)

print(f"  Training set: {len(X_pref_train)} observations")
print(f"  Test set:     {len(X_pref_test)} observations")


# ============================================================
# 2)  REGRESSION TREE — PREFERRED SPECIFICATION
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: REGRESSION TREE — PREFERRED SPEC")
print("=" * 60)

tree_pref = DecisionTreeRegressor(
    max_depth=4,
    min_samples_split=50,
    min_samples_leaf=25,
    random_state=42
)
tree_pref.fit(X_pref_train, y_train)

y_pred_pref = tree_pref.predict(X_pref_test)
mse_pref = mean_squared_error(y_test, y_pred_pref)
r2_pref = r2_score(y_test, y_pred_pref)

print(f"  Tree depth: {tree_pref.get_depth()}")
print(f"  Number of leaves: {tree_pref.get_n_leaves()}")
print(f"  Test MSE:  {mse_pref:.2f}")
print(f"  Test R²:   {r2_pref:.4f}")

# Visualize preferred tree
feature_names_pref = ["ESI Coverage\nRate (X)",
                      "Log Firm\nSize (Z)",
                      "PPP Loans\nper Estab",
                      "Job Creation\nRate"]

fig, ax = plt.subplots(figsize=(24, 12))
plot_tree(tree_pref, filled=True, rounded=True,
          feature_names=feature_names_pref,
          fontsize=9, ax=ax,
          impurity=True, proportion=False)
ax.set_title("Regression Tree: PPP Job Retention (Preferred Specification)\n"
             f"Max Depth = 4 | Test R² = {r2_pref:.3f} | Test MSE = {mse_pref:.1f}",
             fontsize=16, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "tree_preferred.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'tree_preferred.png'}")


# ============================================================
# 3)  REGRESSION TREE — KITCHEN SINK
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: REGRESSION TREE — KITCHEN SINK")
print("=" * 60)

tree_kit = DecisionTreeRegressor(
    max_depth=4,
    min_samples_split=50,
    min_samples_leaf=25,
    random_state=42
)
tree_kit.fit(X_kit_train, y_train)

y_pred_kit = tree_kit.predict(X_kit_test)
mse_kit = mean_squared_error(y_test, y_pred_kit)
r2_kit = r2_score(y_test, y_pred_kit)

print(f"  Tree depth: {tree_kit.get_depth()}")
print(f"  Number of leaves: {tree_kit.get_n_leaves()}")
print(f"  Test MSE:  {mse_kit:.2f}")
print(f"  Test R²:   {r2_kit:.4f}")

# Visualize kitchen sink tree
feature_names_kit = ["ESI Rate (X)", "Log Firm Size (Z)",
                     "Loans/Estab", "Job Creation",
                     "Estab Entry", "Job Destruction",
                     "Net Job Creation", "Reallocation",
                     "Estab Exit", "Branches/1k"]

fig, ax = plt.subplots(figsize=(28, 14))
plot_tree(tree_kit, filled=True, rounded=True,
          feature_names=feature_names_kit,
          fontsize=8, ax=ax,
          impurity=True, proportion=False)
ax.set_title("Regression Tree: PPP Job Retention (Kitchen Sink — All Variables)\n"
             f"Max Depth = 4 | Test R² = {r2_kit:.3f} | Test MSE = {mse_kit:.1f}",
             fontsize=16, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "tree_kitchensink.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'tree_kitchensink.png'}")

# Compare which variables are used
pref_importance = dict(zip(preferred_features, tree_pref.feature_importances_))
kit_importance = dict(zip(features_all, tree_kit.feature_importances_))
print("\n  Preferred spec feature importances:")
for feat, imp in sorted(pref_importance.items(), key=lambda x: -x[1]):
    print(f"    {feat:25s}: {imp:.4f}")
print("\n  Kitchen sink feature importances:")
for feat, imp in sorted(kit_importance.items(), key=lambda x: -x[1]):
    print(f"    {feat:25s}: {imp:.4f}")


# ============================================================
# 4)  RANDOM FOREST
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: RANDOM FOREST")
print("=" * 60)

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_kit_train, y_train)

y_pred_rf = rf.predict(X_kit_test)
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f"  Number of trees: {rf.n_estimators}")
print(f"  Test MSE:  {mse_rf:.2f}")
print(f"  Test R²:   {r2_rf:.4f}")

# Feature importance bar chart
importances = pd.Series(rf.feature_importances_, index=features_all)
importances = importances.sort_values(ascending=True)

# Readable labels
label_map = {
    "X": "ESI Coverage Rate",
    "Z": "Log Firm Size",
    "loans_per_estab": "PPP Loans per Estab",
    "job_creation_rate": "Job Creation Rate",
    "estabs_entry_rate": "Estab Entry Rate",
    "job_destruction_rate": "Job Destruction Rate",
    "net_job_creation_rate": "Net Job Creation Rate",
    "reallocation_rate": "Reallocation Rate",
    "estabs_exit_rate": "Estab Exit Rate",
    "branches_per_1k": "Bank Branches per 1k\n(Scraped from FDIC)"
}
readable_labels = [label_map.get(f, f) for f in importances.index]

fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#fc8d59" if imp > 0.1 else "#91bfdb" for imp in importances.values]
ax.barh(readable_labels, importances.values, color=colors, edgecolor="gray", alpha=0.9)
ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=12)
ax.set_title(f"Random Forest Feature Importance Matrix\n"
             f"200 Trees | Test R² = {r2_rf:.3f} | Test MSE = {mse_rf:.1f}",
             fontsize=14, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "rf_importance.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: {OUTPUT_DIR / 'rf_importance.png'}")

print("\n  Random Forest feature importances (sorted):")
for feat, imp in importances.sort_values(ascending=False).items():
    print(f"    {feat:25s}: {imp:.4f}")


# ============================================================
# 5)  OLS BASELINE FOR COMPARISON
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: OLS vs ML COMPARISON")
print("=" * 60)

# OLS on the same train/test split for fair comparison
X_ols_train = sm.add_constant(X_pref_train)
X_ols_test = sm.add_constant(X_pref_test)
ols_model = sm.OLS(y_train, X_ols_train).fit()
y_pred_ols = ols_model.predict(X_ols_test)
mse_ols = mean_squared_error(y_test, y_pred_ols)
r2_ols = r2_score(y_test, y_pred_ols)

# Summary comparison table
results = pd.DataFrame({
    "Model": ["OLS (Preferred)", "Reg. Tree (Preferred)", "Reg. Tree (Kitchen Sink)", "Random Forest (All Vars)"],
    "Features": [4, 4, len(features_all), len(features_all)],
    "Test R²": [r2_ols, r2_pref, r2_kit, r2_rf],
    "Test MSE": [mse_ols, mse_pref, mse_kit, mse_rf],
    "Test RMSE": [np.sqrt(mse_ols), np.sqrt(mse_pref), np.sqrt(mse_kit), np.sqrt(mse_rf)],
})

print("\n  MODEL COMPARISON:")
print(results.to_string(index=False))

# Save comparison as figure
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# R-squared comparison
models = results["Model"]
x_pos = range(len(models))

axes[0].bar(x_pos, results["Test R²"], color=["#2c7bb6", "#abd9e9", "#fdae61", "#d7191c"],
            edgecolor="gray", alpha=0.9)
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(["OLS\n(Preferred)", "Tree\n(Preferred)", "Tree\n(Kitchen Sink)", "Random\nForest"],
                         fontsize=10)
axes[0].set_ylabel("Test R²", fontsize=12)
axes[0].set_title("Predictive Accuracy: R²", fontsize=13, fontweight="bold")
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
for i, v in enumerate(results["Test R²"]):
    axes[0].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")

# RMSE comparison
axes[1].bar(x_pos, results["Test RMSE"], color=["#2c7bb6", "#abd9e9", "#fdae61", "#d7191c"],
            edgecolor="gray", alpha=0.9)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(["OLS\n(Preferred)", "Tree\n(Preferred)", "Tree\n(Kitchen Sink)", "Random\nForest"],
                         fontsize=10)
axes[1].set_ylabel("Test RMSE (Jobs per 1,000)", fontsize=12)
axes[1].set_title("Prediction Error: RMSE", fontsize=13, fontweight="bold")
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
for i, v in enumerate(results["Test RMSE"]):
    axes[1].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=11, fontweight="bold")

fig.suptitle("OLS vs Machine Learning: Predicting PPP Job Retention",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "ols_vs_ml_comparison.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"\n  Saved: {OUTPUT_DIR / 'ols_vs_ml_comparison.png'}")

# Save comparison table as CSV
results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
print(f"  Saved: {OUTPUT_DIR / 'model_comparison.csv'}")


# ============================================================
# DONE
# ============================================================
print("\n" + "=" * 60)
print("MACHINE LEARNING ANALYSIS COMPLETE!")
print("=" * 60)
print(f"""
Outputs saved to {OUTPUT_DIR}:
  tree_preferred.png          Preferred spec regression tree
  tree_kitchensink.png        Kitchen sink regression tree
  rf_importance.png           Random forest importance matrix
  ols_vs_ml_comparison.png    OLS vs ML comparison chart
  model_comparison.csv        Comparison table
""")
