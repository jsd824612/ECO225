# Does Employer-Sponsored Insurance Predict Job Retention?

**Evidence from the Paycheck Protection Program across U.S. Counties**

ECO225 — Final Project · Tianyu Zhang · University of Toronto

---

## Overview

The Paycheck Protection Program (PPP) disbursed roughly **\$800 billion** during COVID-19 to help U.S. businesses retain employees. This project asks whether counties with higher **employer-sponsored insurance (ESI) coverage** retained more jobs through PPP — and if so, through what mechanism. The working hypothesis is that ESI coverage proxies for **firm formality**: counties with larger, more formal employers have greater administrative capacity to access PPP funds.

The analysis uses 3,119 U.S. counties and combines four data sources to document a positive ESI–retention gradient, identify firm-size as the dominant mechanism, and stress-test the result with a cross-border pairs design and machine-learning models.

## Key Findings

- **Positive ESI gradient.** Mean PPP jobs retained rises from ~100 to ~151 per 1,000 working-age residents moving from the bottom to top quintile of ESI coverage.
- **Firm-size is the channel.** Log employees per establishment (Z) absorbs most of the ESI coefficient once included — consistent with the formality-capacity mechanism.
- **Robust to geography.** Cross-border county pairs and a geo-RDD specification preserve the sign and significance of the ESI effect.
- **Nonlinearities matter.** Regression trees and random forests recover the same ranking of predictors as OLS but improve out-of-sample fit, suggesting diminishing returns above ~65% ESI coverage.

## Data Sources

| Dataset | Source | Level | Use |
|---|---|---|---|
| PPP loans (>\$150k) | SBA | ZIP → County | Outcome: jobs retained |
| Business Dynamics Statistics 2020 | U.S. Census | County | Firm size, job creation |
| ACS C27004 (Health Insurance) | U.S. Census | County | ESI coverage rate |
| BankFind Locations API | FDIC | Branch → County | Web-scraped financial-access control |

ZIP-to-county mapping uses the HUD crosswalk with population weighting.

## Methods

- Bin-scatters & quintile subgroup analysis for descriptive patterns
- OLS with progressive controls and heteroskedasticity-robust SEs
- Mechanism decomposition via log employees per establishment (Z)
- Cross-border county pairs & geographic regression discontinuity (geo-RDD)
- Regression trees & random forests for nonlinear validation and feature importance

## Tech Stack

`pandas` · `numpy` · `statsmodels` · `stargazer` · `scikit-learn` · `geopandas` · `matplotlib` · `requests`

## Repository Structure

```
ECO225/
├── notebooks/
│   ├── 01_project1.ipynb          # Descriptive analysis & summary stats
│   ├── 02_project2.ipynb          # Regressions, maps, causal design
│   └── 03_final_project.ipynb     # Full write-up: web scraping + ML
├── src/
│   ├── data_cleaning/             # ACS, BDS, PPP cleaners + merger
│   ├── analysis/                  # OLS, causal (border pairs/RDD), ML
│   ├── visualization/             # Plots and choropleth maps
│   └── scraping/                  # FDIC BankFind API client
├── data/
│   ├── raw/                       # Original downloads (LFS for large CSVs)
│   └── cleaned/                   # County-level cleaned panels
└── figures/                       # Exported figures from the notebooks
```

## Reproducing

```bash
git clone https://github.com/jsd824612/ECO225.git
cd ECO225
git lfs pull
pip install pandas numpy statsmodels stargazer scikit-learn geopandas matplotlib requests

# Run scripts in order, or open the notebooks:
python src/data_cleaning/clean_ppp.py
python src/data_cleaning/clean_bds.py
python src/data_cleaning/clean_acs.py
python src/data_cleaning/merge_datasets.py
python src/analysis/regression_project2.py
python src/analysis/causal_analysis.py
python src/analysis/ml_models.py
```

## Author

**Tianyu Zhang** — Economics, Mathematics & Statistics, University of Toronto
