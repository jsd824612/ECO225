"""
Data Merge Script - Inner merge PPP, BDS, and ACS data at county level
===========================================================================
Input files:
    - PPP_county_level.csv: PPP loan data aggregated to county level
    - BDS_county_level_2020.csv: Business Dynamics Statistics 2020
    - ESI_county_level_2020.csv: ACS health insurance coverage data (cleaned)

Output:
    - merged_county_data.csv: Inner merged dataset for future ML analysis

Merge strategy:
    - Use inner join to keep only counties present in all three datasets
    - All files already have clean 5-digit FIPS codes
"""

import pandas as pd
import os

# ============== Set Paths ==============
CLEANED_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_cleaned"
OUTPUT_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_merged"

# Input files (all cleaned, all have FIPS column)
PPP_FILE = os.path.join(CLEANED_PATH, "PPP_county_level.csv")
BDS_FILE = os.path.join(CLEANED_PATH, "BDS_county_level_2020.csv")
ACS_FILE = os.path.join(CLEANED_PATH, "ACS_county_level_2020.csv")

# Output file
MERGED_FILE = os.path.join(OUTPUT_PATH, "merged_county_data.csv")


def load_ppp_data(filepath):
    """
    Load PPP county-level data.
    """
    print("Loading PPP data...")
    df = pd.read_csv(filepath, dtype={'FIPS': str})
    df['FIPS'] = df['FIPS'].str.zfill(5)
    
    print(f"  Loaded {len(df)} counties | cols={df.shape[1]}")
    return df


def load_bds_data(filepath):
    """
    Load BDS county-level data.
    """
    print("Loading BDS data...")
    df = pd.read_csv(filepath, dtype={'FIPS': str})
    df['FIPS'] = df['FIPS'].str.zfill(5)
    
    print(f"  Loaded {len(df)} counties | cols={df.shape[1]}")
    return df


def load_esi_data(filepath):
    """
    Load cleaned ACS health insurance county-level data.
    """
    print("Loading ACS data...")
    df = pd.read_csv(filepath, dtype={'FIPS': str})
    df['FIPS'] = df['FIPS'].str.zfill(5)
    
    print(f"  Loaded {len(df)} counties | cols={df.shape[1]}")
    return df


def merge_datasets(ppp_df, bds_df, esi_df):
    """
    Inner merge all three datasets on FIPS code.
    """
    print("\nMerging datasets (inner join)...")
    
    # First merge: PPP + BDS
    merged = ppp_df.merge(bds_df, on='FIPS', how='inner')
    print(f"  After PPP + BDS merge: {len(merged)} counties")
    
    # Second merge: (PPP + BDS) + ACS
    merged = merged.merge(esi_df, on='FIPS', how='inner')
    print(f"  After adding ACS: {len(merged)} counties")
    
    return merged


def main():
    """
    Main function to merge all datasets.
    """
    # Create output directory if not exists
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    
    # Step 1: Load all datasets
    ppp = load_ppp_data(PPP_FILE)
    bds = load_bds_data(BDS_FILE)
    esi = load_esi_data(ACS_FILE)
    
    # Step 2: Inner merge all datasets
    merged = merge_datasets(ppp, bds, esi)
    
    # Step 3: Reorder columns - put FIPS and county_name first
    priority_cols = ['FIPS', 'county_name']
    first_cols = [c for c in priority_cols if c in merged.columns]
    other_cols = [c for c in merged.columns if c not in first_cols]
    merged = merged[first_cols + other_cols]
    
    # Step 4: Save merged data
    merged.to_csv(MERGED_FILE, index=False)
    print(f"\n>>> Saved merged data to: {MERGED_FILE}")
    
    # Print summary
    print("\n" + "="*60)
    print("MERGE SUMMARY")
    print("="*60)
    print(f"PPP counties:   {len(ppp)}")
    print(f"BDS counties:   {len(bds)}")
    print(f"ACS counties:   {len(esi)}")
    print(f"Final merged:   {len(merged)}")
    print(f"Total columns:  {len(merged.columns)}")
    
    print(f"\nColumn list ({len(merged.columns)} total):")
    for i, col in enumerate(merged.columns, 1):
        print(f"  {i:2}. {col}")
    
    print("\nSample output (first 3 rows):")
    print(merged.head(3).to_string())
    
    return merged


if __name__ == "__main__":
    result = main()