"""
Data Merge Script - Inner merge PPP, BDS, and ACS data at county level
=======================================================================
Input files:
    - PPP_county_level.csv: PPP loan data aggregated to county level (FIPS)
    - BDS_county_level_2020.csv: Business Dynamics Statistics 2020 (FIPS)
    - ACSDT5Y2020.C27004-Data.csv: ACS health insurance coverage data (GEO_ID)

Output:
    - merged_county_data.csv: Inner merged dataset for future ML analysis

Merge strategy:
    - Use inner join to keep only counties present in all three datasets
    - Extract 5-digit FIPS from ACS GEO_ID (format: 0500000US{FIPS})
"""

import pandas as pd
import os

# ============== Set Paths ==============
CLEANED_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_cleaned"
RAW_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_raw"
OUTPUT_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_merged"

# Input files
PPP_FILE = os.path.join(CLEANED_PATH, "PPP_county_level.csv")
BDS_FILE = os.path.join(CLEANED_PATH, "BDS_county_level_2020.csv")
ACS_FILE = os.path.join(RAW_PATH, "ACSDT5Y2020.C27004-Data.csv")

# Output file
MERGED_FILE = os.path.join(OUTPUT_PATH, "merged_county_data.csv")


def load_ppp_data(filepath):
    """
    Load PPP county-level data.
    FIPS is already in 5-digit format.
    """
    print("Loading PPP data...")
    df = pd.read_csv(filepath, dtype={'FIPS': str})
    
    # Ensure FIPS is 5 digits with leading zeros
    df['FIPS'] = df['FIPS'].str.zfill(5)
    
    print(f"  Loaded {len(df)} counties")
    return df


def load_bds_data(filepath):
    """
    Load BDS county-level data.
    FIPS is already in 5-digit format.
    """
    print("Loading BDS data...")
    df = pd.read_csv(filepath, dtype={'FIPS': str})
    
    # Ensure FIPS is 5 digits with leading zeros
    df['FIPS'] = df['FIPS'].str.zfill(5)
    
    print(f"  Loaded {len(df)} counties")
    return df


def load_acs_data(filepath):
    """
    Load ACS health insurance data.
    Extract 5-digit FIPS from GEO_ID (format: 0500000US{FIPS}).
    Skip the second row which contains column descriptions.
    Note: ACS CSV has trailing comma on each row, creating an empty 'Unnamed: 44' column.
    """
    print("Loading ACS data...")
    df = pd.read_csv(filepath, dtype={'GEO_ID': str})
    
    # Skip the header description row (first data row after column names)
    df = df.iloc[1:].reset_index(drop=True)
    
    # Drop any 'Unnamed' columns (caused by trailing comma in CSV)
    unnamed_cols = [col for col in df.columns if 'Unnamed' in str(col)]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
        print(f"  Dropped {len(unnamed_cols)} empty column(s): {unnamed_cols}")
    
    # Extract 5-digit FIPS from GEO_ID
    # GEO_ID format: "0500000US01001" -> extract last 5 characters
    df['FIPS'] = df['GEO_ID'].str[-5:]
    
    print(f"  Loaded {len(df)} counties")
    return df


def merge_datasets(ppp_df, bds_df, acs_df):
    """
    Inner merge all three datasets on FIPS code.
    """
    print("\nMerging datasets (inner join)...")
    
    # First merge: PPP + BDS
    merged = ppp_df.merge(bds_df, on='FIPS', how='inner')
    print(f"  After PPP + BDS merge: {len(merged)} counties")
    
    # Second merge: (PPP + BDS) + ACS
    merged = merged.merge(acs_df, on='FIPS', how='inner')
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
    acs = load_acs_data(ACS_FILE)
    
    # Step 2: Inner merge all datasets
    merged = merge_datasets(ppp, bds, acs)
    
    # Step 3: Reorder columns - put FIPS first
    cols = ['FIPS'] + [col for col in merged.columns if col != 'FIPS']
    merged = merged[cols]
    
    # Step 4: Save merged data
    merged.to_csv(MERGED_FILE, index=False)
    print(f"\n>>> Saved merged data to: {MERGED_FILE}")
    
    # Print summary
    print("\n" + "="*50)
    print("MERGE SUMMARY")
    print("="*50)
    print(f"PPP counties: {len(ppp)}")
    print(f"BDS counties: {len(bds)}")
    print(f"ACS counties: {len(acs)}")
    print(f"Final merged counties: {len(merged)}")
    print(f"Total columns: {len(merged.columns)}")
    print(f"\nColumn list:")
    for i, col in enumerate(merged.columns):
        print(f"  {i+1}. {col}")
    
    return merged


if __name__ == "__main__":
    result = main()