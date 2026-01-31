"""
Data Cleaning Script - Clean BDS (Business Dynamics Statistics) Data
=====================================================================
Input: bds2023_st_cty.csv (State + County level, multiple years)
Output: BDS_county_level_2020.csv (County level, 2020 only)

Tasks:
1. Filter to keep only year 2020 data
2. Combine 'st' (state FIPS) + 'cty' (county FIPS) into a single 5-digit 'FIPS' code
3. Output cleaned data to specified path
"""

import pandas as pd
import os

# ============== Set Paths ==============
BASE_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_raw"
OUTPUT_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_cleaned"

# Input file
BDS_FILE = os.path.join(BASE_PATH, "bds2023_st_cty.csv")

# Output file
BDS_CLEANED_FILE = os.path.join(OUTPUT_PATH, "BDS_county_level_2020.csv")


def load_bds_data(filepath):
    """
    Load BDS data from CSV file.
    """
    print("Loading BDS data...")
    df = pd.read_csv(filepath)
    
    print(f"  Loaded {len(df)} rows")
    print(f"  Years available: {sorted(df['year'].unique())}")
    
    return df


def filter_year_2020(df):
    """
    Filter dataframe to keep only year 2020 data.
    """
    print("\nFiltering for year 2020...")
    df_2020 = df[df['year'] == 2020].copy()
    
    print(f"  Rows after filtering: {len(df_2020)}")
    
    return df_2020


def create_fips_code(df):
    """
    Combine 'st' (state FIPS, 2 digits) and 'cty' (county FIPS, 3 digits) 
    into a single 5-digit FIPS code.
    
    Example: st=01, cty=001 -> FIPS=01001
    """
    print("\nCreating 5-digit FIPS code...")
    
    # Ensure st is 2 digits with leading zeros
    df['st'] = df['st'].astype(str).str.zfill(2)
    
    # Ensure cty is 3 digits with leading zeros
    df['cty'] = df['cty'].astype(str).str.zfill(3)
    
    # Combine to create 5-digit FIPS
    df['FIPS'] = df['st'] + df['cty']
    
    print(f"  Created FIPS codes for {df['FIPS'].nunique()} unique counties")
    
    return df


def clean_and_reorder_columns(df):
    """
    Remove original st, cty, year columns and reorder with FIPS first.
    """
    print("\nReordering columns...")
    
    # Drop original geographic columns and year (since all rows are 2020)
    columns_to_drop = ['year', 'st', 'cty']
    df = df.drop(columns=columns_to_drop)
    
    # Reorder to put FIPS first
    cols = ['FIPS'] + [col for col in df.columns if col != 'FIPS']
    df = df[cols]
    
    print(f"  Final columns: {list(df.columns)}")
    
    return df


def main():
    """
    Main function to run BDS data cleaning pipeline.
    """
    # Create output directory if not exists
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    
    # Step 1: Load BDS data
    bds = load_bds_data(BDS_FILE)
    
    # Step 2: Filter for year 2020
    bds_2020 = filter_year_2020(bds)
    
    # Step 3: Create 5-digit FIPS code
    bds_2020 = create_fips_code(bds_2020)
    
    # Step 4: Clean and reorder columns
    bds_cleaned = clean_and_reorder_columns(bds_2020)
    
    # Step 5: Save cleaned data
    bds_cleaned.to_csv(BDS_CLEANED_FILE, index=False)
    print(f"\n>>> Saved cleaned BDS data to: {BDS_CLEANED_FILE}")
    
    # Print summary statistics
    print("\n" + "="*50)
    print("SUMMARY STATISTICS")
    print("="*50)
    print(f"Total counties: {len(bds_cleaned)}")
    print(f"Total firms: {bds_cleaned['firms'].sum():,}")
    print(f"Total establishments: {bds_cleaned['estabs'].sum():,}")
    print(f"Total employment: {bds_cleaned['emp'].sum():,}")
    
    print("\nSample output (first 10 rows):")
    print(bds_cleaned.head(10).to_string())
    
    return bds_cleaned


if __name__ == "__main__":
    result = main()