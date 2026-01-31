"""
Data Cleaning Script - Map PPP data from ZIP to County Level
=============================================================
Input: PPP_data_150k_plus.csv (ZIP level)
Output: PPP_county_level.csv (County level)

Strategy:
- For each PPP loan, use ZIP to find corresponding county(s)
- If one ZIP maps to multiple counties, distribute the loan using TOT_RATIO as weight
- Create a county-level aggregated PPP dataset
"""

import pandas as pd
import numpy as np
import os

# ============== Set Paths ==============
BASE_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_raw"
OUTPUT_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_cleaned"

# Input files
PPP_FILE = os.path.join(BASE_PATH, "PPP_data_150k_plus.csv")
ZIP_COUNTY_FILE = os.path.join(BASE_PATH, "ZIP_COUNTY_092025.xlsx")

# Output file
PPP_CLEANED_FILE = os.path.join(OUTPUT_PATH, "PPP_county_level.csv")


def load_zip_county_crosswalk(filepath):
    """
    Load ZIP to County crosswalk file.
    Returns a dataframe with ZIP, COUNTY (5-digit FIPS), and TOT_RATIO for weighting.
    """
    print("Loading ZIP-County crosswalk...")
    df = pd.read_excel(filepath)
    
    # Keep only necessary columns
    df = df[['ZIP', 'COUNTY', 'TOT_RATIO']].copy()
    
    # Ensure ZIP is string with leading zeros (5 digits)
    df['ZIP'] = df['ZIP'].astype(str).str.zfill(5)
    
    # Ensure COUNTY is string with leading zeros (5 digits FIPS)
    df['COUNTY'] = df['COUNTY'].astype(str).str.zfill(5)
    
    print(f"  Loaded {len(df)} ZIP-County mappings")
    print(f"  Unique ZIPs: {df['ZIP'].nunique()}")
    print(f"  Unique Counties: {df['COUNTY'].nunique()}")
    
    return df


def load_ppp_data(filepath):
    """
    Load PPP loan data.
    """
    print("\nLoading PPP data...")
    df = pd.read_csv(filepath, dtype={'Zip': str})
    
    # Clean ZIP code - take first 5 digits only
    df['Zip_clean'] = df['Zip'].astype(str).str[:5].str.zfill(5)
    
    print(f"  Loaded {len(df)} PPP loans")
    
    return df


def parse_loan_range(loan_range):
    """
    Convert loan range string to midpoint value for aggregation.
    Examples:
        'a $5-10 million' -> 7,500,000
        'b $2-5 million' -> 3,500,000
        'c $1-2 million' -> 1,500,000
        'd $350,000-1 million' -> 675,000
        'e $150,000-350,000' -> 250,000
    """
    if pd.isna(loan_range):
        return np.nan
    
    loan_range = str(loan_range).lower()
    
    if '5-10 million' in loan_range:
        return 7_500_000
    elif '2-5 million' in loan_range:
        return 3_500_000
    elif '1-2 million' in loan_range:
        return 1_500_000
    elif '350,000-1 million' in loan_range or '350000-1' in loan_range:
        return 675_000
    elif '150,000-350,000' in loan_range or '150000-350000' in loan_range:
        return 250_000
    else:
        return np.nan


def map_ppp_to_county(ppp_df, zip_county_df):
    """
    Map PPP loans from ZIP to County level.
    For ZIPs mapping to multiple counties, distribute using TOT_RATIO weights.
    """
    print("\nMapping PPP loans to counties...")
    
    # Add estimated loan amount based on loan range
    ppp_df['LoanAmount_est'] = ppp_df['LoanRange'].apply(parse_loan_range)
    
    # Merge PPP with ZIP-County crosswalk
    merged = ppp_df.merge(
        zip_county_df,
        left_on='Zip_clean',
        right_on='ZIP',
        how='left'
    )
    
    # Check merge results
    matched = merged['COUNTY'].notna().sum()
    unmatched = merged['COUNTY'].isna().sum()
    print(f"  Matched loans: {matched}")
    print(f"  Unmatched loans (ZIP not found): {unmatched}")
    
    # Apply weighting: multiply loan amount and jobs by TOT_RATIO
    merged['LoanAmount_weighted'] = merged['LoanAmount_est'] * merged['TOT_RATIO']
    merged['JobsRetained_weighted'] = pd.to_numeric(merged['JobsRetained'], errors='coerce') * merged['TOT_RATIO']
    merged['LoanCount_weighted'] = merged['TOT_RATIO']  # Each loan counts as TOT_RATIO for that county
    
    return merged


def aggregate_to_county(mapped_df):
    """
    Aggregate PPP loans to county level.
    """
    print("\nAggregating to county level...")
    
    # Remove rows without county mapping
    df = mapped_df.dropna(subset=['COUNTY']).copy()
    
    # Aggregate by county
    county_agg = df.groupby('COUNTY').agg({
        'LoanCount_weighted': 'sum',           # Total number of loans (weighted)
        'LoanAmount_weighted': 'sum',          # Total loan amount (weighted)
        'JobsRetained_weighted': 'sum',        # Total jobs retained (weighted)
    }).reset_index()
    
    # Rename columns
    county_agg.columns = ['FIPS', 'PPP_LoanCount', 'PPP_TotalAmount', 'PPP_JobsRetained']
    
    # Round values
    county_agg['PPP_LoanCount'] = county_agg['PPP_LoanCount'].round(2)
    county_agg['PPP_JobsRetained'] = county_agg['PPP_JobsRetained'].round(2)
    county_agg['PPP_TotalAmount'] = county_agg['PPP_TotalAmount'].round(2)
    
    print(f"  Aggregated to {len(county_agg)} counties")
    
    return county_agg


def main():
    """
    Main function to run PPP data cleaning pipeline.
    """
    # Create output directory if not exists
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    
    # Step 1: Load ZIP-County crosswalk
    zip_county = load_zip_county_crosswalk(ZIP_COUNTY_FILE)
    
    # Step 2: Load PPP data
    ppp = load_ppp_data(PPP_FILE)
    
    # Step 3: Map PPP to county level
    ppp_mapped = map_ppp_to_county(ppp, zip_county)
    
    # Step 4: Aggregate to county level
    ppp_county = aggregate_to_county(ppp_mapped)
    
    # Step 5: Save cleaned data
    ppp_county.to_csv(PPP_CLEANED_FILE, index=False)
    print(f"\n>>> Saved county-level PPP data to: {PPP_CLEANED_FILE}")
    
    # Print summary statistics
    print("\n" + "="*50)
    print("SUMMARY STATISTICS")
    print("="*50)
    print(f"Total counties: {len(ppp_county)}")
    print(f"Total loans: {ppp_county['PPP_LoanCount'].sum():,.2f}")
    print(f"Total loan amount: ${ppp_county['PPP_TotalAmount'].sum():,.0f}")
    print(f"Total jobs retained: {ppp_county['PPP_JobsRetained'].sum():,.2f}")
    
    print("\nSample output (first 10 rows):")
    print(ppp_county.head(10).to_string())
    
    return ppp_county


if __name__ == "__main__":
    result = main()