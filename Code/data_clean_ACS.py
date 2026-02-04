"""
Data Cleaning Script - Clean ACS (American Community Survey) Health Insurance Data
===================================================================================
Input: ACSDT5Y2020_C27004-Data.csv (County level, raw ACS format)
       ACSDT5Y2020_C27004-Column-Metadata.csv (Column name definitions)
Output: ACS_county_level_2020.csv (County level, human-readable column names)

Tasks:
1. Extract 5-digit FIPS code from GEO_ID (format: 0500000USXXXXX -> XXXXX)
2. Skip the header description row (row 2 in raw file)
3. Rename all C27004_XXX columns to human-readable names using metadata
4. Convert numeric columns from string to numeric type
5. Output cleaned data to specified path
"""

import pandas as pd
import os

# ============== Set Paths ==============
BASE_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_raw"
OUTPUT_PATH = "/Users/tianyu/Desktop/eco225-project-jsd824612/Data_cleaned"

ACS_DATA_FILE = os.path.join(BASE_PATH, "ACSDT5Y2020.C27004-Data.csv")
ACS_META_FILE = os.path.join(BASE_PATH, "ACSDT5Y2020.C27004-Column-Metadata.csv")

# Output file
ACS_CLEANED_FILE = os.path.join(OUTPUT_PATH, "ACS_county_level_2020.csv")


def load_metadata(filepath):
    """
    Load column metadata and create rename mapping.
    Converts ACS codes like 'C27004_001E' to readable names like 'total_pop'.
    """
    print("Loading column metadata...")
    meta = pd.read_csv(filepath)
    
    print(f"  Found {len(meta)} column definitions")
    
    return meta


def create_readable_column_names(meta_df):
    """
    Create a mapping from ACS codes to short, readable column names.
    
    Naming convention:
    - E suffix = Estimate, M suffix = Margin of Error (moe)
    - Gender: male_, female_
    - Age groups: under19_, 19to64_, 65plus_
    - Insurance: with_esi (with employer-based), no_esi (without)
    """
    print("\nCreating column name mapping...")
    
    # Manual mapping for clear, consistent names
    rename_map = {
        # Geographic columns
        "GEO_ID": "GEO_ID",
        "NAME": "county_name",
        
        # Total population
        "C27004_001E": "total_pop",
        "C27004_001M": "total_pop_moe",
        
        # Male - Total
        "C27004_002E": "male_total",
        "C27004_002M": "male_total_moe",
        
        # Male - Under 19
        "C27004_003E": "male_under19_total",
        "C27004_003M": "male_under19_total_moe",
        "C27004_004E": "male_under19_with_esi",
        "C27004_004M": "male_under19_with_esi_moe",
        "C27004_005E": "male_under19_no_esi",
        "C27004_005M": "male_under19_no_esi_moe",
        
        # Male - 19 to 64
        "C27004_006E": "male_19to64_total",
        "C27004_006M": "male_19to64_total_moe",
        "C27004_007E": "male_19to64_with_esi",
        "C27004_007M": "male_19to64_with_esi_moe",
        "C27004_008E": "male_19to64_no_esi",
        "C27004_008M": "male_19to64_no_esi_moe",
        
        # Male - 65 and over
        "C27004_009E": "male_65plus_total",
        "C27004_009M": "male_65plus_total_moe",
        "C27004_010E": "male_65plus_with_esi",
        "C27004_010M": "male_65plus_with_esi_moe",
        "C27004_011E": "male_65plus_no_esi",
        "C27004_011M": "male_65plus_no_esi_moe",
        
        # Female - Total
        "C27004_012E": "female_total",
        "C27004_012M": "female_total_moe",
        
        # Female - Under 19
        "C27004_013E": "female_under19_total",
        "C27004_013M": "female_under19_total_moe",
        "C27004_014E": "female_under19_with_esi",
        "C27004_014M": "female_under19_with_esi_moe",
        "C27004_015E": "female_under19_no_esi",
        "C27004_015M": "female_under19_no_esi_moe",
        
        # Female - 19 to 64
        "C27004_016E": "female_19to64_total",
        "C27004_016M": "female_19to64_total_moe",
        "C27004_017E": "female_19to64_with_esi",
        "C27004_017M": "female_19to64_with_esi_moe",
        "C27004_018E": "female_19to64_no_esi",
        "C27004_018M": "female_19to64_no_esi_moe",
        
        # Female - 65 and over
        "C27004_019E": "female_65plus_total",
        "C27004_019M": "female_65plus_total_moe",
        "C27004_020E": "female_65plus_with_esi",
        "C27004_020M": "female_65plus_with_esi_moe",
        "C27004_021E": "female_65plus_no_esi",
        "C27004_021M": "female_65plus_no_esi_moe",
    }
    
    print(f"  Created mapping for {len(rename_map)} columns")
    
    return rename_map


def load_acs_data(filepath):
    """
    Load ACS data from CSV file.
    Skip the second row which contains long column descriptions.
    """
    print("\nLoading ACS data...")
    
    # Read file, skip row index 1 (the description row)
    df = pd.read_csv(filepath, skiprows=[1], dtype=str)
    
    # Remove trailing comma column if exists
    if df.columns[-1].startswith('Unnamed') or df.columns[-1] == '':
        df = df.iloc[:, :-1]
    
    print(f"  Loaded {len(df)} rows")
    print(f"  Columns: {len(df.columns)}")
    
    return df


def extract_fips_code(df):
    """
    Extract 5-digit FIPS code from GEO_ID.
    
    GEO_ID format: '0500000US01001' -> FIPS: '01001'
    The format is: 0500000US + 5-digit FIPS code
    """
    print("\nExtracting FIPS codes...")
    
    # Extract FIPS from GEO_ID (last 5 characters after 'US')
    df['FIPS'] = df['GEO_ID'].str.split('US').str[-1].str.zfill(5)
    
    print(f"  Extracted FIPS codes for {df['FIPS'].nunique()} unique counties")
    
    return df


def filter_county_level(df):
    """
    Keep only county-level rows (GEO_ID starts with '0500000US').
    This filters out any state-level or national-level rows if present.
    """
    print("\nFiltering for county-level data...")
    
    initial_count = len(df)
    df = df[df['GEO_ID'].str.startswith('0500000US', na=False)].copy()
    
    print(f"  Kept {len(df)} county rows (removed {initial_count - len(df)} non-county rows)")
    
    return df


def rename_columns(df, rename_map):
    """
    Rename columns using the mapping dictionary.
    """
    print("\nRenaming columns to readable names...")
    
    # Only rename columns that exist in the dataframe
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=existing_renames)
    
    print(f"  Renamed {len(existing_renames)} columns")
    
    return df


def convert_numeric_columns(df):
    """
    Convert all population and margin of error columns to numeric type.
    """
    print("\nConverting columns to numeric...")
    
    # Columns to keep as string
    string_cols = ['FIPS', 'GEO_ID', 'county_name']
    
    # Convert all other columns to numeric
    converted = 0
    for col in df.columns:
        if col not in string_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            converted += 1
    
    print(f"  Converted {converted} columns to numeric")
    
    return df


def reorder_columns(df):
    """
    Reorder columns with FIPS and county_name first, then all other columns.
    """
    print("\nReordering columns...")
    
    # Preferred column order
    first_cols = ['FIPS', 'county_name']
    
    # Get remaining columns in original order
    other_cols = [col for col in df.columns if col not in first_cols and col != 'GEO_ID']
    
    # New column order (drop GEO_ID as FIPS is cleaner)
    new_order = first_cols + other_cols
    df = df[new_order]
    
    print(f"  Final column order: FIPS, county_name, + {len(other_cols)} data columns")
    
    return df


def main():
    """
    Main function to run ACS data cleaning pipeline.
    """
    # Create output directory if not exists
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    
    # Step 1: Load metadata
    meta = load_metadata(ACS_META_FILE)
    
    # Step 2: Create column name mapping
    rename_map = create_readable_column_names(meta)
    
    # Step 3: Load ACS data
    acs = load_acs_data(ACS_DATA_FILE)
    
    # Step 4: Filter for county-level only
    acs = filter_county_level(acs)
    
    # Step 5: Extract FIPS code from GEO_ID
    acs = extract_fips_code(acs)
    
    # Step 6: Rename columns to readable names
    acs = rename_columns(acs, rename_map)
    
    # Step 7: Convert to numeric
    acs = convert_numeric_columns(acs)
    
    # Step 8: Reorder columns
    acs_cleaned = reorder_columns(acs)
    
    # Step 9: Save cleaned data
    acs_cleaned.to_csv(ACS_CLEANED_FILE, index=False)
    print(f"\n>>> Saved cleaned ACS data to: {ACS_CLEANED_FILE}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Total counties: {len(acs_cleaned)}")
    print(f"Total columns: {len(acs_cleaned.columns)}")
    print(f"Total population covered: {acs_cleaned['total_pop'].sum():,.0f}")
    
    # Calculate overall ESI coverage rates
    total_with_esi = (
        acs_cleaned['male_under19_with_esi'].sum() +
        acs_cleaned['male_19to64_with_esi'].sum() +
        acs_cleaned['male_65plus_with_esi'].sum() +
        acs_cleaned['female_under19_with_esi'].sum() +
        acs_cleaned['female_19to64_with_esi'].sum() +
        acs_cleaned['female_65plus_with_esi'].sum()
    )
    total_pop = acs_cleaned['total_pop'].sum()
    esi_rate = total_with_esi / total_pop * 100
    
    print(f"Overall ESI coverage rate: {esi_rate:.1f}%")
    
    print("\nColumn names in output file:")
    for i, col in enumerate(acs_cleaned.columns, 1):
        print(f"  {i:2}. {col}")
    
    print("\nSample output (first 5 rows):")
    print(acs_cleaned.head().to_string())
    
    return acs_cleaned


if __name__ == "__main__":
    result = main()