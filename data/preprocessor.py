import sys
from data.loader import load_data
import pandas as pd

def prepare_data(filepath):
    # filepath =load_data(config.DATA_FILE)
    df = pd.read_csv(load_data(filepath))
    print(f"\n  File loaded: {filepath}")
    print(f"  Total records: {len(df)}")
    print(f"  Columns found: {list(df.columns)}")

    # Normalise column names
    df.columns = df.columns.str.lower().str.strip()

    # Check required columns
    required = ['cohort', 'dbh', 'agb']
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"\n  ERROR: Missing required columns: {missing}")
        print(f"  Required columns: {required}")
        sys.exit(1)

    has_height = 'height' in df.columns

    # Type coercion
    for col in ['dbh', 'agb'] + (['height'] if has_height else []):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['cohort'] = pd.to_numeric(df['cohort'], errors='coerce').astype(int)

    # Report missing values
    print(f"\n  Missing values per column:")
    print(df[['cohort','dbh','agb'] + (['height'] if has_height else [])
             ].isnull().sum().to_string(header=False))

    # Drop rows with missing key variables
    before = len(df)
    df = df.dropna(subset=['dbh', 'agb'])
    after = len(df)
    if before != after:
        print(f"\n  WARNING: Dropped {before-after} rows with missing DBH or AGB")

    # Remove non-positive values (log transformation requires > 0)
    for col in ['dbh', 'agb'] + (['height'] if has_height else []):
        n_nonpos = (df[col] <= 0).sum()
        if n_nonpos > 0:
            print(f"  WARNING: {n_nonpos} non-positive values in {col} - removed")
            df = df[df[col] > 0]

    # Cohort summary
    print(f"\n  Cohort summary:")
    for cohort, grp in df.groupby('cohort'):
        print(f"    {cohort}-year cohort: n = {len(grp)}")

    print(f"\n  OK: Data validation complete. {len(df)} records ready.")
    return df, has_height

# prepare_data()