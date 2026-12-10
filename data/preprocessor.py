"""Validate input without silently removing observations."""
import numpy as np
import pandas as pd
from data.loader import load_data


def prepare_data(filepath):
    df = pd.read_csv(load_data(filepath))
    df.columns = df.columns.str.lower().str.strip()
    if df.columns.duplicated().any():
        raise ValueError('Duplicate normalised column names')
    required = ['cohort', 'dbh', 'agb']
    if set(required) - set(df.columns):
        raise ValueError(f'Missing columns: {set(required) - set(df.columns)}')
    if df.empty:
        raise ValueError('Empty dataset')
    has_height = 'height' in df.columns
    for col in required + (['height'] if has_height else []):
        v = pd.to_numeric(df[col], errors='coerce')
        bad = ~np.isfinite(v) | (v <= 0)
        if col == 'cohort':
            bad |= v != np.floor(v)
        if bad.any():
            raise ValueError(f'Invalid {col} at CSV rows {(np.flatnonzero(bad)+2).tolist()}; positive finite values required, integer for cohort. No rows removed.')
        df[col] = v.astype(int) if col == 'cohort' else v
    print(f'Validated {len(df)} observations; none removed.')
    return df, has_height
