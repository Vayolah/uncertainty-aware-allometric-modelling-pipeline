"""Locate the input CSV."""
from pathlib import Path

def load_data(filepath):
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f'CSV not found: {path.resolve()}')
    return path
