import os
import config
import numpy as np

# =============================================================================
# HELPER UTILITIES
# =============================================================================

def make_output_dir():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

def sep(char='=', n=72):
    return char * n

def section(title):
    print(f"\n{sep()}")
    print(f"  {title}")
    print(sep())

def subsection(title):
    print(f"\n  {'-'*60}")
    print(f"  {title}")
    print(f"  {'-'*60}")

def fmt(val, decimals=4):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.{decimals}f}"


def ci_label():
    return f'{config.CI_LEVEL:.8%}'.rstrip('%').rstrip('0').rstrip('.') + '%'
