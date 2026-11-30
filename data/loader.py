import os, utils, sys

# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================

def load_data(filepath):
    """Load and validate the harmonised dataset."""
    utils.section("DATA LOADING AND VALIDATION")

    if not os.path.exists(filepath):
        print(f"\n  ERROR: File not found: {filepath}")
        print(f"  Please place your CSV file in: {os.path.abspath('.')}")
        sys.exit(1)

    return filepath
