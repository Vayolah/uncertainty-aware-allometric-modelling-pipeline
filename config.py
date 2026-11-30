# =============================================================================
# CONFIGURATION - edit these to match your file
# =============================================================================
DATA_FILE      = "gazi_bay_rhizophora_mucronata_allometry_data.csv"   # your CSV filename
OUTPUT_DIR     = "outputs"                    # results folder
B_BOOTSTRAP    = 5000                         # bootstrap iterations
ALPHA          = 0.05                         # significance level
CI_LEVEL       = 0.95                         # confidence/prediction interval
RANDOM_SEED    = 42                           # reproducibility

# Cohorts to process - set to None to process all, or list e.g. [5, 12]
COHORTS        = None   # e.g. [5] to run only 5-year cohort

# =============================================================================
# COLOUR PALETTE (consistent across all figures)
# =============================================================================
COLOURS = {
    'ols'        : '#1E3A5F',   # dark navy
    'wls'        : '#C0392B',   # deep red
    'ci'         : '#2980B9',   # blue
    'pi'         : '#85C1E9',   # light blue
    'scatter'    : '#2ECC71',   # green
    'residual'   : '#E67E22',   # orange
    'bootstrap'  : '#8E44AD',   # purple
    'grid'       : '#ECF0F1',
}
