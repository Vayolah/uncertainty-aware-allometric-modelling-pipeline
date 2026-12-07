"""
===============================================================================
UNCERTAINTY-AWARE ALLOMETRIC MODELLING PIPELINE
Gazi Bay Rhizophora mucronata - Age-Specific Biomass Equations

===============================================================================

METHODOLOGY REFERENCE: Integrated Analytical Pipeline
  Baseline : Classical OLS fit of the candidate model form
  Step 1   : Breusch-Pagan heteroscedasticity test
  Step 2   : Weighted Least Squares (conditional on Step 1)
  Step 3   : Bootstrap resampling (B = 5,000)
  Step 4   : Leave-One-Out Cross-Validation (LOOCV)
  Step 5   : Duan smearing factor (back-transformation bias correction)
  Step 6   : Prediction intervals (95% CI and 95% PI)
  The baseline fit and Steps 1-6 are repeated independently for each
  candidate model form within each cohort, followed by composite ranking.

DATA INTEGRITY NOTE:
  The harmonised dataset preserves the numerical observations from the
  original source datasets. No observations are excluded or altered
  during model fitting. Influence diagnostics are reported for interpretation
  only and do not trigger automatic observation removal.

USAGE:
  1. Place your harmonised CSV in the same folder as this script.
  2. Set DATA_FILE below to your CSV's filename.
  3. Run: python uncertainty_aware_allometric_pipeline.py
  4. Results saved to the outputs/ folder.

REQUIRED COLUMNS IN CSV:
  - cohort    : integer stand/tree age in years (5, 6, 12)
  - dbh       : stem diameter measurement used in the source dataset (cm)
  - height    : total tree height (m)
  - agb       : above-ground biomass (kg dry weight)

DEPENDENCIES:
  pip install -r requirements.txt   (Python 3.12 or later)
===============================================================================
"""

# Preserve the original entry module's imports and public functions.
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools import add_constant
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
import statsmodels.api as sm
from itertools import combinations
import config
import utils
from data.preprocessor import prepare_data

warnings.filterwarnings('ignore')
from methods.modeling import (
    MODEL_NAMES,
    descriptive_statistics,
    build_model_matrix,
    run_ols,
    breusch_pagan_test,
    unweighted_r2,
    run_wls,
    bootstrap_model,
    print_bootstrap_results,
    loocv,
    duan_smearing_factor,
    back_transform,
    compute_rmse_kg,
    prediction_intervals,
    influence_diagnostics,
)
from methods.pipeline import (
    run_pipeline,
    main,
)
from methods.ranking import (
    rank_eligible_models,
    print_model_comparison,
)
from methods.visualization import (
    plot_cohort,
)
from methods.export import (
    export_results,
)


if __name__ == "__main__":
    main()
