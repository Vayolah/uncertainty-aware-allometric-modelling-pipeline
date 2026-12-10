# Uncertainty-Aware Allometric Modelling Pipeline

**Version 1.2.0-rc.1 — release candidate for technical verification; not yet the definitive release.**

A reproducible Python workflow for developing and evaluating tree-level allometric biomass equations, with explicit statistical diagnostics and uncertainty reporting. The software accompanies the manuscript:

**Uncertainty-Aware Allometric Biomass Modelling for Forest Carbon Monitoring: A Reproducible Pipeline Demonstrated in Restored Mangroves in Kenya**

The demonstration uses three destructive-harvest datasets for restored *Rhizophora mucronata* in Gazi Bay, Kenya. The software ranks eligible equations; final equation retention requires analyst review of biological plausibility. It does not perform stand-level carbon accounting or certify compliance with carbon MRV methodologies.

## Repository structure

```text
uncertainty_aware_allometric_pipeline.py   # command-line entry point
config.py                                 # input, output and analytical settings
utils.py                                  # shared utilities
data/
  loader.py                               # input path checks
  preprocessor.py                         # strict CSV validation
methods/
  modeling.py                             # regression, resampling and diagnostics
  pipeline.py                             # workflow orchestration
  ranking.py                              # ranking and criterion sensitivity
  visualization.py                        # diagnostic figures
  export.py                               # workbook generation
tests/
  test_regression.py                       # full demonstration regression test
  test_validation.py                       # input and numerical safeguard tests
  fixtures/                               # frozen pre-change aggregate benchmarks
.github/workflows/reproducibility.yml     # clean-install and test workflow
requirements.txt                          # tested direct-package versions
gazi_bay_rhizophora_mucronata_allometry_data.csv  # demonstration input (see notice)
CITATION.cff                              # software citation metadata
LICENSE                                   # MIT code licence
DATA_USE_NOTICE.txt                       # separate dataset-use terms
CHANGELOG.md                              # version history and changes
RELEASE_CHECKLIST.md                      # author-controlled publication checks
```

## Installation and execution

The release candidate was executed with Python 3.13.5 on Linux, using the exact direct dependencies in `requirements.txt`. Other operating systems and Python versions have not yet been verified. A clean installation using these pins remains a release gate (see the checklist).

Download or clone the **entire repository**, not only the entry-point script, and run the following commands from its root. On Windows:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe uncertainty_aware_allometric_pipeline.py
```

On Linux or macOS, substitute the following commands:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
MPLBACKEND=Agg .venv/bin/python uncertainty_aware_allometric_pipeline.py
```

The output directory defaults to `outputs/`. Use a new output directory for each distinct analysis to avoid confusing previous outputs with current results. A failed run can leave partial outputs; check the console and successful completion message before using results.

## Dataset and input schema

The demonstration comprises 73 trees: 5-year cohort (n = 11), 6-year cohort (n = 12), and 12-year cohort (n = 50). As documented in the earlier repository, the tree-level data were provided by the original authors and harmonised from datasets associated with Kairo (2001), Tamooh et al. (2009), and Kairo et al. (2008); the 12-year dataset provenance is also documented in Lang'at (2011) in the manuscript. The demonstration CSV is unchanged from the supplied main-branch snapshot.

| Column | Description | Requirement |
|---|---|---|
| `cohort` | Stand age in years (or a positive integer group identifier) | Positive integer |
| `dbh` | Stem diameter measurement, in cm, using the source measurement convention | Positive finite numeric |
| `height` | Total tree height, in m | Optional column; all values must be positive finite numeric if present |
| `agb` | Total above-ground biomass, in kg dry weight | Positive finite numeric |

Column names are stripped of leading/trailing whitespace and converted to lower case. The pipeline rejects invalid rows rather than silently dropping or altering measurements. Each requested cohort requires at least five observations, sufficient variability and a full-rank model matrix; this computational minimum is not a recommendation for sampling adequacy. If height is unavailable, omit its entire column to evaluate M1 only. If some heights are missing, prepare and document a scientifically justified dataset before analysis. A rank-deficient candidate or incomplete LOOCV causes the run to fail explicitly. Check diameter measurement conventions before pooling datasets; the harmonised column name alone does not establish identical field protocols.

These three cohorts are demonstration datasets, not replicated stand-age treatments. Dataset rights are separate from the software licence; see `DATA_USE_NOTICE.txt`.

## Configuration

Edit `config.py` before execution. Paths are relative to the working directory unless absolute paths are supplied.

| Setting | Default | Purpose |
|---|---|---|
| `DATA_FILE` | `gazi_bay_rhizophora_mucronata_allometry_data.csv` | Input CSV |
| `OUTPUT_DIR` | `outputs` | Results directory |
| `COHORTS` | `None` | All groups; alternatively a list such as `[5, 12]` |
| `B_BOOTSTRAP` | `5000` | Number of pairs-bootstrap draws |
| `ALPHA` | `0.05` | BP decision threshold and M2 height-coefficient eligibility threshold |
| `CI_LEVEL` | `0.95` | Bootstrap confidence and approximate prediction interval level |
| `RANDOM_SEED` | `42` | Reproducible bootstrap draws |
| `COLOURS` | Defined palette | Figure colours |

The manuscript demonstration uses the defaults above. Changing analytical settings can change results. Confidence levels and significance thresholds are independently configurable; do not assume one automatically sets the other.

## Candidate equations

All models are fitted on the natural-log scale. Let H denote total height and DBH denote the harmonised stem diameter.

| Model | Internal identifier | Equation |
|---|---|---|
| M1 | `dbh` | ln(AGB) = β0 + β1 ln(DBH) |
| M2 | `dbh_h` | ln(AGB) = β0 + β1 ln(DBH) + β2 ln(H) |
| M3a | `dbh2h` | ln(AGB) = β0 + β1 ln(DBH² × H) |
| M3b | `dbhh` | ln(AGB) = β0 + β1 ln(DBH × H) |

## Analytical workflow

Each candidate undergoes a baseline ordinary least squares (OLS) fit followed by six steps:

1. **Heteroscedasticity testing:** Breusch–Pagan LM test, using the default Koenker/studentised implementation in statsmodels, with the log-scale design matrix.
2. **Conditional estimator selection:** retain OLS if heteroscedasticity is not detected; otherwise fit weighted least squares (WLS) with inverse-square diameter weights (numerical lower bound 1e-10). Training R² and adjusted R² are computed from unweighted log-scale residuals for WLS, for comparability with OLS and LOOCV. The weights are an assumed variance structure, not a fitted variance model.
3. **Bootstrap:** non-parametric pairs resampling with the selected estimator held fixed. Report percentile intervals for coefficients and unweighted R². Rank-deficient and non-finite draws are excluded and counted, without replacing them. Inspect the valid-draw count before interpreting intervals.
4. **LOOCV:** refit the selected estimator in each fold. Report log-scale R², RMSE, and training R² minus LOOCV R² (overfitting gap). All folds must produce finite predictions; this is not nested validation of the complete selection procedure.
5. **Duan smearing:** multiply exponentiated log predictions by the global mean of exponentiated residuals. Report original-scale, smearing-corrected **in-sample** RMSE in kg.
6. **Confidence and prediction intervals:** construct approximate log-scale intervals using the common unweighted (XᵀX)⁻¹ leverage calculation for both estimators, then apply the smearing correction on back-transformation. Report intervals at mean DBH and mean height (height-based models), and curves across observed DBH holding height fixed at its arithmetic cohort mean.

Influence diagnostics are calculated separately using internally studentised residuals, leverage and Cook's distance. For WLS these are evaluated in the whitened, fixed-weight regression space. Flagged observations are reported for interpretation only; no observation is automatically removed or used as an exclusion criterion. Undefined diagnostics are reported rather than treated as zero.

## Model ranking and sensitivity

M2 is eligible only when the fitted height coefficient has a finite p-value below `ALPHA`. The other candidate forms are eligible if the modelling procedure completes successfully. Rank the eligible models by five criteria:

- LOOCV R² (higher is preferred);
- overfitting gap (lower is preferred);
- selected-estimator AIC (lower is preferred);
- smearing-corrected in-sample biomass RMSE (lower is preferred);
- bootstrap interval width for β1 (lower is preferred).

Each criterion has equal weight; average ranks are assigned for tied values. The lowest sum of ranks is the top-ranked eligible candidate. For reproducible display order, exact composite-score ties are resolved using higher LOOCV R², followed by model identifier. Such ordering does not establish biological superiority. Final retention remains an analyst decision.

The leave-one-criterion-out sensitivity analysis reuses the full-precision ranks and the same eligibility set, omitting one criterion at a time. The remaining four ranks are summed with equal weight. All tied minima and the deterministic display choice are recorded; the analysis does not rerun model fitting. The baseline and five omitted-criterion scenarios are exported. If only one model is eligible, this analysis is trivial and should not be interpreted as evidence of robustness against competing models.

## Outputs

- Console: baseline fits, six statistical steps, diagnostic flags and comparison tables.
- Nine-panel PNG diagnostic figure per cohort for the top-ranked eligible model (300 dpi). The first panel labels the actual log predictor; M2 displays a conditional line holding log-height at its mean. The interval panel uses arithmetic mean height where applicable; observed trees retain actual heights.
- `allometric_pipeline_results.xlsx`:
  - **Summary:** selected-estimator metrics, baseline OLS summary metrics, BP statistic and p-value, model coefficients and bootstrap intervals, counts of valid draws and LOOCV folds, confidence level, seed, eligibility and height p-value.
  - **Predictions:** observed and fitted values and influence diagnostics for the top-ranked eligible candidate. `std_resid` denotes the internally studentised residual (whitened for WLS).
  - **Prediction Intervals:** approximate biomass-scale intervals at the cohort means.
  - **Ranking:** full-precision ranking criteria and ranks for eligible candidates.
  - **Ranking Sensitivity:** baseline and each omitted-criterion scenario, composite score, competition rank, indicator of all tied minima, and deterministic display choice.

The `Summary` retains its original rounded display values; the ranking analysis uses unrounded metrics. The sensitivity sheet is the computational basis for the manuscript's Supplementary Table S4.

## Reproducibility checks

From the repository root, with the environment activated:

```bash
python -m unittest discover -s tests -v
```

The regression test runs all 12 candidate fits using 5,000 bootstrap draws each and compares model summaries, prediction intervals, full-precision ranking metrics and sensitivity scores to frozen pre-change benchmarks. It also checks the dataset count, estimator selection, retained model forms, and Cook's distance against explicit case deletion in the fitted regression space. Validation tests exercise malformed data, degenerate resampling and a height-free dataset with alternative settings. The benchmarks were taken from the pre-change modular audit workbook and the earlier manuscript sensitivity CSVs; they are regression checks, not independent validation of ecological transferability.

Expected demonstration results:

| Cohort | Top-ranked model | Estimator | β1 | Training R² | LOOCV R² | RMSE (kg) |
|---|---|---|---:|---:|---:|---:|
| 5 years | M3a | WLS | 0.7415 | 0.8146 | 0.4544 | 1.9241 |
| 6 years | M3b | OLS | 1.5940 | 0.9653 | 0.9487 | 1.7405 |
| 12 years | M3a | OLS | 1.0555 | 0.9471 | 0.9411 | 4.8708 |

All 15 omitted-criterion scenarios retain the same top-ranked model as the corresponding baseline. All 60,000 bootstrap draws were valid in this demonstration. The GitHub Actions workflow is included for clean-install verification; its successful execution has not yet been confirmed.

## Scope and limitations

The pipeline is designed for equation development, not a complete carbon MRV system. The chosen inverse-square weights may not adequately describe variance in other datasets. Fixed-estimator LOOCV and bootstrap do not account for uncertainty from the complete estimator/model selection process. A global smearing factor may not fully correct conditional bias under heteroscedasticity. The common unweighted interval approximation is not an estimator-specific WLS prediction interval, does not include uncertainty in the smearing factor, and its empirical coverage has not been established. The β1 interval width is an operational ranking criterion; it is not inherently comparable across different predictor parameterisations. AIC comparisons depend on the assumed likelihood/variance structure. Ranking sensitivity to omission of one criterion is not a general measure of model stability or robustness to data perturbations. Users should evaluate sampling design, measurement conventions, applicability and biological plausibility before applying any equation.

## Citation and release status

Use the author information and software version in `CITATION.cff`. The manuscript is not represented here as a published journal article. The previous repository identified `10.5281/zenodo.22789431` as its Zenodo concept DOI; its status and DOI type must be confirmed before the definitive release. Do not cite that identifier as the version-specific DOI of this candidate. The definitive `1.2.0` citation, publication date and version-specific DOI should be recorded once confirmed by the authors and archive.

## Licence and data use

The Python source code is covered by the MIT Licence (`LICENSE`). The harmonised demonstration dataset is not covered by that licence. With permission from the respective data owners, the dataset is made available for testing the pipeline, reproducing the associated manuscript's analyses and evaluating reproducibility. Independent research, additional scientific publications, commercial applications and other uses beyond these purposes require prior permission from the respective data owners. Further redistribution requires permission from the relevant rights holders. See `DATA_USE_NOTICE.txt` for the data-use conditions and source acknowledgements.

## Acknowledgements

We gratefully acknowledge JohnBen Charles Ofucho for technical support in refactoring the Python implementation into a modular software architecture, enhancing its maintainability and usability.
