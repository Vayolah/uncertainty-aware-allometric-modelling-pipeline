# Changelog

## 1.2.0-rc.1 — technical verification candidate (not published)

Baseline: supplied main-branch archive, commit `7af61db657a4bda2776a7c8090d43ecc7bbe69d9`.

### Added
- Full-precision leave-one-criterion-out ranking sensitivity analysis, exported with baseline scores and tied minima.
- Ranking worksheet and additional baseline, eligibility, configuration and resampling diagnostics in the summary workbook.
- Automated regression and validation tests, including explicit case-deletion verification of influence diagnostics.
- GitHub Actions clean-install and reproducibility workflow.

### Changed
- Strict CSV validation: fail on invalid values instead of deleting trees; check requested cohort, sample count, transformed predictors and rank deficiency.
- Explicit failure of incomplete LOOCV; screen and report failed bootstrap draws rather than treating degenerate fits as valid.
- Use configured significance threshold for M2; derive CI/PI labels and runtime seed from configuration.
- Deterministic exact composite-score tie order (higher LOOCV R², then model identifier); record tied minima in sensitivity output.
- Correct internally studentised residuals, leverage and Cook's distance, using whitened WLS geometry. These are diagnostic-only changes.
- Correct predictor-axis labels, distinguish conditional height curves, adjust figure layout and use 300 dpi PNG output.
- Remove blanket warning suppression. Update direct dependency pins to the observed successful environment, without claiming a successful fresh installation.
- Update README, citation metadata and release checklist. Document authorised limited-purpose public sharing of the demonstration dataset and acknowledge the modularisation contributor.

### Removed
- Tracked `.idea/` editor artefacts and Git-history-dependent `methods/_verify.py`; replaced by standalone tests.

### Preserved
- Modular layout, supplied demonstration CSV, candidate forms, baseline OLS and six-step methodology, WLS weight rule, bootstrap defaults, fixed-estimator LOOCV, smearing procedure, common interval approximation and five equally weighted ranking criteria.
- All 32 original summary columns for 12 candidates at exported precision; all original prediction-interval values; all eligible full-precision ranking metrics and all 66 baseline/sensitivity score rows in the frozen benchmark. Top-ranked models remain M3a, M3b, M3a.

### Publication gates
- Fresh dependency installation and successful GitHub Actions run.
- Final co-author approval of software and citation metadata; confirm contributor consent to be named. Limited-purpose public data sharing confirmed by lead researcher.
- Final release version/date and verified Zenodo DOI; update manuscript and archive metadata.

## 1.1.0 — previous published version

Retained as a historical release. The supplied December main-branch snapshot contains subsequent modular restructuring; this candidate is based on that snapshot, not the October release archive.
