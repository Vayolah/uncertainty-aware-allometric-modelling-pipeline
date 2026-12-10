# Validation report — Version 1.2.0

## 1. Overview
This report documents the computational validation and reproducibility testing of Version 1.2.0 of the Uncertainty-Aware Allometric Modelling Pipeline.

Validation was undertaken to establish numerical consistency with the preceding implementation, evaluate the implemented analytical safeguards and confirm the successful execution in a separate computing environment.

## 2. Data Integrity
The harmonised Gazi Bay demonstration dataset was verified against the preceding implementation.

- All 73 destructive-harvest observations were preserved.
- No tree measurements were altered or removed.
- The demonstration CSV remained byte-for-byte identical.
  
###  Dataset SHA-256 checksum:
6684aac291c1b8ec7ea6872a03628ec9c2e7c3e7d8685499836b644850eb10ce

## 3. Numerical regression testing
The modular implementation was evaluated against numerical benchmarks generated using the preceding implementation.

| Verification criterion | Outcome |
|---|---|
| Destructive-harvest observations | 73 |
| Candidate allometric models evaluated | 12 |
| Models triggering weighted least squares | 4 |
| Models eligible for composite ranking | 11 |
| Valid bootstrap draws | 60,000 |
| Leave-one-out cross-validation | All folds completed |
| Original model summary values | Reproduced at exported numerical precision |
| Original confidence and prediction interval values | Reproduced at exported numerical precision |
| Ranking sensitivity scenarios preserving model selection | 15 of 15 |

All 32 original model summary columns and nine prediction interval worksheet columns were reproduced across the 12 candidate models at their reported numerical precision.

Tree-level predictions remained unchanged. Influence diagnostic values were updated following correction of their statistical implementation.

###  Retained allometric models

| Demonstration dataset | Retained model | Estimator | Training R² | LOOCV-R² |
|---|---|---|---:|---:|
| 5-year | M3a | WLS | 0.815 | 0.454 |
| 6-year | M3b | OLS | 0.965 | 0.949 |
| 12-year | M3a | OLS | 0.947 | 0.941 |

The retained model formulations, fitted coefficients and principal predictive performance statistics were reproduced following software restructuring and enhancement.

## 4. Ranking sensitivity analysis
The integrated leave-one-criterion-out ranking sensitivity analysis was evaluated against previously established numerical benchmarks.

All 11 eligible model-ranking metric records and 66 baseline and sensitivity-ranking records matched the corresponding benchmarks within the specified numerical tolerances.

The highest-ranked model remained unchanged in all 15 individual criterion-omission scenarios across the three demonstration datasets.

## 5. Automated testing
The repository includes automated regression and validation tests covering the following:

| Test | Verification area | Outcome |
|---|---|---|
| `test_demonstration` | Numerical reproduction of demonstration results | Passed |
| `test_bad_inputs_rejected` | Detection and rejection of invalid input data | Passed |
| `test_degenerate_resampling` | Safeguards against degenerate resampling | Passed |
| `test_no_height_and_configuration` | Height-free datasets and alternative configuration settings | Passed |

Additional verification of Cook's distance calculations against explicit observation-deletion calculations confirmed numerical agreement across all 12 candidate model fits.

## 6. Computing environment
Local computational verification was undertaken using Python 3.13.5 on Linux. Direct software dependencies and their tested versions are specified in requirements.txt. The software was evaluated in a clean GitHub Actions environment using Python 3.13 and an Ubuntu Linux runner.

The following checks were completed successfully:
- Installation of the specified software dependencies.
- Dependency compatibility assessment using pip check.
- Execution of all four automated regression and validation tests.

The automated verification workflow is provided in .github/workflows/reproducibility.yml.

Numerical regression benchmarks are provided in tests/fixtures/.

## 7. Reproducing the validation tests
The automated test suite can be executed from the repository root using:

```bash
python -m unittest discover -s tests -v
```

The tests evaluate the implementation against the supplied numerical benchmarks and verify selected input validation and analytical safeguards.

## 8. Validation scope
Computational validation establishes numerical reproducibility for the demonstration datasets and verifies the behaviour of the software under the tested input and configuration scenarios.

Application to other destructive-harvest datasets requires consideration of sampling design, measurement conventions, statistical assumptions and biological plausibility.

## 9. Validation conclusion
Version 1.2.0 successfully reproduced the principal numerical results of the preceding implementation while incorporating a modular software architecture, integrated ranking sensitivity analysis, enhanced analytical safeguards, corrected influence diagnostics and automated reproducibility testing.

Successful execution in both the local development environment and a clean GitHub Actions environment provides computational evidence of the reproducibility of the implemented analytical workflow.

## 10. Development provenance
Reference implementation: commit 7af61db657a4bda2776a7c8090d43ecc7bbe69d9.

GitHub repository: https://github.com/Vayolah/uncertainty-aware-allometric-modelling-pipeline








