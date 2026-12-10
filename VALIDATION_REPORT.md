# Validation report — 1.2.0-rc.1

Baseline: main-branch archive commit `7af61db657a4bda2776a7c8090d43ecc7bbe69d9`.

## Evidence
- Demonstration CSV byte-for-byte unchanged (SHA-256 `6684aac291c1b8ec7ea6872a03628ec9c2e7c3e7d8685499836b644850eb10ce`).
- 73 trees, 12 candidate models, 4 WLS decisions, 11 eligible models, 60,000 valid bootstrap draws, complete LOOCV folds.
- 32 original Summary columns x 12 rows unchanged at exported precision; all 9 Prediction Intervals columns x 12 rows unchanged.
- Tree-level predictions unchanged apart from corrected influence diagnostics and added model identifiers.
- 11 eligible full-precision ranking metric rows matched the earlier sensitivity benchmark within numerical tolerance. All 66 baseline and sensitivity rows match; top model unchanged in all 15 omission scenarios.
- Four unittest test methods passed (full regression, invalid inputs, degenerate resampling, height-free/configurable case). Cook's distance matched explicit case deletion in all 12 fits. Tests include multiple subcases.
- The final full demonstration run generated three 300 dpi diagnostic PNGs and a five-sheet Excel workbook.

## Environment and limitations
Python 3.13.5 on Linux; direct package versions are listed in requirements.txt. These installed versions executed successfully. The isolated pip installation attempt returned no available NumPy distribution; a fresh environment has not been verified. The global environment's `pip check` reported an unrelated moviepy/Pillow conflict. CI workflow provided but not run on GitHub. No claim is made that the pins are obtainable on every platform or that the tool is valid for every dataset.

## Release preparation status
The lead researcher confirmed permission to share the harmonised dataset for testing and reproduction of the manuscript results, and agreed to acknowledge the modularisation contributor separately. The README, data-use notice and release checklist have been updated accordingly. Contributor consent to be named and final co-author approval remain to be confirmed. Clean installation, GitHub verification, definitive publication and Zenodo archival metadata remain outstanding. No analytical code or data changes were made during this documentation update.
