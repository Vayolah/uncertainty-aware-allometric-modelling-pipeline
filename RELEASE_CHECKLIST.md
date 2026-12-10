# Release checklist — proposed v1.2.0

This package is a release candidate ready for branch-level verification, not a published release. Keep the original archive and v1.1.0 tag unchanged.

## Review and verification

- [x] Preserve and identify the supplied main-branch baseline (`7af61db657a4bda2776a7c8090d43ecc7bbe69d9`).
- [x] Integrate the ranking sensitivity analysis and run the demonstration with the original settings.
- [x] Compare the original summary, intervals and full-precision ranking benchmarks.
- [x] Add regression and input-validation tests; correct influence diagnostics and plotting labels.
- [x] Update README, direct requirements, citation candidate version and change history.
- [x] Lead researcher confirms permission to share the harmonised CSV publicly for pipeline testing and reproduction of the manuscript results. Dataset reuse conditions are documented. Retain the permission correspondence; do not assume permission to publish additional tree-level output files.
- [x] Retain existing citation authors and acknowledge JohnBen Charles Ofucho in README, as agreed with the lead researcher.
- [ ] Confirm contributor consent to be named and final co-author approval of citation metadata.
- [ ] On a separate development branch, upload changed and new files; remove tracked `.idea/` files and `methods/_verify.py` (adding `.gitignore` does not untrack existing files).
- [ ] Run the GitHub Actions workflow and confirm `pip install`, `pip check` and all tests pass in a fresh environment. Local clean installation could not be verified because the package resolver returned no NumPy distribution. Investigate package availability or network configuration if CI fails; rerun regression checks after any dependency changes.
- [ ] Inspect the generated figures, including corrected Cook's distance, and review the final manuscript and supplementary tables. If the manuscript reports earlier influence flags or diagnostics, replace them with corrected outputs. If the manuscript states no automated tie rule, update it to describe deterministic exact-score ordering, or remove the added rule; no demonstration top ranking changes.
- [ ] Verify final code licence and data-use notice.

## GitHub and Zenodo

- [ ] After review, set `CITATION.cff` version to `1.2.0`; add actual release date, not the date of this candidate. Update the README release status and record the actual validation environment. Confirm Zenodo integration settings before tagging.
- [ ] Merge reviewed branch and create a new `v1.2.0` tag/release targeting the tested commit. Do not retag or overwrite v1.1.0. Use CHANGELOG.md for release notes.
- [ ] Archive the exact final source on Zenodo, verify the DOI type and contents, and retain the version-specific DOI for the manuscript. If a DOI can be reserved before publication, include it in the citation metadata before tagging. Otherwise avoid changing the frozen archive silently; use the concept DOI in repository metadata only if verified, and cite the final version-specific DOI in the manuscript. Do not reuse the previous DOI as the new version DOI.
- [ ] Verify that GitHub source, Zenodo archive, manuscript data/code availability statement, and bibliography identify the same release and data access conditions.
- [ ] Obtain final author approval before public release.

## Suggested manuscript availability wording (complete after release)

The Python implementation (version 1.2.0) is archived at Zenodo ([verified version-specific DOI]) and maintained at https://github.com/Vayolah/uncertainty-aware-allometric-modelling-pipeline. The repository includes the modelling workflow, ranking sensitivity analysis, dependency specifications and reproducibility tests. The harmonised demonstration dataset is available with permission from the respective data owners for pipeline testing and reproduction of the reported results. Any other use requires prior permission from the respective data owners. The MIT licence applies to the code only; dataset-use conditions are specified in DATA_USE_NOTICE.txt.
