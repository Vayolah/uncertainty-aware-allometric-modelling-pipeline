# Changelog

All notable changes to the Uncertainty-Aware Allometric Modelling Pipeline are documented in this file.

## Version 1.2.0
This release introduces a modular software architecture, expanded analytical functionality, enhanced input validation and automated reproducibility testing, while preserving the established six-step statistical methodology.

### Software architecture
- Restructured the Python implementation into dedicated modules for data preparation, statistical modelling, model ranking, visualisation and output generation.
- Centralised analytical settings and parameters in config.py.
- Enhanced software maintainability, extensibility and usability.

### Added
- Integrated leave-one-criterion-out ranking sensitivity analysis using full-precision model metrics.
- Dedicated ranking and sensitivity analysis worksheets in the Excel output workbook.
- Expanded reporting of model eligibility, configuration settings and resampling diagnostics.
- Automated numerical regression and input validation tests.
- Numerical benchmark fixtures for reproducibility testing.

### Improved and corrected
- Enhanced input validation, resampling safeguards and error handling.
- Corrected predictor-axis labels for composite diameter–height models.
- Corrected influence diagnostics for OLS and WLS.
- Improved consistency of configurable confidence and significance levels.
- Added deterministic ordering of tied composite-ranking scores.
- Introduced automated reproducibility verification through GitHub Actions.

### Scientific reproducibility
The established candidate model formulations, baseline ordinary least squares fitting, six-step statistical methodology, composite-ranking criteria and demonstration dataset are preserved.

Numerical regression testing confirmed:
- Reproduction of the original model summary results for all 12 candidate models at their reported numerical precision.
- Reproduction of the original prediction interval values.
- Consistent retention of the highest-ranked model under all 15 leave-one-criterion-out ranking sensitivity scenarios.

Clean-environment installation, dependency compatibility and all four automated regression and validation tests were successfully verified using GitHub Actions and Python 3.13.

### Dependencies
Direct software dependencies are specified in requirements.txt, using versions verified through local execution and clean-environment GitHub Actions testing.

### Development provenance
The improvements in this release build upon the modular implementation represented by commit 7af61db657a4bda2776a7c8090d43ecc7bbe69d9.

### Version 1.1.0
Previous published version of the Uncertainty-Aware Allometric Modelling Pipeline, retained as a historical software release.

Earlier versions remain accessible through the GitHub repository's release history.
