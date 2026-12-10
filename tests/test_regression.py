"""Regression checks against the frozen pre-change audit and sensitivity outputs."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import config
from methods.pipeline import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures'


class RegressionTests(unittest.TestCase):
    def test_demonstration(self):
        with tempfile.TemporaryDirectory() as temp, patch.multiple(
                config, DATA_FILE=str(ROOT / 'gazi_bay_rhizophora_mucronata_allometry_data.csv'),
                OUTPUT_DIR=temp, B_BOOTSTRAP=5000, RANDOM_SEED=42, ALPHA=0.05,
                CI_LEVEL=0.95, COHORTS=None), contextlib.redirect_stdout(io.StringIO()):
            results = main()
            book = Path(temp) / 'allometric_pipeline_results.xlsx'
            for sheet, filename in [('Summary','expected_summary'),
                                    ('Prediction Intervals','expected_intervals')]:
                expected = pd.read_csv(FIXTURES / (filename + '.csv'))
                actual = pd.read_excel(book, sheet_name=sheet)
                pd.testing.assert_frame_equal(actual[expected.columns], expected,
                                              check_dtype=False, rtol=1e-8, atol=1e-9)
            summary = pd.read_excel(book, sheet_name='Summary')
            self.assertEqual(len(summary), 12)
            self.assertEqual(summary['Bootstrap valid'].sum(), 60000)
            self.assertTrue((summary['LOOCV valid folds'] == summary['n']).all())
            self.assertEqual(summary['Heteroscedastic'].sum(), 4)
            self.assertEqual(summary['Eligible'].sum(), 11)
            pred = pd.read_excel(book, sheet_name='Predictions')
            self.assertEqual(len(pred), 73)
            expected = pd.read_csv(FIXTURES / 'ranking_sensitivity_metrics.csv')
            actual = pd.read_excel(book, sheet_name='Ranking')
            keys = ['cohort', 'model_form']
            pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),
                expected.sort_values(keys).reset_index(drop=True), check_dtype=False, rtol=1e-8, atol=1e-9)
            expected = pd.read_csv(FIXTURES / 'ranking_sensitivity_results.csv', keep_default_na=False)
            actual = pd.read_excel(book, sheet_name='Ranking Sensitivity', keep_default_na=False)
            actual['model'] = actual['model_form'].map({'dbh':'M1','dbh_h':'M2','dbh2h':'M3a','dbhh':'M3b'})
            keys = ['cohort','excluded','model']
            pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),
                expected.sort_values(keys).reset_index(drop=True), check_dtype=False)
            for cohort, form in {5:'dbh2h',6:'dbhh',12:'dbh2h'}.items():
                top = actual[(actual.cohort == cohort) & actual.top_after_loocv_tiebreak]
                self.assertEqual(len(top), 6)
                self.assertTrue((top.model_form == form).all())
            self.assertEqual(len(list(Path(temp).glob('*.png'))), 3)
            # Compare all OLS/WLS influence diagnostics with explicit case deletion.
            for group in results.values():
                for r in group:
                    fit = r['final']['model']; Xw = fit.model.wexog; yw = fit.model.wendog
                    for i in range(r['n']):
                        mask = np.arange(r['n']) != i
                        beta = np.linalg.lstsq(Xw[mask], yw[mask], rcond=None)[0]
                        change = Xw @ (fit.params-beta)
                        distance = (change @ change)/(Xw.shape[1]*fit.scale)
                        np.testing.assert_allclose(r['influence']['cooks_d'][i], distance, rtol=1e-7, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
