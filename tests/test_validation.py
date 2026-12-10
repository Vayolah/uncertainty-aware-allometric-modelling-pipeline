"""Targeted tests for strict input checks, numerical safeguards and configuration."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import config
import utils
from data.preprocessor import prepare_data
from methods.modeling import build_model_matrix, bootstrap_model, loocv, run_ols, prediction_intervals
from methods.pipeline import main


class ValidationTests(unittest.TestCase):
    def test_bad_inputs_rejected(self):
        good = pd.DataFrame({'cohort':[5]*6,'dbh':[1.,2,3,4,5,6], 'agb':[1.,3,4,8,10,18], 'height':[1.,2,2.5,3,3.1,4]})
        for col, bad in [('height',np.nan),('cohort',np.nan),('cohort',5.5),('dbh',0),('agb',-1),('height',np.inf)]:
            with self.subTest(col=col, bad=bad), tempfile.TemporaryDirectory() as temp:
                df = good.astype(float); df.loc[1,col] = bad
                path = Path(temp)/'data.csv'; df.to_csv(path,index=False)
                with self.assertRaisesRegex(ValueError, f'Invalid {col}'):
                    prepare_data(path)
        with self.assertRaisesRegex(ValueError,'Rank-deficient'):
            build_model_matrix(good.assign(dbh=2), 'dbh', True)
        with self.assertRaisesRegex(ValueError,'AGB must vary'):
            build_model_matrix(good.assign(agb=2), 'dbh', True)

    def test_degenerate_resampling(self):
        X = np.column_stack([np.ones(5),[0,0,0,0,1]])
        y = np.array([1.,2,3,4,5])
        with contextlib.redirect_stdout(io.StringIO()):
            boot = bootstrap_model(X,y,B=100,seed=42)
        self.assertGreater(boot['n_valid'],1)
        self.assertLess(boot['n_valid'],100)
        with self.assertRaisesRegex(ValueError,'LOOCV fold'):
            loocv(X,y)
        with self.assertRaisesRegex(ValueError,'requires DBH'):
            loocv(X,y,use_wls=True)

    def test_no_height_and_configuration(self):
        df = pd.DataFrame({'cohort':[5]*8,'dbh':[1,2,3,4,5,6,7,8], 'agb':[1,3,4,8,10,18,22,30]})
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp)/'data.csv'; df.to_csv(path,index=False)
            with patch.multiple(config, DATA_FILE=str(path), OUTPUT_DIR=temp, COHORTS=None,
                               B_BOOTSTRAP=100, RANDOM_SEED=9, CI_LEVEL=.90, ALPHA=.10):
                self.assertEqual(utils.ci_label(),'90%')
                result = main()
                self.assertEqual(len(result[5]),1)
                self.assertEqual(result[5][0]['bootstrap']['B'],100)
                book = Path(temp)/'allometric_pipeline_results.xlsx'
                self.assertIn('90% PI upper (kg)', pd.read_excel(book,sheet_name='Prediction Intervals').columns)
                self.assertEqual(pd.read_excel(book,sheet_name='Ranking').shape[0],1)
                fit = result[5][0]['final']; x = result[5][0]['X'][:1]
                a = prediction_intervals(fit,x,1.,.90); b = prediction_intervals(fit,x,1.,.95)
                self.assertLess(a['pi_upper_kg'][0], b['pi_upper_kg'][0])
            with patch.multiple(config, DATA_FILE=str(path),OUTPUT_DIR=temp,COHORTS=[99]):
                with self.assertRaisesRegex(ValueError,'not present'):
                    main()


if __name__ == '__main__':
    unittest.main()
