"""Export functions for the allometric pipeline."""

import numpy as np
import pandas as pd
import config
import utils
from methods.modeling import MODEL_NAMES
from methods.ranking import rank_eligible_models, ranking_sensitivity


def export_results(all_results, df_original):
    """Export comprehensive results to Excel workbook."""
    fname = f"{config.OUTPUT_DIR}/allometric_pipeline_results.xlsx"

    with pd.ExcelWriter(fname, engine='openpyxl') as writer:

        # Sheet 1 - Summary table across all cohorts and models
        summary_rows = []
        for cohort, results_list in all_results.items():
            for r in results_list:
                if r is None:
                    continue
                row = {
                    'Cohort'            : cohort,
                    'Model Form'        : MODEL_NAMES.get(r['model_form'], ''),
                    'Estimator'         : r['estimator'],
                    'n'                 : r['n'],
                    'R2'                : round(r['final']['r2'], 4),
                    'Adj R2'            : round(r['final']['r2_adj'], 4),
                    'AIC'               : round(r['final']['aic'], 3),
                    'RMSE (log)'        : round(r['final']['rmse_log'], 4),
                    'LOOCV R2'          : round(r['loocv_r2'], 4),
                    'LOOCV RMSE (log)'  : round(r['loocv_rmse'], 4),
                    'Delta R2 (overfit)'     : round(r['delta_r2'], 4),
                    'RMSE (kg)'         : round(r['rmse_kg'], 4),
                    'Smearing Factor'   : round(r['sf'], 6),
                    'BP p-value'        : round(r['bp_p'], 4),
                    'Heteroscedastic'   : r['heteroscedastic'],
                    'BP statistic': r['bp_stat'],
                    'Baseline OLS R2': r['ols']['r2'],
                    'Baseline OLS AIC': r['ols']['aic'],
                    'Baseline OLS RMSE (log)': r['ols']['rmse_log'],
                    'Bootstrap requested': r['bootstrap']['B'],
                    'Bootstrap valid': r['bootstrap']['n_valid'],
                    'LOOCV valid folds': len(r['loocv_predictions']),
                    'Height p-value': r['beta2_pval'],
                    'Beta1 CI width': r['ci_width'],
                    'CI level': config.CI_LEVEL,
                    'Bootstrap seed': config.RANDOM_SEED,
                    'Eligible': (r['model_form'] != 'dbh_h' or (r['beta2_pval'] is not None and np.isfinite(r['beta2_pval']) and r['beta2_pval'] < config.ALPHA)),
                    'Alpha': config.ALPHA,
                }
                # Parameters
                for i, lbl in enumerate(r['labels']):
                    row[f'Param: {lbl}'] = round(r['final']['params'][i], 4)
                    row[f'Bootstrap CI lower: {lbl}'] = \
                        round(r['bootstrap']['ci_params'][0, i], 4)
                    row[f'Bootstrap CI upper: {lbl}'] = \
                        round(r['bootstrap']['ci_params'][1, i], 4)
                row['Bootstrap R2 CI lower'] = round(r['bootstrap']['ci_r2'][0], 4)
                row['Bootstrap R2 CI upper'] = round(r['bootstrap']['ci_r2'][1], 4)
                summary_rows.append(row)

        pd.DataFrame(summary_rows).to_excel(
            writer, sheet_name='Summary', index=False)

        # Sheet 2 - Raw data with predictions from top-ranked eligible model
        pred_rows = []
        for cohort, results_list in all_results.items():
            # Use the top-ranked eligible equation (Rank 1 per composite ranking).
            valid_r = [r for r in results_list if r is not None]
            if not valid_r:
                continue
            _, best_r = rank_eligible_models(valid_r)
            if best_r is None:
                continue
            cohort_df = df_original[df_original['cohort'] == cohort].copy()
            cohort_df = cohort_df.reset_index(drop=True)
            cohort_df['ln_dbh']     = np.log(cohort_df['dbh'])
            cohort_df['ln_agb']     = np.log(cohort_df['agb'])
            cohort_df['ln_agb_pred'] = best_r['final']['y_hat']
            cohort_df['agb_pred_kg'] = best_r['y_kg_pred']
            cohort_df['residual_log'] = best_r['final']['resid']
            cohort_df['model_form'] = best_r['model_form']
            cohort_df['estimator'] = best_r['estimator']
            cohort_df['std_resid']   = best_r['influence']['std_resid']
            cohort_df['leverage']    = best_r['influence']['leverage']
            cohort_df['cooks_d']     = best_r['influence']['cooks_d']
            pred_rows.append(cohort_df)

        if pred_rows:
            pd.concat(pred_rows).to_excel(
                writer, sheet_name='Predictions', index=False)

        # Sheet 3 - Prediction intervals at dataset means
        #   (mean DBH, and mean height for height-based model forms)
        pi_rows = []
        for cohort, results_list in all_results.items():
            for r in results_list:
                if r is None or r['pi_at_mean'] is None:
                    continue
                pi = r['pi_at_mean']
                pi_rows.append({
                    'Cohort'        : cohort,
                    'Model Form'    : r['model_form'],
                    'Mean DBH (cm)' : round(r['dbh_mean'], 2),
                    'Mean H (m)'    : (round(r['h_mean'], 2)
                                       if r.get('h_mean') is not None
                                       else None),
                    'Predicted AGB (kg)' : round(pi['y_hat_kg'][0], 3),
                    f'{utils.ci_label()} CI lower (kg)' : round(pi['ci_lower_kg'][0], 3),
                    f'{utils.ci_label()} CI upper (kg)' : round(pi['ci_upper_kg'][0], 3),
                    f'{utils.ci_label()} PI lower (kg)' : round(pi['pi_lower_kg'][0], 3),
                    f'{utils.ci_label()} PI upper (kg)' : round(pi['pi_upper_kg'][0], 3),
                })
        pd.DataFrame(pi_rows).to_excel(
            writer, sheet_name='Prediction Intervals', index=False)

        ranking_rows, sensitivity_rows = [], []
        for cohort, results_list in all_results.items():
            ranked, _ = rank_eligible_models(results_list)
            ranking_rows.append(ranked.assign(cohort=cohort))
            sensitivity_rows.append(ranking_sensitivity(ranked).assign(cohort=cohort))
        pd.concat(ranking_rows, ignore_index=True).to_excel(writer, sheet_name='Ranking', index=False)
        pd.concat(sensitivity_rows, ignore_index=True).to_excel(writer, sheet_name='Ranking Sensitivity', index=False)

    print(f"\n  OK: Results exported to: {fname}")
