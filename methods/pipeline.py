"""Pipeline functions for the allometric pipeline."""

import os
import numpy as np
import pandas as pd
import config
import utils
from data.preprocessor import prepare_data
from methods.modeling import (MODEL_NAMES, descriptive_statistics, build_model_matrix,
    run_ols, breusch_pagan_test, run_wls, bootstrap_model, print_bootstrap_results,
    loocv, duan_smearing_factor, back_transform, compute_rmse_kg,
    prediction_intervals, influence_diagnostics)
from methods.ranking import rank_eligible_models, print_model_comparison
from methods.visualization import plot_cohort
from methods.export import export_results


def run_pipeline(df, model_form, cohort, has_height):
    """
    Execute the baseline OLS fit and the six-step pipeline for one model
    form on one cohort.
    Returns a results dictionary.
    """
    print(f"\n{'='*72}")
    print(f"  {MODEL_NAMES.get(model_form, model_form)}")
    print(f"{'='*72}")

    # Build model matrix
    X, y, labels = build_model_matrix(df, model_form, has_height)
    if X is None:
        print(f"  WARNING: Skipped - height data not available for this model form.")
        return None

    n = len(y)
    if n < 5:
        raise ValueError(f"Cohort {cohort}: at least five observations required")

    y_kg = np.exp(y)   # original scale AGB

    # --- BASELINE: OLS ---
    print(f"\n  BASELINE: Classical OLS")
    ols = run_ols(X, y, labels)

    print(f"  {'Parameter':<25} {'Estimate':>12} {'Std Error':>12} "
          f"{'t-stat':>10} {'p-value':>10}")
    print(f"  {'-'*70}")
    for i, lbl in enumerate(labels):
        p_val = ols['model'].pvalues[i]
        t_val = ols['model'].tvalues[i]
        se    = ols['model'].bse[i]
        star  = '***' if p_val<0.001 else '**' if p_val<0.01 else \
                '*' if p_val<0.05 else ''
        print(f"  {lbl:<25} {ols['params'][i]:>12.4f} {se:>12.4f} "
              f"{t_val:>10.3f} {p_val:>10.4f} {star}")

    print(f"\n  R2={ols['r2']:.4f}  Adj.R2={ols['r2_adj']:.4f}  "
          f"AIC={ols['aic']:.3f}  RMSE(log)={ols['rmse_log']:.4f}")

    # Extract raw DBH values for WLS weights (Parresol, 1999)
    dbh_vals = df['dbh'].values

    # --- STEP 1: BREUSCH-PAGAN ---
    print(f"\n  STEP 1: Breusch-Pagan Heteroscedasticity Test")
    bp_stat, bp_p, heteroscedastic = breusch_pagan_test(ols)

    # --- STEP 2: WLS (conditional) ---
    if heteroscedastic:
        print(f"\n  STEP 2: Weighted Least Squares (BP p={bp_p:.4f} < {config.ALPHA})")
        wls = run_wls(X, y, ols, labels, dbh_vals)
        final = wls
        estimator = 'WLS'

        print(f"  {'Parameter':<25} {'Estimate':>12} {'Std Error':>12}")
        print(f"  {'-'*52}")
        for i, lbl in enumerate(labels):
            se = wls['model'].bse[i]
            print(f"  {lbl:<25} {wls['params'][i]:>12.4f} {se:>12.4f}")

        print(f"\n  WLS: R2={wls['r2']:.4f}  Adj.R2={wls['r2_adj']:.4f}  "
              f"AIC={wls['aic']:.3f}  RMSE(log)={wls['rmse_log']:.4f}")
    else:
        print(f"\n  STEP 2: WLS not required (BP p={bp_p:.4f} >= {config.ALPHA})")
        wls = None
        final = ols
        estimator = 'OLS'

    # --- STEP 3: BOOTSTRAP ---
    print(f"\n  STEP 3: Bootstrap (B = {config.B_BOOTSTRAP :,})")
    boot = bootstrap_model(
        X, y, B= config.B_BOOTSTRAP,
        use_wls=heteroscedastic,
        dbh_vals=dbh_vals
    )
    print_bootstrap_results(boot, labels)

    # Print point estimates alongside bootstrap CIs
    print(f"\n  Point estimates vs bootstrap CIs:")
    print(f"  {'Parameter':<25} {'Point Est':>12} {(utils.ci_label()+' CI'):>22}")
    print(f"  {'-'*62}")
    for i, lbl in enumerate(labels):
        lo = boot['ci_params'][0, i]
        hi = boot['ci_params'][1, i]
        print(f"  {lbl:<25} {final['params'][i]:>12.4f} "
              f"  [{lo:.4f}, {hi:.4f}]")

    r2_pt = final['r2']
    print(f"  {'R2':<25} {r2_pt:>12.4f}   "
          f"[{boot['ci_r2'][0]:.4f}, {boot['ci_r2'][1]:.4f}]")

    # --- STEP 4: LOOCV ---
    print(f"\n  STEP 4: Leave-One-Out Cross-Validation")
    loocv_r2, loocv_rmse, y_cv = loocv(
        X, y,
        use_wls=heteroscedastic,
        dbh_vals=dbh_vals
    )
    delta_r2 = final['r2'] - loocv_r2
    print(f"  Training R2    : {final['r2']:.4f}")
    print(f"  LOOCV-R2       : {loocv_r2:.4f}")
    print(f"  Overfit gap dR2: {delta_r2:.4f} "
          f"({'WARNING: substantial' if delta_r2>0.15 else 'OK: acceptable'})")
    print(f"  LOOCV-RMSE     : {loocv_rmse:.4f} (log scale)")

    # --- STEP 5: DUAN SMEARING FACTOR ---
    print(f"\n  STEP 5: Duan Smearing Factor")
    sf = duan_smearing_factor(final['resid'])
    y_kg_pred = back_transform(final['y_hat'], sf)
    rmse_kg   = compute_rmse_kg(y_kg, y_kg_pred)

    print(f"  Smearing Factor (SF) : {sf:.6f}")
    print(f"  RMSE (kg dry weight) : {rmse_kg:.4f} kg")

    # --- STEP 6: PREDICTION INTERVALS ---
    print(f"\n  STEP 6: Prediction Intervals")

    # At dataset means (mean DBH, plus mean height for height-based forms)
    dbh_mean  = df['dbh'].mean()
    dbh_range = np.linspace(df['dbh'].min(), df['dbh'].max(), 100)

    # Build X_new at the dataset means
    def make_x_new(dbh_val, h_val=None):
        if model_form == 'dbh':
            return np.array([[1, np.log(dbh_val)]])
        elif model_form == 'dbh_h' and h_val is not None:
            return np.array([[1, np.log(dbh_val), np.log(h_val)]])
        elif model_form == 'dbh2h' and h_val is not None:
            return np.array([[1, np.log(dbh_val**2 * h_val)]])
        elif model_form == 'dbhh' and h_val is not None:
            return np.array([[1, np.log(dbh_val * h_val)]])
        return None

    h_mean = df['height'].mean() if has_height else None
    x_mean = make_x_new(dbh_mean, h_mean)

    if x_mean is not None:
        pi_mean = prediction_intervals(final, x_mean, sf)
        if model_form == 'dbh':
            print(f"  At mean DBH = {dbh_mean:.2f} cm:")
        else:
            print(f"  At mean DBH = {dbh_mean:.2f} cm and mean H = {h_mean:.2f} m:")
        print(f"    Point prediction : {pi_mean['y_hat_kg'][0]:.3f} kg")
        print(f"    {utils.ci_label()} CI           : [{pi_mean['ci_lower_kg'][0]:.3f}, "
              f"{pi_mean['ci_upper_kg'][0]:.3f}] kg")
        print(f"    {utils.ci_label()} PI           : [{pi_mean['pi_lower_kg'][0]:.3f}, "
              f"{pi_mean['pi_upper_kg'][0]:.3f}] kg")

    # Build prediction curve across DBH range
    if model_form == 'dbh':
        X_range = np.column_stack([np.ones(100), np.log(dbh_range)])
    elif model_form == 'dbh_h' and has_height:
        X_range = np.column_stack([np.ones(100), np.log(dbh_range),
                                   np.full(100, np.log(h_mean))])
    elif model_form == 'dbh2h' and has_height:
        X_range = np.column_stack([np.ones(100),
                                   np.log(dbh_range**2 * h_mean)])
    elif model_form == 'dbhh' and has_height:
        X_range = np.column_stack([np.ones(100),
                                   np.log(dbh_range * h_mean)])
    else:
        X_range = None

    pi_curve = prediction_intervals(final, X_range, sf) if X_range is not None else None

    if not np.isfinite(y_kg_pred).all() or not np.isfinite(rmse_kg):
        raise ValueError(f"Non-finite biomass predictions for cohort {cohort}, {model_form}")

    # --- INFLUENCE DIAGNOSTICS ---
    influence = influence_diagnostics(final)

    # --- RETURN ALL RESULTS ---
    return {
        'model_form'        : model_form,
        'cohort'            : cohort,
        'estimator'         : estimator,
        'n'                 : n,
        'labels'            : labels,
        'ols'               : ols,
        'wls'               : wls,
        'final'             : final,
        'bp_stat'           : bp_stat,
        'bp_p'              : bp_p,
        'heteroscedastic'   : heteroscedastic,
        'bootstrap'         : boot,
        'loocv_r2'          : loocv_r2,
        'loocv_rmse'        : loocv_rmse,
        'loocv_predictions' : y_cv,
        'delta_r2'          : delta_r2,
        'sf'                : sf,
        'rmse_kg'           : rmse_kg,
        'y_kg'              : y_kg,
        'y_kg_pred'         : y_kg_pred,
        'pi_at_mean'        : pi_mean if x_mean is not None else None,
        'dbh_mean'          : dbh_mean,
        'h_mean'            : h_mean if model_form != 'dbh' else None,
        'dbh_range'         : dbh_range,
        'pi_curve'          : pi_curve,
        'influence'         : influence,
        'X'                 : X,
        'y'                 : y,
        'dbh_vals'          : dbh_vals,
        'beta2_pval'        : (final['model'].pvalues[2]
                               if (model_form == 'dbh_h'
                               and len(final['model'].pvalues) > 2)
                               else None),
        # CI width of beta1 - narrower = more precise = better for MRV
        'ci_width'          : float(boot['ci_params'][1, 1]
                               - boot['ci_params'][0, 1]),
    }

def main():
    if not (0 < config.ALPHA < 1 and 0 < config.CI_LEVEL < 1):
        raise ValueError("ALPHA and CI_LEVEL must be between zero and one")
    if not isinstance(config.B_BOOTSTRAP, int) or config.B_BOOTSTRAP < 2:
        raise ValueError("B_BOOTSTRAP must be an integer >= 2")
    np.random.seed(config.RANDOM_SEED)
    utils.make_output_dir()

    print(utils.sep())
    print("  UNCERTAINTY-AWARE ALLOMETRIC MODELLING PIPELINE")
    print("  Six-Step Integrated Analytical Pipeline")
    print(utils.sep())

    # Load data
    df, has_height = prepare_data(config.DATA_FILE)

    # Determine cohorts to process
    available_cohorts = sorted(df['cohort'].unique().tolist())
    cohorts_to_run    = config.COHORTS if config.COHORTS is not None else available_cohorts
    if not cohorts_to_run or len(set(cohorts_to_run)) != len(cohorts_to_run):
        raise ValueError("COHORTS must contain at least one unique cohort or be None")
    if not set(cohorts_to_run).issubset(available_cohorts):
        raise ValueError("Requested cohort not present in dataset")
    print(f"\n  Cohorts to process: {cohorts_to_run}")
    print(f"  Height data available: {has_height}")

    # Determine model forms to test
    if has_height:
        model_forms = ['dbh', 'dbh_h', 'dbh2h', 'dbhh']
    else:
        model_forms = ['dbh']
        print("  WARNING: Height not available - only Model 1 (DBH only) will be tested.")

    all_results = {}

    # Process each cohort
    for cohort in cohorts_to_run:
        utils.section(f"COHORT: {cohort}-YEAR-OLD STAND")

        cohort_df = df[df['cohort'] == cohort].copy().reset_index(drop=True)
        n = len(cohort_df)

        if n < 5:
            raise ValueError(f"Cohort {cohort}: at least five observations required")

        print(f"\n  n = {n} trees")

        # Descriptive statistics
        descriptive_statistics(cohort_df, cohort, has_height)

        # Run pipeline for each model form
        results_list = []
        for mf in model_forms:
            result = run_pipeline(cohort_df, mf, cohort, has_height)
            results_list.append(result)

        all_results[cohort] = results_list

        # Model selection
        valid_results = [r for r in results_list if r is not None]
        if valid_results:
            df_sel, top_ranked = rank_eligible_models(valid_results)
            print_model_comparison(df_sel, cohort)

            # Diagnostic figure for top-ranked eligible equation
            plot_cohort(results_list, top_ranked, cohort)

    # Cross-cohort comparison
    if len(all_results) > 1:
        utils.section("CROSS-COHORT COMPARISON - TOP-RANKED ELIGIBLE EQUATIONS")
        comp_rows = []
        for cohort, rlist in all_results.items():
            # Use the top-ranked eligible equation per cohort.
            valid_r = [x for x in rlist if x is not None]
            if not valid_r:
                continue
            _, r = rank_eligible_models(valid_r)
            if r is None:
                continue
            comp_rows.append({
                    'Cohort'          : f"{cohort}-year",
                    'Model'           : r['model_form'],
                    'n'               : r['n'],
                    'beta0'              : round(r['final']['params'][0], 4),
                    'beta1'              : round(r['final']['params'][1], 4),
                    'R2'              : round(r['final']['r2'], 4),
                    'LOOCV-R2'        : round(r['loocv_r2'], 4),
                    'Delta R2'        : round(r['delta_r2'], 4),
                    'RMSE (kg)'       : round(r['rmse_kg'], 4),
                    'SF'              : round(r['sf'], 6),
                    'Estimator'       : r['estimator'],
                    'BP p-value'      : round(r['bp_p'], 4),
                })
        if comp_rows:
            cdf = pd.DataFrame(comp_rows)
            print(cdf.to_string(index=False,
                  float_format=lambda x: f"{x:.4f}"))

    # Export to Excel
    export_results(all_results, df)

    utils.section("PIPELINE COMPLETE")
    print(f"  All results saved to: {os.path.abspath(config.OUTPUT_DIR)}/")
    print(f"  Files generated:")
    for f in os.listdir(config.OUTPUT_DIR):
        print(f"    - {f}")
    print(f"\n{utils.sep()}\n")
    return all_results
