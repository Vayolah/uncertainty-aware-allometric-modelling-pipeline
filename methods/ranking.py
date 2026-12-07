"""Ranking functions for the allometric pipeline."""

import pandas as pd
import utils


def rank_eligible_models(results_list):
    """
    Rank eligible candidate equations across five equally weighted criteria:
    LOOCV-R2 (higher), dR2 (lower), AIC (lower), RMSE(kg) (lower),
    and bootstrap CI width (lower).

    The function returns the full ranked table and the top-ranked eligible
    candidate. The pipeline does not designate a final retained equation;
    biological plausibility review remains an analyst-driven step.
    """
    valid = [r for r in results_list if r is not None]
    if not valid:
        return None

    # Exclude M2 (dbh_h) if beta2 (height coefficient) not significant
    # Retaining a non-significant predictor inflates complexity without
    # improving predictive value (Sileshi, 2014; Dutca et al., 2020).
    eligible = [
        r for r in valid
        if not (r['model_form'] == 'dbh_h'
                and r.get('beta2_pval') is not None
                and r['beta2_pval'] >= 0.05)
    ]
    if not eligible:
        eligible = valid
        print('  NOTE: All models have non-significant beta2; using full set.')
    else:
        for r in valid:
            if r not in eligible:
                pv = r.get('beta2_pval', None)
                print(f'  NOTE: M2 excluded - beta2 p={pv:.4f} >= 0.05')

    df_sel = pd.DataFrame([{
        'model_form'  : r['model_form'],
        'estimator'   : r['estimator'],
        'n'           : r['n'],
        'r2'          : r['final']['r2'],
        'r2_adj'      : r['final']['r2_adj'],
        'aic'         : r['final']['aic'],
        'loocv_r2'    : r['loocv_r2'],
        'loocv_rmse'  : r['loocv_rmse'],
        'delta_r2'    : r['delta_r2'],
        'rmse_kg'     : r['rmse_kg'],
        'sf'          : r['sf'],
        'bp_p'        : r['bp_p'],
        'ci_width'    : r['ci_width'],
    } for r in eligible])

    # Composite ranking across five equally weighted criteria.
    # Each eligible model receives a rank for each criterion; the lowest
    # summed composite score indicates the highest statistical support.
    # CI width rewards MRV-relevant parameter precision:
    #   LOOCV-R2  higher is better (ascending=False)
    #   dR2       lower is better  (ascending=True)  - overfitting gap
    #   AIC       lower is better  (ascending=True)
    #   RMSE(kg)  lower is better  (ascending=True)  - original-scale prediction error
    #   CI width  lower is better  (ascending=True)  - parameter precision (MRV alignment)
    df_sel['loocv_rank']    = df_sel['loocv_r2'].rank(ascending=False)
    df_sel['delta_r2_rank'] = df_sel['delta_r2'].rank(ascending=True)
    df_sel['aic_rank']      = df_sel['aic'].rank(ascending=True)
    df_sel['rmse_kg_rank']  = df_sel['rmse_kg'].rank(ascending=True)
    df_sel['ci_width_rank'] = df_sel['ci_width'].rank(ascending=True)
    df_sel['composite']     = (df_sel['loocv_rank']
                               + df_sel['delta_r2_rank']
                               + df_sel['aic_rank']
                               + df_sel['rmse_kg_rank']
                               + df_sel['ci_width_rank'])
    df_sel = df_sel.sort_values('composite')

    # Return the full ranked table plus the top-ranked eligible candidate.
    # Final equation retention remains subject to analyst review for biological
    # plausibility, consistent with the manuscript workflow.
    top_ranked_result = eligible[df_sel.index[0]]
    return df_sel, top_ranked_result

def print_model_comparison(df_sel, cohort):
    utils.subsection(f"MODEL COMPARISON TABLE - {cohort}-YEAR COHORT")
    # Performance metrics
    cols = ['model_form','estimator','n','r2','r2_adj','aic',
            'loocv_r2','delta_r2','rmse_kg','sf','bp_p']
    print(df_sel[cols].to_string(index=False,
          float_format=lambda x: f"{x:.4f}"))
    # Composite ranking breakdown
    print(f"\n  Composite ranking (1 = best per criterion):")
    rank_cols = ['model_form','loocv_rank','delta_r2_rank',
                 'aic_rank','rmse_kg_rank','ci_width_rank','composite']
    available = [c for c in rank_cols if c in df_sel.columns]
    print(df_sel[available].to_string(index=False,
          float_format=lambda x: f"{x:.0f}"))
    print(f"\n  Eligible models ranked from highest to lowest statistical support")
    print(f"  using five equally weighted criteria.")
    print(f"  Review equation form, beta1 and its bootstrap 95% CI for biological")
    print(f"  plausibility before retaining a final equation.")
    print(f"  Rank 1 is the top-ranked eligible equation; it is not an automatic")
    print(f"  final recommendation.")
