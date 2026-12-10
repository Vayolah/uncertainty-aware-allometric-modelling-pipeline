"""Ranking functions for the allometric pipeline."""

import pandas as pd
import numpy as np
import config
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
                and (r.get('beta2_pval') is None or not np.isfinite(r['beta2_pval'])
                     or r['beta2_pval'] >= config.ALPHA))
    ]
    if not eligible:
        raise ValueError('No eligible models')
    else:
        for r in valid:
            if r not in eligible:
                pv = r.get('beta2_pval', None)
                print(f'  NOTE: M2 excluded - beta2 p={pv}; requires p < {config.ALPHA}')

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
    if not np.isfinite(df_sel[['loocv_r2','delta_r2','aic','rmse_kg','ci_width']]).all().all():
        raise ValueError('Non-finite ranking metric')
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
    df_sel = df_sel.sort_values(['composite','loocv_r2','model_form'], ascending=[True,False,True])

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
          float_format=lambda x: f"{x:g}"))
    print(f"\n  Eligible models ranked from highest to lowest statistical support")
    print(f"  using five equally weighted criteria.")
    print(f"  Review equation form, beta1 and its bootstrap {utils.ci_label()} CI for biological")
    print(f"  plausibility before retaining a final equation.")
    print(f"  Rank 1 is the top-ranked eligible equation; it is not an automatic")
    print(f"  final recommendation.")


def ranking_sensitivity(ranked):
    """Omit each criterion in turn, using fixed full-precision ranks and eligibility."""
    criteria = {'LOOCV R2':'loocv_rank', 'Delta R2':'delta_r2_rank',
                'AIC':'aic_rank', 'RMSE kg':'rmse_kg_rank',
                'Bootstrap CI width':'ci_width_rank'}
    rows = []
    for omitted in ['None', *criteria]:
        cols = [v for k,v in criteria.items() if k != omitted]
        table = ranked.assign(score=ranked[cols].sum(axis=1)).sort_values(
            ['score','loocv_r2','model_form'], ascending=[True,False,True])
        for i, r in table.iterrows():
            rows.append(dict(excluded=omitted, model_form=r.model_form,
                estimator=r.estimator, score=r.score,
                rank=int((table.score < r.score).sum()+1),
                top_tie=bool(r.score == table.score.min()),
                top_after_loocv_tiebreak=bool(i == table.index[0])))
    return pd.DataFrame(rows)
