"""Modelling functions for the allometric pipeline."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools import add_constant
from statsmodels.stats.diagnostic import het_breuschpagan
import config
import utils

MODEL_NAMES = {
    'dbh'   : 'Model 1 - ln(AGB) = a + b*ln(DBH)',
    'dbh_h' : 'Model 2 - ln(AGB) = a + b1*ln(DBH) + b2*ln(H)',
    'dbh2h' : 'Model 3a - ln(AGB) = a + b*ln(DBH^2*H)',
    'dbhh'  : 'Model 3b - ln(AGB) = a + b*ln(DBH*H)',
}


def descriptive_statistics(df, cohort, has_height):
    """Compute and display descriptive statistics for one cohort."""
    utils.subsection(f"DESCRIPTIVE STATISTICS - {cohort}-YEAR COHORT")

    cols = ['dbh', 'agb'] + (['height'] if has_height else [])
    stats_rows = []

    for col in cols:
        v = df[col].dropna()
        stats_rows.append({
            'Variable'  : col.upper(),
            'n'         : len(v),
            'Mean'      : v.mean(),
            'SD'        : v.std(),
            'Min'       : v.min(),
            'Median'    : v.median(),
            'Max'       : v.max(),
            'CV (%)'    : (v.std() / v.mean()) * 100
        })

    stats_df = pd.DataFrame(stats_rows)
    print(stats_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Log-transformed
    print(f"\n  Log-transformed variables:")
    log_rows = []
    for col in cols:
        v = np.log(df[col].dropna())
        log_rows.append({
            'Variable'  : f"ln({col.upper()})",
            'Mean'      : v.mean(),
            'SD'        : v.std(),
            'Min'       : v.min(),
            'Max'       : v.max(),
            'Skewness'  : stats.skew(v),
            'Kurtosis'  : stats.kurtosis(v)
        })
    log_df = pd.DataFrame(log_rows)
    print(log_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    return stats_df

def build_model_matrix(df, model_form, has_height):
    """
    Build X matrix and y vector for a given model form.

    Model forms:
      'dbh'        : ln(AGB) = a + b*ln(DBH)
      'dbh_h'      : ln(AGB) = a + b1*ln(DBH) + b2*ln(H)
      'dbh2h'      : ln(AGB) = a + b*ln(DBH^2*H)
      'dbhh'       : ln(AGB) = a + b*ln(DBH*H)
    """
    y = np.log(df['agb'].values)

    if model_form == 'dbh':
        X = add_constant(np.log(df['dbh'].values))
        labels = ['Intercept (beta0)', 'ln(DBH) (beta1)']

    elif model_form == 'dbh_h':
        if not has_height:
            return None, None, None
        X = add_constant(np.column_stack([
            np.log(df['dbh'].values),
            np.log(df['height'].values)
        ]))
        labels = ['Intercept (beta0)', 'ln(DBH) (beta1)', 'ln(H) (beta2)']

    elif model_form == 'dbh2h':
        if not has_height:
            return None, None, None
        composite = np.log(df['dbh'].values**2 * df['height'].values)
        X = add_constant(composite)
        labels = ['Intercept (beta0)', 'ln(DBH^2*H) (beta1)']

    elif model_form == 'dbhh':
        if not has_height:
            return None, None, None
        composite = np.log(df['dbh'].values * df['height'].values)
        X = add_constant(composite)
        labels = ['Intercept (beta0)', 'ln(DBH*H) (beta1)']

    else:
        raise ValueError(f"Unknown model form: {model_form}")

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite transformed values")
    if X.shape[1] != len(labels) or np.linalg.matrix_rank(X) != len(labels):
        raise ValueError(f"Rank-deficient design for {model_form}; check predictor variation and collinearity")
    if np.ptp(y) == 0:
        raise ValueError("AGB must vary within cohort")
    return X, y, labels

def run_ols(X, y, labels):
    """Fit OLS model and return result object with diagnostics."""
    model  = OLS(y, X).fit()
    y_hat  = model.fittedvalues
    resid  = model.resid
    n, p   = len(y), X.shape[1]

    # AIC (manual - consistent with log-likelihood definition)
    aic = model.aic

    # RMSE on log scale
    rmse_log = np.sqrt(np.mean(resid**2))

    return {
        'model'     : model,
        'params'    : model.params,
        'labels'    : labels,
        'y'         : y,
        'y_hat'     : y_hat,
        'resid'     : resid,
        'r2'        : model.rsquared,
        'r2_adj'    : model.rsquared_adj,
        'aic'       : aic,
        'rmse_log'  : rmse_log,
        'n'         : n,
        'p'         : p,
        'X'         : X,
    }

def breusch_pagan_test(ols_result):
    """
    Formal heteroscedasticity test.
    Returns (bp_stat, p_value, heteroscedastic: bool)
    """
    resid = ols_result['resid']
    X     = ols_result['X']

    # het_breuschpagan returns (lm_stat, lm_p, fstat, f_p)
    lm_stat, lm_p, fstat, f_p = het_breuschpagan(resid, X)

    if not np.isfinite([lm_stat, lm_p]).all():
        raise ValueError("Breusch–Pagan test returned non-finite statistics")
    heteroscedastic = lm_p < config.ALPHA

    print(f"\n  Breusch-Pagan Test:")
    print(f"    LM statistic : {lm_stat:.4f}")
    print(f"    p-value      : {lm_p:.4f}")
    print(f"    Decision     : {'WARNING: HETEROSCEDASTICITY DETECTED -> WLS will be applied' if heteroscedastic else 'OK: Heteroscedasticity not detected -> OLS retained'}")

    return lm_stat, lm_p, heteroscedastic

def unweighted_r2(y, y_hat, p):
    """
    Coefficient of determination from unweighted log-scale residuals.
    Used for WLS fits so that training R2 is directly comparable with
    LOOCV-R2 (computed unweighted) and with OLS-fitted models.
    p = number of model parameters, including the intercept.
    """
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    n = len(y)
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    r2_adj = 1 - (1 - r2) * (n - 1) / (n - p)
    return r2, r2_adj

def run_wls(X, y, ols_result, labels, dbh_vals):
    """
    WLS with inverse-square DBH weights: w_i = 1 / DBH_i^2
    Addresses residual heteroscedasticity associated with tree size
    using inverse-square DBH weights (Parresol, 1999).
    Only called when BP test is significant.
    """
    weights = 1.0 / (dbh_vals ** 2)
    weights = np.clip(weights, 1e-10, None)  # numerical stability

    model  = WLS(y, X, weights=weights).fit()
    y_hat  = model.fittedvalues
    resid  = model.resid
    n, p   = len(y), X.shape[1]

    rmse_log = np.sqrt(np.mean(resid**2))

    # Training R2 from unweighted log-scale residuals, so that it is on the
    # same scale as LOOCV-R2 and as R2 from OLS-fitted candidate models.
    r2, r2_adj = unweighted_r2(y, y_hat, p)

    return {
        'model'     : model,
        'params'    : model.params,
        'labels'    : labels,
        'y'         : y,
        'y_hat'     : y_hat,
        'resid'     : resid,
        'r2'        : r2,
        'r2_adj'    : r2_adj,
        'aic'       : model.aic,
        'rmse_log'  : rmse_log,
        'weights'   : weights,
        'n'         : n,
        'p'         : p,
        'X'         : X,
    }

def bootstrap_model(X, y, B=None, use_wls=False,
                    dbh_vals=None, seed=None):
    """
    Non-parametric bootstrap resampling.
    Returns percentile CIs for all parameters and R2.

    Default B = 5,000 iterations for percentile CIs
    (Efron & Tibshirani, 1993; Davison & Hinkley, 1997).
    WLS weights: w_i = 1/DBH_i^2 (Parresol, 1999).
    """
    B = config.B_BOOTSTRAP if B is None else B
    seed = config.RANDOM_SEED if seed is None else seed
    rng    = np.random.default_rng(seed)
    if use_wls and dbh_vals is None:
        raise ValueError("WLS bootstrap requires DBH values")
    n      = len(y)
    params = np.zeros((B, X.shape[1]))
    r2s    = np.zeros(B)

    for b in range(B):
        idx = rng.integers(0, n, size=n)
        Xb, yb = X[idx], y[idx]

        try:
            if np.linalg.matrix_rank(Xb) != Xb.shape[1] or np.ptp(yb) == 0:
                raise ValueError("Degenerate bootstrap draw")
            if use_wls and dbh_vals is not None:
                w  = 1.0 / (dbh_vals[idx] ** 2)
                w  = np.clip(w, 1e-10, None)
                m  = WLS(yb, Xb, weights=w).fit()
            else:
                m  = OLS(yb, Xb).fit()
            params[b] = m.params
            r2s[b]    = unweighted_r2(yb, m.fittedvalues, Xb.shape[1])[0]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            params[b] = np.nan
            r2s[b]    = np.nan

    # Remove failed iterations
    valid  = np.isfinite(params).all(axis=1) & np.isfinite(r2s)
    params = params[valid]
    r2s    = r2s[valid]
    n_valid = valid.sum()

    if n_valid < 2:
        raise ValueError("Fewer than two valid bootstrap draws")
    if n_valid != B:
        print(f"  WARNING: {B-n_valid} of {B} bootstrap draws failed; intervals use valid draws only.")
    lo, hi = (1 - config.CI_LEVEL) / 2 * 100, (1 + config.CI_LEVEL) / 2 * 100

    ci_params = np.percentile(params, [lo, hi], axis=0)
    ci_r2     = np.percentile(r2s,   [lo, hi])

    return {
        'params_dist' : params,
        'r2_dist'     : r2s,
        'ci_params'   : ci_params,   # shape (2, p): [lower, upper]
        'ci_r2'       : ci_r2,
        'n_valid'     : n_valid,
        'B'           : B,
    }

def print_bootstrap_results(boot, labels):
    print(f"\n  Bootstrap Results (B = {boot['B']:,}, "
          f"valid = {boot['n_valid']:,}):")
    print(f"  {'Parameter':<25} {'Point Est':>10} {(utils.ci_label()+' CI Lower'):>14} "
          f"{(utils.ci_label()+' CI Upper'):>14}")
    print(f"  {'-'*65}")
    # Note: point estimates printed separately from calling context
    for i, lbl in enumerate(labels):
        lo = boot['ci_params'][0, i]
        hi = boot['ci_params'][1, i]
        print(f"  {lbl:<25} {'[see OLS/WLS]':>10} {lo:>14.4f} {hi:>14.4f}")

    print(f"\n  R2 Bootstrap {utils.ci_label()} CI: [{boot['ci_r2'][0]:.4f}, "
          f"{boot['ci_r2'][1]:.4f}]")

def loocv(X, y, use_wls=False, dbh_vals=None):
    """
    LOOCV: fit model n times, each time predicting the left-out observation.

    Returns log-scale LOOCV-R2, LOOCV-RMSE, and held-out predictions.
    WLS weights: w_i = 1/DBH_i^2 (Parresol, 1999).
    """
    if use_wls and dbh_vals is None:
        raise ValueError("WLS LOOCV requires DBH values")
    n          = len(y)
    y_pred_cv  = np.zeros(n)

    for i in range(n):
        mask   = np.ones(n, dtype=bool)
        mask[i] = False
        Xtrain, ytrain = X[mask], y[mask]
        xtest          = X[i:i+1]

        try:
            if np.linalg.matrix_rank(Xtrain) != Xtrain.shape[1]:
                raise ValueError("Rank-deficient LOOCV fold")
            if use_wls and dbh_vals is not None:
                w = 1.0 / (dbh_vals[mask] ** 2)
                w = np.clip(w, 1e-10, None)
                m = WLS(ytrain, Xtrain, weights=w).fit()
            else:
                m = OLS(ytrain, Xtrain).fit()
            y_pred_cv[i] = m.predict(xtest)[0]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            raise ValueError(f"LOOCV fold {i+1}/{n} failed: {exc}") from exc

    if not np.isfinite(y_pred_cv).all():
        raise ValueError("Non-finite LOOCV prediction; incomplete validation")
    valid       = np.isfinite(y_pred_cv)
    y_cv        = y_pred_cv[valid]
    y_true      = y[valid]

    ss_res_cv   = np.sum((y_true - y_cv) ** 2)
    ss_tot      = np.sum((y_true - y_true.mean()) ** 2)
    loocv_r2    = 1 - ss_res_cv / ss_tot
    loocv_rmse  = np.sqrt(np.mean((y_true - y_cv) ** 2))

    return loocv_r2, loocv_rmse, y_pred_cv

def duan_smearing_factor(resid):
    """
    Non-parametric smearing factor (Duan, 1983).
    SF = mean(exp(residuals))

    Applied independently to OLS and WLS residuals.
    Corrects systematic underestimation bias from log back-transformation.
    """
    sf = np.mean(np.exp(resid))
    return sf

def back_transform(y_hat_log, sf):
    """Back-transform log-scale predictions to original scale (kg)."""
    return np.exp(y_hat_log) * sf

def compute_rmse_kg(y_kg_true, y_kg_pred):
    return np.sqrt(np.mean((y_kg_true - y_kg_pred) ** 2))

def prediction_intervals(fit_result, X_new, sf, ci_level=None):
    """
    Compute approximate CI (mean prediction) and PI (individual tree).

    CI: y0_hat +/- t * s * sqrt(x0' (X'X)^-1 x0)
    PI: y0_hat +/- t * s * sqrt(1 + x0' (X'X)^-1 x0)

    Both intervals are back-transformed using the Duan SF. The interval
    calculation uses the common unweighted X'X approximation for both OLS and
    WLS fits.
    """
    ci_level = config.CI_LEVEL if ci_level is None else ci_level
    model  = fit_result['model']
    n, p   = fit_result['n'], fit_result['p']
    X      = fit_result['X']
    resid  = fit_result['resid']
    sigma  = np.sqrt(np.sum(resid**2) / (n - p))
    t_crit = stats.t.ppf((1 + ci_level) / 2, df=n - p)

    # XtX inverse
    try:
        XtX_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(X.T @ X)

    y_hat_new  = model.predict(X_new)
    leverage   = np.array([x @ XtX_inv @ x for x in X_new])

    se_mean    = sigma * np.sqrt(leverage)
    se_pred    = sigma * np.sqrt(1 + leverage)

    ci_lower_log = y_hat_new - t_crit * se_mean
    ci_upper_log = y_hat_new + t_crit * se_mean
    pi_lower_log = y_hat_new - t_crit * se_pred
    pi_upper_log = y_hat_new + t_crit * se_pred

    return {
        'y_hat_log'    : y_hat_new,
        'y_hat_kg'     : np.exp(y_hat_new) * sf,
        'ci_lower_kg'  : np.exp(ci_lower_log) * sf,
        'ci_upper_kg'  : np.exp(ci_upper_log) * sf,
        'pi_lower_kg'  : np.exp(pi_lower_log) * sf,
        'pi_upper_kg'  : np.exp(pi_upper_log) * sf,
    }

def influence_diagnostics(fit_result):
    """
    Cook's Distance, leverage, standardised residuals.
    Flagged observations are REPORTED ONLY - not removed.
    Data integrity principle: all decisions made prior to pipeline.
    """
    # Fixed-weight WLS diagnostics in whitened space; OLS is the unit-weight case.
    model = fit_result['model']
    n, p = fit_result['n'], fit_result['p']
    Xw = model.model.wexog
    ew = model.wresid
    leverage = np.clip(np.sum(Xw * np.linalg.pinv(Xw).T, axis=1), 0., 1.)
    sigma = np.sqrt(model.scale)
    denom = 1 - leverage
    valid = (denom > 1e-12) & (sigma > 0)
    std_resid = np.full(n, np.nan)
    cooks_d = np.full(n, np.nan)
    std_resid[valid] = ew[valid] / (sigma * np.sqrt(denom[valid]))
    cooks_d[valid] = std_resid[valid]**2 * leverage[valid] / (p * denom[valid])
    if not valid.all():
        print("  WARNING: Influence diagnostics undefined for some observations.")

    # Thresholds
    thresh_std    = 2.0
    thresh_lev    = 2 * p / n
    thresh_cooks  = 4 / n

    flagged = {
        'std_resid'  : np.where(np.abs(std_resid) > thresh_std)[0],
        'leverage'   : np.where(leverage > thresh_lev)[0],
        'cooks'      : np.where(cooks_d > thresh_cooks)[0],
    }

    print(f"\n  Influence Diagnostics (thresholds: |e*|>{thresh_std}, "
          f"h>{thresh_lev:.3f}, D>{thresh_cooks:.3f}):")

    for name, idx in flagged.items():
        if len(idx) > 0:
            print(f"    {name:>12}: observations {idx+1} flagged "
                  f"(tree index {list(idx+1)})")
        else:
            print(f"    {name:>12}: no observations flagged")

    print(f"  NOTE: Flagged observations reported for interpretation in "
          f"Results section only.\n        No data modifications applied "
          f"(data integrity principle - see accompanying documentation).")

    return {
        'std_resid' : std_resid,
        'leverage'  : leverage,
        'cooks_d'   : cooks_d,
        'flagged'   : flagged,
    }
