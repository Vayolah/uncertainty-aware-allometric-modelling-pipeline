"""Visualisation functions for the allometric pipeline."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import config
import utils
from methods.modeling import MODEL_NAMES


def plot_cohort(cohort_results, top_ranked_result, cohort):
    """
    9-panel diagnostic figure for the top-ranked eligible equation.
    """
    r   = top_ranked_result
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(
        f"Allometric Model Diagnostics - {cohort}-Year Cohort\n"
        f"{MODEL_NAMES.get(r['model_form'], r['model_form'])} "
        f"[{r['estimator']}] | n={r['n']}",
        fontsize=14, fontweight='bold', y=0.98
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.42, left=0.06, right=0.97, bottom=0.07, top=0.90)

    y      = r['y']
    y_hat  = r['final']['y_hat']
    resid  = r['final']['resid']
    y_kg   = r['y_kg']
    y_pred = r['y_kg_pred']

    # Panel 1 - Log-log scatter with regression line
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(r['X'][:, 1], y, color= config.COLOURS['scatter'],
                edgecolors='white', zorder=3, s=60, label='Observed')
    x_line = np.linspace(r['X'][:, 1].min(), r['X'][:, 1].max(), 100)
    if r['model_form'] == 'dbh':
        y_line = r['final']['params'][0] + r['final']['params'][1] * x_line
    else:
        y_line = r['final']['model'].predict(
            np.column_stack([np.ones(100), x_line,
                             np.full(100, r['X'][:, -1].mean())])
            if r['X'].shape[1] == 3 else
            np.column_stack([np.ones(100), x_line])
        )
    ax1.plot(x_line, y_line, color= config.COLOURS['ols'], lw=2, label=r['estimator'])
    ax1.set_xlabel({'dbh':'ln(DBH)', 'dbh_h':'ln(DBH) (height held fixed)', 'dbh2h':'ln(DBH²·H)', 'dbhh':'ln(DBH·H)'}[r['model_form']], fontsize=9)
    ax1.set_ylabel('ln(AGB)', fontsize=9)
    ax1.set_title('Log-log Regression', fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 2 - Observed vs Predicted (kg scale)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(y_kg, y_pred, color= config.COLOURS['ci'],
                edgecolors='white', zorder=3, s=60)
    lim = [min(y_kg.min(), y_pred.min()) * 0.9,
           max(y_kg.max(), y_pred.max()) * 1.1]
    ax2.plot(lim, lim, 'k--', lw=1, alpha=0.7, label='1:1 line')
    ax2.set_xlabel('Observed AGB (kg)', fontsize=9)
    ax2.set_ylabel('Predicted AGB (kg)', fontsize=9)
    ax2.set_title('Observed vs Predicted (kg)', fontsize=10)
    ax2.set_xlim(lim); ax2.set_ylim(lim)
    ax2.legend(fontsize=8)
    ax2.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 3 - Prediction intervals across DBH range
    ax3 = fig.add_subplot(gs[0, 2])
    if r['pi_curve'] is not None:
        dbh_r = r['dbh_range']
        pc    = r['pi_curve']
        ax3.fill_between(dbh_r, pc['pi_lower_kg'], pc['pi_upper_kg'],
                         alpha=0.2, color= config.COLOURS['pi'], label= f'{utils.ci_label()} PI')
        ax3.fill_between(dbh_r, pc['ci_lower_kg'], pc['ci_upper_kg'],
                         alpha=0.4, color= config.COLOURS['ci'], label= f'{utils.ci_label()} CI')
        ax3.plot(dbh_r, pc['y_hat_kg'],
                 color= config.COLOURS['ols'], lw=2, label= 'Predicted')
        # Use raw DBH for all model forms
        dbh_obs = np.exp(r['X'][:, 1]) if r['model_form'] == 'dbh' else r['dbh_vals']
        ax3.scatter(dbh_obs, y_kg, color= config.COLOURS['scatter'],
                    edgecolors='white', zorder=3, s=60, label='Observed (actual heights)' if r['model_form'] != 'dbh' else 'Observed')
    ax3.set_xlabel('DBH (cm)', fontsize=9)
    ax3.set_ylabel('AGB (kg)', fontsize=9)
    ax3.set_title('Prediction & confidence intervals' + ('\n(height fixed at cohort mean)' if r['model_form'] != 'dbh' else ''), fontsize=10)
    ax3.legend(fontsize=7)
    ax3.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 4 - Residuals vs Fitted
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(y_hat, resid, color= config.COLOURS['residual'],
                edgecolors='white', zorder=3, s=60)
    ax4.axhline(0, color='black', lw=1, linestyle='--')
    ax4.set_xlabel('Fitted values (log scale)', fontsize=9)
    ax4.set_ylabel('Residuals', fontsize=9)
    ax4.set_title('Residuals vs Fitted', fontsize=10)
    ax4.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 5 - Q-Q plot
    ax5 = fig.add_subplot(gs[1, 1])
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist='norm')
    ax5.scatter(osm, osr, color= config.COLOURS['residual'],
                edgecolors='white', zorder=3, s=60)
    line_x = np.array([osm[0], osm[-1]])
    ax5.plot(line_x, slope * line_x + intercept,
             color= config.COLOURS['ols'], lw=2)
    sw_stat, sw_p = stats.shapiro(resid)
    ax5.set_xlabel('Theoretical Quantiles', fontsize=9)
    ax5.set_ylabel('Sample Quantiles', fontsize=9)
    ax5.set_title(f'Normal Q-Q Plot\n(Shapiro-Wilk: W={sw_stat:.3f}, p={sw_p:.3f})',
                  fontsize=10)
    ax5.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 6 - Residual histogram
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.hist(resid, bins=min(10, r['n']//2 + 1),
             color= config.COLOURS['residual'], edgecolor= 'white', alpha=0.8)
    x_norm = np.linspace(resid.min(), resid.max(), 100)
    ax6_twin = ax6.twinx()
    ax6_twin.plot(x_norm, stats.norm.pdf(x_norm, resid.mean(), resid.std()),
                  color= config.COLOURS['ols'], lw=2)
    ax6_twin.set_yticks([])
    ax6.set_xlabel('Residuals', fontsize=9)
    ax6.set_ylabel('Frequency', fontsize=9)
    ax6.set_title('Residual Distribution', fontsize=10)
    ax6.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 7 - Bootstrap distribution of beta1
    ax7 = fig.add_subplot(gs[2, 0])
    boot_b1 = r['bootstrap']['params_dist'][:, 1]
    ax7.hist(boot_b1, bins=50, color= config.COLOURS['bootstrap'],
             edgecolor='white', alpha=0.8)
    ci_lo = r['bootstrap']['ci_params'][0, 1]
    ci_hi = r['bootstrap']['ci_params'][1, 1]
    ax7.axvline(r['final']['params'][1], color= config.COLOURS['ols'],
                lw=2, linestyle='-', label=f'Point={r["final"]["params"][1]:.3f}')
    ax7.axvline(ci_lo, color='red', lw=1.5, linestyle='--',
                label=f'{utils.ci_label()} CI [{ci_lo:.3f}, {ci_hi:.3f}]')
    ax7.axvline(ci_hi, color='red', lw=1.5, linestyle='--')
    b1_desc = ('DBH coefficient' if r['model_form'] == 'dbh_h'
               else 'allometric exponent')
    ax7.set_xlabel(rf'$\beta_1$ ({b1_desc})', fontsize=9)
    ax7.set_ylabel('Frequency', fontsize=9)
    ax7.set_title(f'Bootstrap Distribution of $\\beta_1$\n(B={config.B_BOOTSTRAP :,})', fontsize=10)
    ax7.legend(fontsize=7)
    ax7.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 8 - LOOCV: predicted vs observed
    ax8 = fig.add_subplot(gs[2, 1])
    valid_mask = ~np.isnan(r['loocv_predictions'])
    y_cv_valid = r['loocv_predictions'][valid_mask]
    y_true_cv  = r['y'][valid_mask]
    ax8.scatter(y_true_cv, y_cv_valid, color= config.COLOURS['bootstrap'],
                edgecolors='white', zorder=3, s=60)
    lo = min(y_true_cv.min(), y_cv_valid.min())
    hi = max(y_true_cv.max(), y_cv_valid.max())
    pad = max((hi-lo)*0.05, 1e-6)
    lim2 = [lo-pad, hi+pad]
    ax8.plot(lim2, lim2, 'k--', lw=1, alpha=0.7)
    ax8.set_xlabel('Observed ln(AGB)', fontsize=9)
    ax8.set_ylabel('LOOCV Predicted ln(AGB)', fontsize=9)
    ax8.set_title(f'LOOCV Validation\n($R^2$={r["loocv_r2"]:.4f}, '
                  f'$\\Delta R^2$={r["delta_r2"]:.4f})', fontsize=10)
    ax8.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    # Panel 9 - Cook's Distance
    ax9 = fig.add_subplot(gs[2, 2])
    cooks = r['influence']['cooks_d']
    ax9.bar(range(1, r['n']+1), cooks,
            color= config.COLOURS['residual'], edgecolor= 'white', alpha=0.8)
    thresh_c = 4 / r['n']
    ax9.axhline(thresh_c, color='red', lw=1.5, linestyle='--',
                label=f'Threshold = 4/n = {thresh_c:.3f}')
    ax9.set_xlabel("Tree index", fontsize=9)
    ax9.set_ylabel("Cook's Distance", fontsize=9)
    ax9.set_title("Cook's Distance\n(influence diagnostics)", fontsize=10)
    ax9.legend(fontsize=8)
    ax9.grid(True, color= config.COLOURS['grid'], alpha=0.8)

    fname = f"{config.OUTPUT_DIR}/{cohort}yr_{r['model_form']}_diagnostics.png"
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n  Figure saved: {fname}")
