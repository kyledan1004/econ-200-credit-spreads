"""Optional VIX-based feasible weighted least squares."""

import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm

from prepare_data import MAIN_PREDICTORS, Y, prepare_data
from track_a import (
    diagnose_mlr,
    plot_mlr_qq,
    plot_mlr_residuals_over_time,
    plot_mlr_residuals_vs_fitted,
    plot_wls_weighted_residuals,
)


def ensure_same_months(ols, wls):
    ols_months = pd.Index(ols.model.data.row_labels)
    wls_months = pd.Index(wls.model.data.row_labels)
    if not ols_months.equals(wls_months):
        raise ValueError("OLS and WLS must use identical months in identical order.")


def print_reference_model(model):
    print("\nReference full MLR (OLS)")
    print(f"N={int(model.nobs)}, R-squared={model.rsquared:.5f}")
    print(
        pd.DataFrame(
            {"OLS coefficient": model.params, "OLS std. error": model.bse}
        ).to_string(float_format=lambda value: f"{value:.5g}")
    )


def main():
    parser = argparse.ArgumentParser(
        description="Review full-MLR diagnostics before optionally fitting WLS."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="after reviewing diagnostics, fit the illustrative VIX-based WLS",
    )
    arguments = parser.parse_args()

    sample, _ = prepare_data()
    design = sm.add_constant(sample[MAIN_PREDICTORS], has_constant="add")
    ols = sm.OLS(sample[Y], design).fit()
    print_reference_model(ols)
    diagnose_mlr(ols)
    plot_mlr_residuals_vs_fitted(ols)
    plot_mlr_qq(ols)
    plot_mlr_residuals_over_time(sample, ols)

    if not arguments.run:
        print(
            "\nWLS not run. Review the diagnostics and plots above first; "
            "if volatility-related variance is defensible, run: python WLS.py --run"
        )
        return

    print(
        "\nOPTIONAL FEASIBLE WLS: log squared OLS residuals are regressed on "
        "monthly VIX with an intercept."
    )
    residual_squared = np.asarray(ols.resid) ** 2
    floor = np.finfo(float).eps * max(float(np.var(ols.resid)), 1.0)
    log_residual_squared = np.log(np.maximum(residual_squared, floor))
    variance_design = sm.add_constant(sample[["VIXCLS"]], has_constant="add")
    variance_model = sm.OLS(log_residual_squared, variance_design).fit()
    fitted_variance = np.exp(variance_model.fittedvalues)
    weights = 1 / fitted_variance
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("All WLS weights must be finite and positive.")

    # Use predicted conditional variance, not the reciprocal of each residual.
    wls = sm.WLS(sample[Y], design, weights=weights).fit()
    ensure_same_months(ols, wls)
    print(
        f"Fitted-variance model VIX slope={variance_model.params['VIXCLS']:.5g}, "
        f"p-value={variance_model.pvalues['VIXCLS']:.5g}; this is descriptive, "
        "not an automatic WLS decision rule."
    )
    print(
        f"Weight range: {weights.min():.5g} to {weights.max():.5g}; "
        f"least-weighted month={sample.index[int(np.argmin(weights))]}, "
        f"most-weighted month={sample.index[int(np.argmax(weights))]}."
    )
    print(
        "Lower weights go to months where the fitted variance model predicts "
        "larger residual variance. WLS targets nonconstant variance, not serial "
        "correlation. Do not compare OLS and WLS R-squared directly."
    )
    comparison = pd.DataFrame(
        {
            "OLS coefficient": ols.params,
            "OLS std. error": ols.bse,
            "WLS coefficient": wls.params,
            "WLS std. error": wls.bse,
        }
    )
    print("\nOLS and WLS comparison (same predictors and months):")
    print(comparison.to_string(float_format=lambda value: f"{value:.5g}"))
    plot_wls_weighted_residuals(wls, weights)


if __name__ == "__main__":
    main()
