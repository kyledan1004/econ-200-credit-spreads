"""Simple linear regression for the Baa corporate credit spread."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from prepare_data import BASELINE_PREDICTOR, Y, prepare_data
from track_a import plot_slr_residuals_vs_fitted, plot_slr_scatter


def anova_table(sample, model):
    observed = sample[Y]
    regression_ss = np.sum((model.fittedvalues - observed.mean()) ** 2)
    residual_ss = np.sum(model.resid**2)
    residual_df = int(model.df_resid)
    regression_df = int(model.df_model)
    residual_ms = residual_ss / residual_df
    return pd.DataFrame(
        [
            {
                "Source": "Regression",
                "df": regression_df,
                "Sum of squares": regression_ss,
                "Mean square": regression_ss / regression_df,
                "F": model.fvalue,
                "Pr(>F)": model.f_pvalue,
            },
            {
                "Source": "Residual",
                "df": residual_df,
                "Sum of squares": residual_ss,
                "Mean square": residual_ms,
                "F": np.nan,
                "Pr(>F)": np.nan,
            },
            {
                "Source": "Total",
                "df": int(model.nobs) - 1,
                "Sum of squares": regression_ss + residual_ss,
                "Mean square": np.nan,
                "F": np.nan,
                "Pr(>F)": np.nan,
            },
        ]
    ).set_index("Source")


def main():
    # Use the same complete-case months as the full MLR and WLS comparisons.
    sample, _ = prepare_data()
    design = sm.add_constant(sample[[BASELINE_PREDICTOR]], has_constant="add")
    model = sm.OLS(sample[Y], design).fit()

    intercept = model.params["const"]
    slope = model.params[BASELINE_PREDICTOR]
    print("\nSLR: OLS with an intercept")
    print(f"{Y} = {intercept:.5g} + ({slope:.5g} * {BASELINE_PREDICTOR})")
    print("The slope is an association, not a causal effect.")
    if BASELINE_PREDICTOR == "GS10":
        print("GS10 also enters the definition of BAA10YM as the subtracted Treasury yield.")

    confidence = model.conf_int()
    coefficient_results = pd.DataFrame(
        {
            "Coefficient": model.params,
            "Std. error": model.bse,
            "t": model.tvalues,
            "p-value": model.pvalues,
            "95% CI lower": confidence.iloc[:, 0],
            "95% CI upper": confidence.iloc[:, 1],
        }
    )
    print("\nCoefficient statistics:")
    print(coefficient_results.to_string(float_format=lambda value: f"{value:.5g}"))
    print(
        f"\nN={int(model.nobs)}, R-squared={model.rsquared:.5f}, "
        f"adjusted R-squared={model.rsquared_adj:.5f}, "
        f"F({int(model.df_model)}, {int(model.df_resid)})={model.fvalue:.5g}, "
        f"p-value={model.f_pvalue:.5g}"
    )
    print("\nANOVA:")
    print(anova_table(sample, model).to_string(float_format=lambda value: f"{value:.5g}"))

    change = slope
    predictor_unit = (
        "one-percentage-point increase"
        if BASELINE_PREDICTOR == "GS10"
        else "one-index-point increase"
    )
    print(
        f"\nA {predictor_unit} in {BASELINE_PREDICTOR} is associated with "
        f"{change:.5g} percentage points ({100 * change:.5g} basis points) "
        "in the Baa spread."
    )
    plot_slr_scatter(sample, model)
    plot_slr_residuals_vs_fitted(model)


if __name__ == "__main__":
    main()
