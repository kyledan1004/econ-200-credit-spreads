"""Full multiple regression and adjusted-R-squared forward selection."""

import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm

from prepare_data import BASELINE_PREDICTOR, MAIN_PREDICTORS, Y, prepare_data
from track_a import (
    diagnose_mlr,
    plot_mlr_qq,
    plot_mlr_residuals_over_time,
    plot_mlr_residuals_vs_fitted,
)


SELECTION_TOLERANCE = 1e-12


def report_model(label, sample, model):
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
    print(f"\n{label}")
    print("Slope coefficients are conditional associations, not causal effects.")
    print(coefficient_results.to_string(float_format=lambda value: f"{value:.5g}"))
    print(
        f"N={int(model.nobs)}, R-squared={model.rsquared:.5f}, "
        f"adjusted R-squared={model.rsquared_adj:.5f}, "
        f"F({int(model.df_model)}, {int(model.df_resid)})={model.fvalue:.5g}, "
        f"p-value={model.f_pvalue:.5g}"
    )
    print("ANOVA:")
    print(anova_table(sample, model).to_string(float_format=lambda value: f"{value:.5g}"))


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


def forward_selection(sample):
    """Keep GS10 and greedily add the best improving adjusted-R-squared term."""
    selected = [BASELINE_PREDICTOR]
    remaining = [name for name in MAIN_PREDICTORS if name != BASELINE_PREDICTOR]
    current = sm.OLS(
        sample[Y],
        sm.add_constant(sample[selected], has_constant="add"),
    ).fit()
    round_number = 1

    while remaining:
        trials = []
        for candidate in remaining:
            trial_predictors = selected + [candidate]
            trial = sm.OLS(
                sample[Y],
                sm.add_constant(sample[trial_predictors], has_constant="add"),
            ).fit()
            trials.append(
                (
                    candidate,
                    trial,
                    trial.rsquared_adj - current.rsquared_adj,
                )
            )

        print(f"\nForward-selection round {round_number}; current: {selected}")
        print(
            pd.DataFrame(
                [
                    {
                        "Candidate": candidate,
                        "R-squared": trial.rsquared,
                        "Adjusted R-squared": trial.rsquared_adj,
                        "Change in adjusted R-squared": improvement,
                    }
                    for candidate, trial, improvement in trials
                ]
            ).to_string(index=False, float_format=lambda value: f"{value:.6g}")
        )

        best_improvement = max(improvement for _, _, improvement in trials)
        if best_improvement <= SELECTION_TOLERANCE:
            print("Stopping: no candidate improves adjusted R-squared.")
            break
        # Candidate order in MAIN_PREDICTORS resolves near-equal improvements.
        chosen = next(
            trial for trial in trials
            if best_improvement - trial[2] <= SELECTION_TOLERANCE
        )
        selected.append(chosen[0])
        current = chosen[1]
        remaining.remove(chosen[0])
        if BASELINE_PREDICTOR not in current.model.exog_names:
            raise ValueError("GS10 must remain in every forward-selection model.")
        round_number += 1

    print(f"\nSelected predictors, in order: {selected}")
    print("Selection is exploratory; selected-model p-values ignore selection.")
    return selected


def ensure_same_months(*models):
    reference = pd.Index(models[0].model.data.row_labels)
    for model in models[1:]:
        if not reference.equals(pd.Index(model.model.data.row_labels)):
            raise ValueError("Compared models must use identical months in identical order.")


def run_stress_sensitivity(sensitivity_sample):
    """Compare the full main model and STLFSI4 extension on identical months."""
    comparison = sm.OLS(
        sensitivity_sample[Y],
        sm.add_constant(sensitivity_sample[MAIN_PREDICTORS], has_constant="add"),
    ).fit()
    sensitivity_predictors = MAIN_PREDICTORS + ["STLFSI4"]
    sensitivity = sm.OLS(
        sensitivity_sample[Y],
        sm.add_constant(
            sensitivity_sample[sensitivity_predictors], has_constant="add"
        ),
    ).fit()
    ensure_same_months(comparison, sensitivity)
    print("\nSTLFSI4 SENSITIVITY ONLY")
    print(
        "STLFSI4 incorporates information from the Baa spread and VIX, "
        "so it is not included in the main specification."
    )
    print(
        f"Comparison sample: {sensitivity_sample.index[0]} through "
        f"{sensitivity_sample.index[-1]} (N={len(sensitivity_sample)})"
    )
    report_model("Full main MLR on sensitivity months", sensitivity_sample, comparison)
    report_model("Sensitivity MLR: main predictors plus STLFSI4",
                 sensitivity_sample, sensitivity)
    statistic, p_value, degrees_freedom = sensitivity.compare_f_test(comparison)
    print(
        f"Classical OLS nested test for adding STLFSI4: "
        f"F({int(degrees_freedom)}, {int(sensitivity.df_resid)})="
        f"{statistic:.5g}, p-value={p_value:.5g}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fit the Track A full MLR and run adjusted-R-squared selection."
    )
    parser.add_argument(
        "--stress-sensitivity",
        action="store_true",
        help="also load STLFSI4 and fit the separate sensitivity model",
    )
    arguments = parser.parse_args()

    # This one complete-case sample is used for SLR, full MLR, and every trial.
    sample, sensitivity_sample = prepare_data(
        include_stress=arguments.stress_sensitivity
    )
    slr = sm.OLS(
        sample[Y],
        sm.add_constant(sample[[BASELINE_PREDICTOR]], has_constant="add"),
    ).fit()
    full = sm.OLS(
        sample[Y],
        sm.add_constant(sample[MAIN_PREDICTORS], has_constant="add"),
    ).fit()
    ensure_same_months(slr, full)
    report_model("FULL MLR", sample, full)
    print(
        f"\nGS10 slope comparison: SLR={slr.params[BASELINE_PREDICTOR]:.5g}, "
        f"full MLR={full.params[BASELINE_PREDICTOR]:.5g}"
    )
    statistic, p_value, degrees_freedom = full.compare_f_test(slr)
    print(
        f"Classical OLS nested F-test (added controls jointly zero): "
        f"F({int(degrees_freedom)}, {int(full.df_resid)})="
        f"{statistic:.5g}, p-value={p_value:.5g}"
    )

    selected_predictors = forward_selection(sample)
    selected = sm.OLS(
        sample[Y],
        sm.add_constant(sample[selected_predictors], has_constant="add"),
    ).fit()
    ensure_same_months(slr, full, selected)
    report_model("FORWARD-SELECTED MLR", sample, selected)
    comparison = pd.DataFrame(
        {
            "N": [int(slr.nobs), int(full.nobs), int(selected.nobs)],
            "R-squared": [slr.rsquared, full.rsquared, selected.rsquared],
            "Adjusted R-squared": [
                slr.rsquared_adj,
                full.rsquared_adj,
                selected.rsquared_adj,
            ],
        },
        index=["SLR", "Full MLR", "Selected MLR"],
    )
    print("\nModel comparison (same months):")
    print(comparison.to_string(float_format=lambda value: f"{value:.5g}"))

    diagnose_mlr(full)
    plot_mlr_residuals_vs_fitted(full)
    plot_mlr_qq(full)
    plot_mlr_residuals_over_time(sample, full)
    if sensitivity_sample is not None:
        run_stress_sensitivity(sensitivity_sample)


if __name__ == "__main__":
    main()
