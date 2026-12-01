"""Plotting and regression diagnostics for ECON 200 Track A."""

from pathlib import Path

import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson


PLOT_DIR = Path(__file__).resolve().parent / "plots"


def _save_figure(figure, filename):
    PLOT_DIR.mkdir(exist_ok=True)
    path = PLOT_DIR / filename
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"Plot saved: {path}")


def plot_slr_scatter(sample, model):
    """Plot observed Baa spreads and the fitted SLR line."""
    predictor = "GS10"
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(sample[predictor], sample["BAA10YM"], alpha=0.8)
    x_values = [
        sample[predictor].min(),
        sample[predictor].max(),
    ]
    y_values = [
        model.params["const"] + model.params[predictor] * x_value
        for x_value in x_values
    ]
    axis.plot(
        x_values,
        y_values,
        color="tab:red",
        label="Fitted OLS line",
    )
    axis.set(
        title="SLR: BAA10YM vs. GS10",
        xlabel="GS10 (percent)",
        ylabel="BAA10YM (percentage points)",
    )
    axis.legend()
    _save_figure(figure, "slr_scatter_fitted.png")


def plot_slr_residuals_vs_fitted(model):
    """Plot SLR residuals against fitted values."""
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(model.fittedvalues, model.resid, alpha=0.8)
    axis.axhline(0, color="tab:red", linestyle="--")
    axis.set(
        title="SLR: residuals versus fitted values",
        xlabel="Fitted Baa spread (percentage points)",
        ylabel="Residual (percentage points)",
    )
    _save_figure(figure, "slr_residuals_fitted.png")


def plot_mlr_residuals_vs_fitted(model):
    """Plot full-MLR residuals against fitted values."""
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(model.fittedvalues, model.resid, alpha=0.8)
    axis.axhline(0, color="tab:red", linestyle="--")
    axis.set(
        title="Full MLR: residuals versus fitted values",
        xlabel="Fitted Baa spread (percentage points)",
        ylabel="Residual (percentage points)",
    )
    _save_figure(figure, "full_mlr_residuals_fitted.png")


def plot_mlr_qq(model):
    """Plot a normal Q-Q plot of full-MLR residuals."""
    figure, axis = plt.subplots(figsize=(7, 5))
    sm.qqplot(model.resid, line="45", ax=axis, fit=True)
    axis.set_title("Full MLR: normal Q-Q plot")
    axis.set_xlabel("Theoretical normal quantiles")
    axis.set_ylabel("Ordered residuals")
    _save_figure(figure, "full_mlr_qq.png")


def plot_mlr_residuals_over_time(sample, model):
    """Plot full-MLR residuals in chronological order."""
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.plot(sample.index.to_timestamp(), model.resid, marker="o", linewidth=1)
    axis.axhline(0, color="tab:red", linestyle="--")
    axis.set(
        title="Full MLR: residuals in chronological order",
        xlabel="Month",
        ylabel="Residual (percentage points)",
    )
    _save_figure(figure, "full_mlr_residuals_time.png")


def plot_wls_weighted_residuals(model, weights):
    """Plot WLS residuals scaled by the square root of their weights."""
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(model.fittedvalues, model.resid * weights**0.5, alpha=0.8)
    axis.axhline(0, color="tab:red", linestyle="--")
    axis.set(
        title="Optional WLS: weighted residuals versus fitted values",
        xlabel="Fitted Baa spread (percentage points)",
        ylabel="Weighted residual (residual * square root of weight)",
    )
    _save_figure(figure, "wls_weighted_residuals_fitted.png")


def diagnose_mlr(model):
    """Print Breusch-Pagan and Durbin-Watson diagnostics for a fitted MLR."""
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(
        model.resid, model.model.exog
    )
    dw = durbin_watson(model.resid)
    print(
        f"Breusch-Pagan LM={bp_lm:.5g}, p-value={bp_lm_p:.5g}; "
        f"F={bp_f:.5g}, p-value={bp_f_p:.5g}"
    )
    print(f"Durbin-Watson={dw:.5g} (first-order serial-correlation diagnostic).")
    return {
        "bp_lm": bp_lm,
        "bp_lm_p": bp_lm_p,
        "bp_f": bp_f,
        "bp_f_p": bp_f_p,
        "durbin_watson": dw,
    }
