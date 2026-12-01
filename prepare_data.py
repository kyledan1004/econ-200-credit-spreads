"""Shared monthly data preparation for the Track A models."""

from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
Y = "BAA10YM"
BASELINE_PREDICTOR = "GS10"
MAIN_PREDICTORS = ["GS10", "UNRATE", "CPI_YOY", "VIXCLS"]


def _read_monthly_series(filename, column, average_daily=False):
    path = DATA_DIR / filename
    data = pd.read_csv(path)
    if "observation_date" not in data or column not in data:
        raise ValueError(f"{path} must contain observation_date and {column}.")

    dates = pd.to_datetime(data["observation_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{path} contains an invalid observation_date.")
    values = pd.to_numeric(data[column], errors="coerce")
    months = dates.dt.to_period("M")

    if average_daily and (
        months.duplicated().any() or dates.dt.day.ne(1).any()
    ):
        # Aggregate available daily closes instead of picking an arbitrary day.
        return pd.Series(values.to_numpy(), index=months, name=column).groupby(level=0).mean()

    if months.duplicated().any():
        raise ValueError(f"{path} has multiple observations in a calendar month.")

    series = pd.Series(values.to_numpy(), index=months, name=column).sort_index()
    if not series.index.is_unique:
        raise ValueError(f"{path} must have one observation per calendar month.")
    return series


def prepare_data(include_stress=False):
    """Return the common main sample and, on request, a stress-complete sample."""
    baa = _read_monthly_series("BAA10YM.csv", Y)
    gs10 = _read_monthly_series("GS10.csv", "GS10")
    unemployment = _read_monthly_series("UNRATE.csv", "UNRATE")
    cpi = _read_monthly_series("CPIAUCSL.csv", "CPIAUCSL")
    vix = _read_monthly_series("VIXCLS.csv", "VIXCLS", average_daily=True)

    # Shift the CPI index by 12 calendar months so each value is compared with
    # the same calendar month in the prior year, even if a month is missing.
    prior_year_cpi = cpi.copy()
    prior_year_cpi.index = prior_year_cpi.index + 12
    inflation = 100 * (cpi / prior_year_cpi - 1)
    inflation.name = "CPI_YOY"

    panel = pd.concat([baa, gs10, unemployment, inflation, vix], axis=1).sort_index()
    if not panel.index.is_unique:
        raise ValueError("The aligned panel must contain one row per calendar month.")

    outcome_months = panel.loc[panel[Y].notna()]
    sample = outcome_months.dropna(subset=[Y] + MAIN_PREDICTORS).copy()
    if sample.empty:
        raise ValueError("No complete observations are available for the main models.")
    print("\nCOMMON MAIN-MODEL SAMPLE")
    print(
        f"Months: {sample.index[0]} through {sample.index[-1]} "
        f"(N={len(sample)}); excluded BAA10YM months="
        f"{len(outcome_months) - len(sample)}"
    )
    missing = outcome_months[[Y] + MAIN_PREDICTORS].isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print("Missing counts in BAA10YM months (overlap possible):")
        print(missing.to_string())
    print(
        "VIXCLS is supplied monthly, but its CSV has no aggregation metadata; "
        "confirm the values are monthly averages."
    )

    if not include_stress:
        return sample, None

    stress = _read_monthly_series("STLFSI4.csv", "STLFSI4")
    sensitivity_panel = panel.join(stress).sort_index()
    sensitivity_sample = sensitivity_panel.loc[
        sensitivity_panel[Y].notna()
    ].dropna(subset=[Y] + MAIN_PREDICTORS + ["STLFSI4"]).copy()
    if sensitivity_sample.empty:
        raise ValueError("No complete observations are available for STLFSI4 sensitivity.")
    print(
        "STLFSI4 sensitivity sample: "
        f"{sensitivity_sample.index[0]} through {sensitivity_sample.index[-1]} "
        f"(N={len(sensitivity_sample)})"
    )
    return sample, sensitivity_sample
