"""Synthetic series with a known answer."""
import numpy as np
import pandas as pd

PRE, POST = 90, 30


def campaign(effect=0.0, seed=0):
    """Daily synthetic series; `effect` is added to each of the last POST days."""
    rng = np.random.default_rng(seed)
    n = PRE + POST
    x = rng.normal(0, 1, n)
    weekly = np.array([-4, -2, 0, 1, 3, 6, -4])[np.arange(n) % 7]
    y = 100 + 3 * x + weekly + rng.normal(0, 2, n)
    y[PRE:] += effect
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n), "y": y, "x": x})


def arguments(data, **overrides):
    dates = data["date"]
    kwargs = dict(
        data=data, date_col="date", target_col="y", covariates=["x"],
        pre_period=[dates.iloc[0], dates.iloc[PRE - 1]],
        post_period=[dates.iloc[PRE], dates.iloc[-1]],
    )
    kwargs.update(overrides)
    return kwargs
