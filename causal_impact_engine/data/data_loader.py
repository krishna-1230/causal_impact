"""
Loading and validating a time series before it reaches a model.

Every problem raises DataError with a sentence the user can act on, so the app
never has to show a traceback for a bad file.
"""
from typing import List, Optional

import numpy as np
import pandas as pd

MIN_PRE_OBSERVATIONS = 28


class DataError(ValueError):
    """The input data or settings cannot support an analysis."""


def load_csv(source) -> pd.DataFrame:
    """Read a CSV path or file-like object."""
    try:
        data = pd.read_csv(source)
    except FileNotFoundError:
        raise DataError(f"File not found: {source}")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DataError(f"Could not read this as a CSV file: {error}")
    if data.empty:
        raise DataError("The file has a header but no rows.")
    return data


def prepare_series(
    data: pd.DataFrame,
    date_col: str,
    target_col: str,
    covariates: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Return the target and covariates indexed by date, sorted and checked.

    The models treat consecutive rows as one step apart, so gaps and duplicate
    dates are rejected rather than silently filled.
    """
    covariates = list(covariates or [])
    columns = [date_col, target_col] + covariates
    if len(set(columns)) != len(columns):
        raise DataError("The date, target and covariate columns must all be different.")
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise DataError(f"Column(s) not found in the data: {', '.join(map(str, missing))}")
    if len(data) == 0:
        raise DataError("The data has no rows.")

    # A numeric column would be read as nanoseconds since 1970.
    if pd.api.types.is_numeric_dtype(data[date_col]):
        raise DataError(f"Column '{date_col}' holds numbers, not dates. Use dates like 2024-03-31.")
    try:
        dates = pd.to_datetime(data[date_col], format="mixed" if data[date_col].dtype == object else None)
    except (ValueError, TypeError) as error:
        raise DataError(f"Column '{date_col}' has values that are not dates: {error}")
    if dates.isna().any():
        raise DataError(f"Column '{date_col}' has {int(dates.isna().sum())} empty date(s).")

    frame = data[[target_col] + covariates].copy()
    frame.index = pd.DatetimeIndex(dates, name="date")
    frame = frame.sort_index()

    duplicated = frame.index[frame.index.duplicated()]
    if len(duplicated):
        raise DataError(
            f"Dates must be unique; {duplicated[0].date()} appears more than once. "
            "Aggregate to one row per date first."
        )
    if len(frame) > 2:
        steps = frame.index.to_series().diff().dropna()
        usual = steps.mode().iloc[0]
        # Calendar months differ in length, so compare those by month number.
        if usual >= pd.Timedelta(days=28):
            months = frame.index.year * 12 + frame.index.month
            uneven = np.flatnonzero(np.diff(months) != np.diff(months).min())
        else:
            uneven = np.flatnonzero(steps.to_numpy() != usual.to_timedelta64())
        if len(uneven):
            before, after = frame.index[uneven[0]], frame.index[uneven[0] + 1]
            raise DataError(
                f"The dates are not evenly spaced: there is a gap between {before.date()} and "
                f"{after.date()}. Fill in the missing rows before running the analysis."
            )

    for column in frame.columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        bad = ~np.isfinite(numeric.to_numpy(dtype=float))
        if bad.any():
            raise DataError(
                f"Column '{column}' has {int(bad.sum())} missing or non-numeric value(s), "
                f"the first on {frame.index[bad][0].date()}."
            )
        frame[column] = numeric.astype(float)
    return frame


def seasonal_period(index: pd.DatetimeIndex) -> Optional[int]:
    """Weekly seasonality for daily data, none for anything coarser."""
    if len(index) > 1 and np.median(np.diff(index.values)) == np.timedelta64(1, "D"):
        return 7
    return None
