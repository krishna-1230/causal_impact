import io

import numpy as np
import pandas as pd
import pytest

from causal_impact_engine.data.data_loader import DataError, load_csv, prepare_series, seasonal_period
from causal_impact_engine.models.model_factory import ModelFactory
from helpers import arguments, campaign


def prepare(data):
    return prepare_series(data, "date", "y", ["x"])


def test_sorts_and_indexes_by_date():
    shuffled = campaign().sample(frac=1, random_state=1)
    assert prepare(shuffled).index.is_monotonic_increasing


def test_accepts_monthly_data_despite_uneven_month_lengths():
    data = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=40, freq="MS"), "y": np.arange(40.0)})
    assert seasonal_period(prepare_series(data, "date", "y").index) is None


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(index=10), "gap"),
    (lambda d: pd.concat([d, d.iloc[[5]]]), "more than once"),
    (lambda d: d.assign(date="soon"), "not dates"),
    (lambda d: d.assign(date=range(len(d))), "numbers, not dates"),
    (lambda d: d.assign(y=d["y"].where(d.index != 3)), "missing or non-numeric"),
    (lambda d: d.assign(x="high"), "missing or non-numeric"),
    (lambda d: d.drop(columns="y"), "not found"),
    (lambda d: d.iloc[0:0], "no rows"),
])
def test_bad_data_gets_a_readable_error(change, message):
    with pytest.raises(DataError, match=message):
        prepare(change(campaign()))


@pytest.mark.parametrize("content", [b"", b"date,y\n", b"\xff\xfe\x00bad\x00"])
def test_unreadable_csv(content):
    with pytest.raises(DataError):
        load_csv(io.BytesIO(content))


def test_too_short_pre_period():
    data = campaign()
    dates = data["date"]
    with pytest.raises(DataError, match="at least 28"):
        ModelFactory.create_model("structural", **arguments(data, pre_period=[dates.iloc[70], dates.iloc[89]]))


@pytest.mark.parametrize("periods, message", [
    ((["2024-01-01", "2024-04-01"], ["2024-03-01", "2024-04-20"]), "before the campaign"),
    ((["2023-01-01", "2024-03-30"], ["2024-03-31", "2024-04-20"]), "outside the data"),
    ((["2024-01-01"], ["2024-03-31", "2024-04-20"]), "two dates"),
])
def test_bad_periods(periods, message):
    with pytest.raises(DataError, match=message):
        ModelFactory.create_model(
            "structural", **arguments(campaign(), pre_period=periods[0], post_period=periods[1])
        )


def test_constant_covariate_is_rejected():
    with pytest.raises(DataError, match="constant"):
        ModelFactory.create_model("structural", **arguments(campaign().assign(x=1.0)))
