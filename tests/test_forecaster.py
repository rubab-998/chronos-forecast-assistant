import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import forecaster
from assistant import ForecastAssistant


@pytest.fixture
def monthly_csv(tmp_path):
    dates = pd.date_range("2020-01-01", periods=36, freq="MS")
    values = 100 + 10 * np.sin(np.arange(36) * 2 * np.pi / 12) + np.arange(36)
    path = tmp_path / "sales.csv"
    pd.DataFrame({"Month": dates.strftime("%Y-%m"), "Sales": values}).to_csv(path, index=False)
    return path


def test_load_series_parses_dates_and_values(monthly_csv):
    s = forecaster.load_series(monthly_csv)
    assert len(s) == 36
    assert isinstance(s.index, pd.DatetimeIndex)
    assert s.name == "Sales"


def test_infer_frequency_monthly_and_season(monthly_csv):
    s = forecaster.load_series(monthly_csv)
    offset = forecaster.infer_frequency(s.index)
    assert forecaster.season_length(offset) == 12


def test_seasonal_naive_repeats_last_season():
    s = pd.Series(np.arange(24, dtype=float))
    pred = forecaster.seasonal_naive(s, horizon=14, season=12)
    assert list(pred[:12]) == list(range(12, 24))
    assert list(pred[12:]) == [12, 13]


def test_forecast_shape_and_ordering(monthly_csv):
    s = forecaster.load_series(monthly_csv)
    fc = forecaster.forecast(s, horizon=6)
    assert len(fc.table) == 6
    assert fc.table.index[0] > s.index[-1]
    assert (fc.table["low"] <= fc.table["median"]).all()
    assert (fc.table["median"] <= fc.table["high"]).all()
    assert len(fc.summary()["forecast"]) == 6


def test_tool_errors_are_returned_not_raised(monthly_csv):
    a = ForecastAssistant(client=SimpleNamespace(), model="x", datasets={"sales": monthly_csv})
    out = json.loads(a._run_tool("forecast", '{"name": "missing", "horizon": 3}'))
    assert "error" in out
