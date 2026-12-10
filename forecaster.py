"""Time-series loading and probabilistic forecasting with Amazon Chronos-Bolt."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
# Keep downloaded model weights inside the project unless the user says otherwise.
os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".hf-cache"))

DEFAULT_MODEL = os.getenv("CHRONOS_MODEL", "amazon/chronos-bolt-small")
QUANTILES = [0.1, 0.5, 0.9]


def load_series(csv_path: str | Path) -> pd.Series:
    """Load a two-column CSV (date, value) into a date-indexed float Series."""
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError("CSV needs at least two columns: a date column and a value column")
    date_col, value_col = df.columns[0], df.columns[1]
    series = pd.Series(
        pd.to_numeric(df[value_col], errors="coerce").values,
        index=pd.to_datetime(df[date_col]),
        name=str(value_col),
    ).sort_index()
    series.index.name = str(date_col)
    series = series.dropna()
    if len(series) < 10:
        raise ValueError("Need at least 10 observations to forecast")
    return series


def list_datasets() -> dict[str, Path]:
    return {p.stem: p for p in sorted(DATA_DIR.glob("*.csv"))}


def infer_frequency(index: pd.DatetimeIndex) -> pd.DateOffset:
    """Best-effort frequency detection that tolerates a few missing dates."""
    freq = pd.infer_freq(index[-50:]) if len(index) >= 3 else None
    if freq:
        return pd.tseries.frequencies.to_offset(freq)
    median_days = float(np.median(np.diff(index.values).astype("timedelta64[D]").astype(float)))
    if 27 <= median_days <= 32:
        return pd.offsets.MonthBegin()
    if 6 <= median_days <= 8:
        return pd.offsets.Week()
    if 85 <= median_days <= 95:
        return pd.offsets.QuarterBegin()
    if 360 <= median_days <= 370:
        return pd.offsets.YearBegin()
    return pd.offsets.Day(max(1, round(median_days)))


def season_length(offset: pd.DateOffset) -> int:
    """Typical seasonal period for a frequency (used by the naive baseline)."""
    name = offset.name if hasattr(offset, "name") else ""
    if name.startswith(("M", "MS", "ME")):
        return 12
    if name.startswith("W"):
        return 52
    if name.startswith("Q"):
        return 4
    if name.startswith("D"):
        return 7
    return 1


@lru_cache(maxsize=2)
def _load_pipeline(model_name: str):
    import torch
    from chronos import BaseChronosPipeline

    return BaseChronosPipeline.from_pretrained(
        model_name, device_map="cpu", torch_dtype=torch.float32
    )


@dataclass
class Forecast:
    history: pd.Series
    table: pd.DataFrame  # index = future dates, columns = low / median / high
    model: str

    def summary(self) -> dict:
        """Compact, JSON-friendly description for the LLM to explain."""
        h, t = self.history, self.table
        recent = h.iloc[-len(t):]
        return {
            "model": self.model,
            "history_points": int(len(h)),
            "history_range": [str(h.index[0].date()), str(h.index[-1].date())],
            "last_observed": {"date": str(h.index[-1].date()), "value": round(float(h.iloc[-1]), 2)},
            "recent_period_mean": round(float(recent.mean()), 2),
            "forecast_period_mean": round(float(t["median"].mean()), 2),
            "change_vs_recent_period_pct": round(
                100 * (t["median"].mean() / recent.mean() - 1), 1
            ),
            "interval": "80% (10th to 90th percentile)",
            "forecast": [
                {
                    "date": str(d.date()),
                    "low": round(float(r["low"]), 2),
                    "median": round(float(r["median"]), 2),
                    "high": round(float(r["high"]), 2),
                }
                for d, r in t.iterrows()
            ],
        }


def forecast(series: pd.Series, horizon: int, model_name: str = DEFAULT_MODEL) -> Forecast:
    """Forecast `horizon` steps ahead with an 80% prediction interval."""
    import torch

    if not 1 <= horizon <= 64:
        raise ValueError("horizon must be between 1 and 64 steps")
    pipeline = _load_pipeline(model_name)
    quantiles, _ = pipeline.predict_quantiles(
        inputs=torch.tensor(series.values, dtype=torch.float32),
        prediction_length=horizon,
        quantile_levels=QUANTILES,
    )
    q = quantiles[0].numpy()  # shape (horizon, 3)
    offset = infer_frequency(series.index)
    future_index = pd.date_range(series.index[-1] + offset, periods=horizon, freq=offset)
    table = pd.DataFrame(
        {"low": q[:, 0], "median": q[:, 1], "high": q[:, 2]}, index=future_index
    )
    return Forecast(history=series, table=table, model=model_name)


def seasonal_naive(series: pd.Series, horizon: int, season: int) -> np.ndarray:
    """Baseline: repeat the last observed season."""
    season = max(1, min(season, len(series)))
    last = series.values[-season:]
    return np.array([last[i % season] for i in range(horizon)], dtype=float)
