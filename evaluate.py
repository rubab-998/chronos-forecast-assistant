"""Backtest Chronos-Bolt against a seasonal-naive baseline on every dataset in data/.

For each dataset we cut the series at several points in the past, forecast the
next `horizon` steps, and compare with what actually happened.

Usage:  python evaluate.py [--windows 3] [--model amazon/chronos-bolt-small]
Writes: results/backtest.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecaster import (
    DEFAULT_MODEL,
    PROJECT_DIR,
    forecast,
    infer_frequency,
    list_datasets,
    load_series,
    season_length,
    seasonal_naive,
)


def horizon_for(season: int) -> int:
    return {12: 12, 4: 4, 52: 13, 7: 28}.get(season, 12)


def mape(actual: np.ndarray, pred: np.ndarray) -> float:
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100)


def backtest(name: str, path: Path, windows: int, model: str) -> dict:
    series = load_series(path)
    season = season_length(infer_frequency(series.index))
    horizon = horizon_for(season)

    errs = {"chronos_mae": [], "naive_mae": [], "chronos_mape": [], "naive_mape": [], "coverage": []}
    for w in range(windows, 0, -1):
        cut = len(series) - w * horizon
        train, test = series.iloc[:cut], series.iloc[cut : cut + horizon].values

        fc = forecast(train, horizon, model).table
        naive = seasonal_naive(train, horizon, season)

        errs["chronos_mae"].append(np.mean(np.abs(test - fc["median"].values)))
        errs["naive_mae"].append(np.mean(np.abs(test - naive)))
        errs["chronos_mape"].append(mape(test, fc["median"].values))
        errs["naive_mape"].append(mape(test, naive))
        inside = (test >= fc["low"].values) & (test <= fc["high"].values)
        errs["coverage"].append(inside.mean() * 100)

    m = {k: float(np.mean(v)) for k, v in errs.items()}
    return {
        "dataset": name,
        "points": len(series),
        "horizon": horizon,
        "windows": windows,
        "Chronos MAE": round(m["chronos_mae"], 2),
        "Naive MAE": round(m["naive_mae"], 2),
        "MAE reduction %": round(100 * (1 - m["chronos_mae"] / m["naive_mae"]), 1),
        "Chronos MAPE %": round(m["chronos_mape"], 1),
        "Naive MAPE %": round(m["naive_mape"], 1),
        "80% interval coverage %": round(m["coverage"], 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows", type=int, default=3, help="number of backtest cut-off points")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    rows = []
    for name, path in list_datasets().items():
        print(f"Backtesting {name} ...", flush=True)
        rows.append(backtest(name, path, args.windows, args.model))

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False))

    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "backtest.md"
    out.write_text(
        f"# Backtest results\n\nModel: `{args.model}` vs seasonal-naive baseline, "
        f"{args.windows} rolling windows per dataset.\n\n"
        + table.to_markdown(index=False)
        + "\n"
    )
    print(f"\nSaved {out.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
