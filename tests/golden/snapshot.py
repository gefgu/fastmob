"""Golden-output harness for the cleanup refactor.

1. Builds four deterministic fixtures: presorted, shuffled, NaN/null rows, polars input.
2. Calls every public measure in ``fastmob.measures.individual`` with default arguments.
3. Serialises each result (or the exception type) to JSON and compares to ``golden.json``.

Usage
-----
``python -m tests.golden.snapshot --update``  rewrite ``golden.json`` (run on the clean baseline)
``python -m tests.golden.snapshot --check``   exit 1 when any output differs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fastmob.measures.individual as individual

GOLDEN = Path(__file__).with_name("golden.json")


def _fixture(kind: str) -> pd.DataFrame:
    """Return a deterministic trajectory frame: 12 users with 5 to 60 points each."""
    rng = np.random.default_rng(7)
    frames = []
    for uid in range(12):
        n = 5 + uid * 5
        times = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(n) * 37, unit="min")
        frames.append(
            pd.DataFrame(
                {
                    "uid": f"u{uid:02d}",
                    "datetime": times,
                    "lat": 40 + np.round(rng.normal(0, 0.05, n).cumsum(), 6),
                    "lng": -3 + np.round(rng.normal(0, 0.05, n).cumsum(), 6),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    if kind == "shuffled":
        df = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
    elif kind == "nan":
        df.loc[[3, 17, 40, 90], "lat"] = np.nan
        df.loc[[8, 60], "lng"] = np.nan
    return df


def _plain(value):
    """Convert any result to JSON-safe plain Python, rounding floats."""
    if hasattr(value, "to_pandas"):
        value = value.to_pandas()
    if hasattr(value, "to_pylist"):
        return _plain(value.to_pylist())
    if isinstance(value, pd.DataFrame):
        return {"columns": list(map(str, value.columns)), "rows": _plain(value.to_numpy().tolist())}
    if isinstance(value, pd.Series):
        return _plain(value.tolist())
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return "nan" if math.isnan(value) else round(float(value), 6)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (int, bool, str)) or value is None:
        return value
    return repr(type(value).__name__)


def build_snapshot() -> dict:
    """Run every individual measure on every fixture and return the plain results."""
    out: dict[str, dict] = {}
    kinds = ["presorted", "shuffled", "nan", "polars"]
    for kind in kinds:
        df = _fixture("presorted" if kind == "polars" else kind)
        if kind == "polars":
            import polars as pl

            df = pl.from_pandas(df)
        for name in sorted(individual.__all__):
            fn = getattr(individual, name)
            key = f"{kind}/{name}"
            try:
                out[key] = {"ok": _plain(fn(df))}
            except Exception as exc:  # noqa: BLE001 - recording failures is the point
                out[key] = {"error": type(exc).__name__}
    return out


def main() -> int:
    """Entry point for ``--update`` and ``--check``."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--update", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    current = json.loads(json.dumps(build_snapshot()))
    if args.update:
        GOLDEN.write_text(json.dumps(current, indent=1, sort_keys=True))
        ok = sum("ok" in v for v in current.values())
        print(f"wrote {len(current)} entries ({ok} ok, {len(current) - ok} errors) -> {GOLDEN}")
        return 0
    golden = json.loads(GOLDEN.read_text())
    diffs = [k for k in sorted(set(golden) | set(current)) if golden.get(k) != current.get(k)]
    for key in diffs:
        print("DIFF", key)
    print(f"{len(diffs)} differing entries out of {len(current)}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
