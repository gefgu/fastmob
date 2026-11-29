"""Benchmark stable RECAST persistence builds on a seeded YJMob user sample."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stays", type=Path, help="YJMob merged staypoints parquet")
    parser.add_argument("extension", type=Path, help="built FastMob shared library")
    parser.add_argument("--users", type=int, default=10_000)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("_core", args.extension.resolve())
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load {args.extension}")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    stays = pl.scan_parquet(args.stays)
    users = stays.select("uid").unique().sort("uid").collect().get_column("uid").to_numpy()
    sample = np.sort(np.random.default_rng(42).choice(users, size=args.users, replace=False))
    selected = (
        stays.filter(pl.col("uid").is_in(pl.lit(pl.Series(sample)).implode()))
        .select(
            "uid",
            "location_id",
            pl.col("started_at").dt.epoch("ms"),
            pl.col("finished_at").dt.epoch("ms"),
        )
        .collect()
    )
    dense_users = np.searchsorted(sample, selected.get_column("uid").to_numpy()).astype(np.uint32)
    arrays = [pa.array(dense_users), *(selected.get_column(name).to_arrow() for name in selected.columns[1:])]
    del selected, dense_users

    start = time.perf_counter()
    result = core.recast_classify(len(sample), *arrays, 30 * 60_000, 1e-3, 5, 42)
    seconds = time.perf_counter() - start
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = hashlib.sha256()
    for column in result[:5]:
        digest.update(pa.array(column).to_numpy())
    print(
        json.dumps(
            {
                "users": len(sample),
                "input_stays": len(arrays[0]),
                "days": result[7],
                "edges": len(result[0]),
                "seconds": seconds,
                "peak_rss_kib": peak_rss_kib,
                "thresholds": result[5:7],
                "output_sha256": digest.hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
