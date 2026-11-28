#!/usr/bin/env python3
"""Aggregates `TRIAL key=value ...` lines from repeated benchmark runs.

    python3 scripts/trials.py bench-results/trials/quantization-s*.txt

Lines with the same non-metric fields (section, codec, k, ef, ...) are one
configuration; each file is one trial. Prints, per configuration and metric,
the mean, the sample standard deviation and a 95% confidence interval for
the mean (Student's t, n - 1 degrees of freedom), as `mean ± half-width`.
Standard library only.
"""

import math
import sys
from collections import defaultdict

METRICS = {
    "recall",
    "p50_us",
    "p99_us",
    "mean_us",
    "time_s",
    "reads",
    "rss_mb",
    "accounted_mb",
    "user_recall10_ef64",
    "new_recall10_ef32",
    "new_recall10_ef64",
    "new_recall_k_efk",
    "drift_ratio",
    "retrain_s",
    # loadgen, insert-bench, wal-bench, and the serving and snapshot parts
    # of scripts/bench-trials.sh
    "p999_us",
    "server_p99_us",
    "rps",
    "ok_s",
    "timeouts",
    "late_s",
    "reads_per_req",
    "items_s",
    "calls_s",
    "rejected",
    "merges",
    "merge_s",
    "max_unmerged",
    "retrieve_p50_us",
    "retrieve_p99_us",
    "total_p50_us",
    "total_p99_us",
    "call_p50_us",
    "call_p99_us",
    "new_recall",
    "fsyncs",
    "rss_after_mb",
    "footprint_mb",
    "bytes_mb",
    "seconds",
    "load_s",
    "build_s",
}

# Two-sided 97.5% quantiles of Student's t for 1..30 degrees of freedom.
T975 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]


def t975(df: int) -> float:
    return T975[df - 1] if df <= len(T975) else 1.96


def summarize(xs: list[float]) -> tuple[float, float, float]:
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return mean, float("nan"), float("nan")
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    return mean, sd, t975(n - 1) * sd / math.sqrt(n)


def main(paths: list[str]) -> None:
    groups: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    order: list[tuple] = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.startswith("TRIAL "):
                    continue
                fields = dict(kv.split("=", 1) for kv in line.split()[1:])
                key = tuple((k, v) for k, v in fields.items() if k not in METRICS)
                if key not in groups:
                    order.append(key)
                for k, v in fields.items():
                    if k in METRICS:
                        groups[key][k].append(float(v))
    for key in order:
        label = " ".join(f"{k}={v}" for k, v in key)
        parts = []
        for metric, xs in groups[key].items():
            mean, sd, half = summarize(xs)
            digits = 4 if "recall" in metric else 2
            parts.append(
                f"{metric} {mean:.{digits}f} ± {half:.{digits}f} (sd {sd:.{digits}f}, n {len(xs)})"
            )
        print(f"{label}: " + "; ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1:])
