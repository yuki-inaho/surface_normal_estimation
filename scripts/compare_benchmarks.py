"""Compare p50 latency from two complete, same-machine scripts/benchmark.py runs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

Record = dict[str, Any]
RowKey = tuple[str, str, str, int]


def index_rows(report: Record) -> dict[RowKey, Record]:
    rows = {}
    for row in report["results"]:
        key = (row["size"], row["scene"], row["method"], row["threads"])
        if key in rows:
            raise ValueError(f"duplicate benchmark row {key}")
        if not math.isfinite(row["p50_ms"]) or row["p50_ms"] <= 0:
            raise ValueError(f"invalid p50_ms for {key}")
        rows[key] = row
    if not rows:
        raise ValueError("empty benchmark results")
    return rows


def check_limits(report: Record, label: str, failures: list[str]) -> dict[tuple, float | None]:
    limits = {}
    for check in report["checks"]:
        field = "comparison" if "comparison" in check else "method"
        key = (check["size"], check["scene"], field, check[field])
        if key in limits:
            raise ValueError(f"duplicate benchmark check {key}")
        limits[key] = check["limit_ms"] if field == "method" else None
        if check["passed"] is not True:
            failures.append(f"{label} failed benchmark check {key}")
    if not limits:
        raise ValueError("empty benchmark checks")
    return limits


def compare(before: Record, after: Record, max_regression_pct: float | None) -> int:
    if before["schema_version"] != 1 or after["schema_version"] != 1:
        raise ValueError("expected benchmark schema_version 1")
    for field in ("scope", "repeats", "warmups"):
        if before[field] != after[field]:
            raise ValueError(f"different {field}: {before[field]} vs {after[field]}")
    for field in before["environment"].keys() | after["environment"].keys():
        if before["environment"].get(field) != after["environment"].get(field):
            raise ValueError(f"different environment.{field}")

    left, right = index_rows(before), index_rows(after)
    if left.keys() != right.keys():
        raise ValueError(
            f"unmatched benchmark rows: only before {sorted(left.keys() - right.keys())}, "
            f"only after {sorted(right.keys() - left.keys())}"
        )

    failures: list[str] = []
    old_checks = check_limits(before, "before", failures)
    new_checks = check_limits(after, "after", failures)
    for key in sorted(old_checks.keys() | new_checks.keys()):
        if key not in old_checks or key not in new_checks or old_checks[key] != new_checks[key]:
            raise ValueError(f"different check or limit for {key}")

    lines = ["size\tscene\tmethod\tthreads\tbefore_ms\tafter_ms\tdelta_ms\tdelta_%"]
    for key in sorted(left):
        old, new = left[key], right[key]
        for field in ("shape_hw", "camera", "depth_sha256", "scene_parameters", "method_settings"):
            if old[field] != new[field]:
                raise ValueError(f"different {field} for {key}")
        if old["valid_pixels"] != new["valid_pixels"]:
            failures.append(
                f"valid_pixels changed for {key}: {old['valid_pixels']} → {new['valid_pixels']}"
            )
        delta = new["p50_ms"] - old["p50_ms"]
        percent = 100 * delta / old["p50_ms"]
        if max_regression_pct is not None and percent > max_regression_pct:
            failures.append(
                f"p50 regression for {key}: {percent:+.2f}% exceeds {max_regression_pct:g}%"
            )
        lines.append(
            "\t".join(map(str, key))
            + f"\t{old['p50_ms']:.3f}\t{new['p50_ms']:.3f}\t{delta:+.3f}\t{percent:+.2f}"
        )
    print(*lines, sep="\n")
    for failure in failures:
        print(failure, file=sys.stderr)
    return int(bool(failures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        help="fail when any p50 increases by more than this percent",
    )
    args = parser.parse_args()
    limit = args.max_regression_pct
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("--max-regression-pct must be finite and non-negative")
    try:
        before = json.loads(args.before.read_text(encoding="utf-8"))
        after = json.loads(args.after.read_text(encoding="utf-8"))
        return compare(before, after, limit)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
