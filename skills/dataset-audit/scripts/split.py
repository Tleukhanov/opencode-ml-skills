#!/usr/bin/env python3
"""Create a split that does not leak, and prove it.

Strategies
  random      plain shuffle
  stratified  preserves the target rate in every split (needs --target)
  group       all rows of an entity stay in one split (needs --group)
  time        train on the past, test on the future (needs --time)

Every run verifies itself: row conservation, duplicate rows across splits,
target-rate drift, group overlap and time ordering. Failures make the command
exit non-zero, so it can run in CI.

Examples
    python split.py --input examples/train.csv --target churn \
        --strategy group --group customer_id --out examples/split
    python split.py --input data.csv --target label --time event_date \
        --strategy time --test-size 0.2 --val-size 0.1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    exact_duplicate_keys,
    load_table,
    parse_datetime,
    parse_number,
    safe_div,
    save_table,
)


def split_random(rows: list[dict], test_size: float, val_size: float,
                 rng: random.Random) -> dict[str, list[dict]]:
    order = list(range(len(rows)))
    rng.shuffle(order)
    n_test = int(round(len(rows) * test_size))
    n_val = int(round(len(rows) * val_size))
    return {
        "test": [rows[i] for i in order[:n_test]],
        "val": [rows[i] for i in order[n_test:n_test + n_val]],
        "train": [rows[i] for i in order[n_test + n_val:]],
    }


def split_stratified(rows: list[dict], target: str, test_size: float,
                     val_size: float, rng: random.Random) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(target, "")).strip()].append(row)
    result: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for label, items in groups.items():
        order = list(range(len(items)))
        rng.shuffle(order)
        items = [items[i] for i in order]
        if len(items) < 3:
            result["train"].extend(items)
            continue
        n_test = max(1, int(round(len(items) * test_size)))
        n_val = max(1, int(round(len(items) * val_size))) if val_size else 0
        n_test = min(n_test, len(items) - 1)
        n_val = min(n_val, len(items) - n_test - 1) if val_size else 0
        result["test"].extend(items[:n_test])
        result["val"].extend(items[n_test:n_test + n_val])
        result["train"].extend(items[n_test + n_val:])
    for key in result:
        rng.shuffle(result[key])
    return result


def split_group(rows: list[dict], group: str, test_size: float, val_size: float,
                rng: random.Random) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get(group, "")).strip()].append(row)
    keys = list(buckets)
    rng.shuffle(keys)
    n = len(rows)
    target_test = n * test_size
    target_val = n * val_size
    result: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for key in keys:
        if len(result["test"]) < target_test:
            bucket = "test"
        elif len(result["val"]) < target_val:
            bucket = "val"
        else:
            bucket = "train"
        result[bucket].extend(buckets[key])
    for key in result:
        rng.shuffle(result[key])
    return result


def split_group_time(rows: list[dict], group: str, time_column: str,
                     test_size: float, val_size: float) -> tuple[dict[str, list[dict]], int]:
    """Keep entities whole and place the latest groups into test.

    Groups are ordered by their latest timestamp, so a group that spans years
    still lands in one split. Row-level time ordering is therefore approximate:
    verify() reports it as a warning, not a guarantee.
    """
    buckets: dict[str, list[dict]] = defaultdict(list)
    undated = 0
    for row in rows:
        buckets[str(row.get(group, "")).strip()].append(row)
    latest: list[tuple[float, str]] = []
    for key, members in buckets.items():
        stamps = [d for d in (parse_datetime(r.get(time_column)) for r in members) if d]
        if not stamps:
            undated += len(members)
            latest.append((0.0, key))
            continue
        latest.append((max(stamps).timestamp(), key))
    latest.sort()
    n = len(rows)
    target_test = n * test_size
    target_val = n * val_size
    result: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for _, key in reversed(latest):
        if len(result["test"]) < target_test:
            bucket = "test"
        elif len(result["val"]) < target_val:
            bucket = "val"
        else:
            bucket = "train"
        result[bucket].extend(buckets[key])
    return result, undated


def split_time(rows: list[dict], time_column: str, test_size: float,
               val_size: float) -> tuple[dict[str, list[dict]], int]:
    dated = [(parse_datetime(row.get(time_column)), row) for row in rows]
    parsed = [item for item in dated if item[0] is not None]
    undated = [row for stamp, row in dated if stamp is None]
    parsed.sort(key=lambda item: item[0])
    ordered = [row for _, row in parsed]
    n_test = int(round(len(ordered) * test_size))
    n_val = int(round(len(ordered) * val_size))
    n_test = min(n_test, max(0, len(ordered) - 1))
    n_val = min(n_val, max(0, len(ordered) - n_test - 1)) if val_size else 0
    result = {
        "test": ordered[len(ordered) - n_test:],
        "val": ordered[len(ordered) - n_test - n_val:len(ordered) - n_test],
        "train": undated + ordered[:len(ordered) - n_test - n_val],
    }
    return result, len(undated)


def target_rate(rows: list[dict], column: str) -> float | None:
    values = [parse_number(row.get(column, "")) for row in rows]
    values = [v for v in values if v in (0.0, 1.0)]
    if not values:
        return None
    return sum(values) / len(values)


def verify(splits: dict[str, list[dict]], columns: list[str], group: str | None,
           time_column: str | None, target: str | None,
           strategy: str, total: int, undated: int = 0) -> list[dict]:
    checks = []

    rows_out = sum(len(part) for part in splits.values())
    checks.append({
        "check": "row_conservation",
        "severity": "error",
        "ok": rows_out == total,
        "detail": f"{rows_out} of {total} rows kept",
    })

    keys = {name: exact_duplicate_keys(part, columns) for name, part in splits.items()}
    names = [name for name in ("train", "val", "test") if splits.get(name)]
    shared = 0
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared += len(set(keys[first]) & set(keys[second]))
    if strategy in ("time", "group-time"):
        checks.append({
            "check": "undated_rows",
            "severity": "error",
            "ok": undated == 0,
            "detail": f"{undated} rows have no parsable {time_column}; "
                      "they cannot be placed in time order",
        })

    checks.append({
        "check": "duplicate_rows_across_splits",
        "severity": "error",
        "ok": shared == 0,
        "detail": f"{shared} identical rows shared between splits",
    })

    if target:
        all_rows = [row for part in splits.values() for row in part]
        overall = target_rate(all_rows, target)
        rates = {name: target_rate(splits[name], target) for name in names}
        worst = 0.0
        for name in names:
            if rates[name] is None or overall is None:
                continue
            worst = max(worst, abs(rates[name] - overall))
        threshold = 0.05 if strategy == "stratified" else 0.10
        checks.append({
            "check": "target_rate",
            "severity": "error" if worst > 0.15 else "warning",
            "ok": worst <= threshold,
            "detail": ", ".join(f"{name} {rate:.1%}" for name, rate in rates.items()
                               if rate is not None) + f" (max deviation {worst:.1%})",
        })

    if group:
        sets = {name: {str(row.get(group, "")).strip() for row in splits[name]} - {""}
                for name in names}
        overlap = 0
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                overlap += len(sets[first] & sets[second])
        checks.append({
            "check": "group_overlap",
            "severity": "error" if strategy in ("group", "group-time") else "warning",
            "ok": overlap == 0,
            "detail": f"{overlap} entities in more than one split"
                      + ("" if strategy in ("group", "group-time") else
                         " (expected with this strategy; use --strategy group)"),
        })

    if time_column:
        stamps = {}
        for name in names:
            values = [d for d in (parse_datetime(row.get(time_column)) for row in splits[name]) if d]
            stamps[name] = (min(values), max(values)) if values else None
        ordered_ok = True
        detail = []
        if "train" in stamps and "test" in stamps and stamps["train"] and stamps["test"]:
            ordered_ok = stamps["train"][1] < stamps["test"][0]
            detail.append(f"train max {stamps['train'][1].date()}, "
                          f"test min {stamps['test'][0].date()}")
        if "val" in stamps and "test" in stamps and stamps["val"] and stamps["test"]:
            ordered_ok = ordered_ok and stamps["val"][1] < stamps["test"][0]
            detail.append(f"val max {stamps['val'][1].date()}, "
                          f"test min {stamps['test'][0].date()}")
        checks.append({
            "check": "time_order",
            "severity": "error" if strategy == "time" else "warning",
            "ok": ordered_ok,
            "detail": ("; ".join(detail) or "no dated rows")
                      + (" (groups span time; row order is approximate)"
                         if strategy == "group-time" else ""),
        })
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--strategy",
                        choices=["random", "stratified", "group", "time", "group-time"],
                        default="stratified")
    parser.add_argument("--target", default=None)
    parser.add_argument("--group", default=None)
    parser.add_argument("--time", dest="time_column", default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    if args.test_size <= 0 or args.test_size >= 1:
        raise SystemExit("--test-size must be between 0 and 1")
    if args.val_size < 0 or args.val_size >= 1 or args.test_size + args.val_size >= 1:
        raise SystemExit("--val-size must be >= 0 and test+val < 1")
    if args.strategy == "stratified" and not args.target:
        raise SystemExit("--strategy stratified needs --target")
    if args.strategy == "group" and not args.group:
        raise SystemExit("--strategy group needs --group")
    if args.strategy == "time" and not args.time_column:
        raise SystemExit("--strategy time needs --time")
    if args.strategy == "group-time" and not (args.group and args.time_column):
        raise SystemExit("--strategy group-time needs --group and --time")

    columns, rows = load_table(args.input)
    if not rows:
        raise SystemExit(f"{args.input}: no rows")
    rng = random.Random(args.seed)

    undated = 0
    if args.strategy == "random":
        splits = split_random(rows, args.test_size, args.val_size, rng)
    elif args.strategy == "stratified":
        splits = split_stratified(rows, args.target, args.test_size, args.val_size, rng)
    elif args.strategy == "group":
        splits = split_group(rows, args.group, args.test_size, args.val_size, rng)
    elif args.strategy == "time":
        splits, undated = split_time(rows, args.time_column, args.test_size, args.val_size)
    else:
        splits, undated = split_group_time(rows, args.group, args.time_column,
                                           args.test_size, args.val_size)

    if not args.val_size:
        splits.pop("val", None)
    splits = {name: part for name, part in splits.items() if part}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        if name in splits:
            save_table(out / f"{name}.csv", columns, splits[name])

    checks = verify(splits, columns, args.group, args.time_column, args.target,
                    args.strategy, len(rows), undated)
    failed = [check for check in checks if not check["ok"] and check["severity"] == "error"]
    report = {
        "input": str(Path(args.input).resolve()),
        "strategy": args.strategy,
        "seed": args.seed,
        "sizes": {name: len(part) for name, part in splits.items()},
        "total": len(rows),
        "undated_rows_kept_in_train": undated,
        "checks": checks,
        "ok": not failed,
    }
    (out / "split_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"strategy {args.strategy} | "
          + ", ".join(f"{name} {len(part)}" for name, part in splits.items()))
    for check in checks:
        mark = "ok" if check["ok"] else ("FAIL" if check["severity"] == "error" else "warn")
        print(f"  [{mark:4}] {check['check']}: {check['detail']}")
    print(f"-> {out}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
