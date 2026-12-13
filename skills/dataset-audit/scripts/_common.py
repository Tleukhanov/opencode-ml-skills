"""Shared table helpers for the dataset-audit skill.

Standard library only. Tables are read as CSV or JSONL; every value starts as a
string and is parsed on demand, so mixed and dirty columns do not crash the audit.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

MISSING = {"", "na", "n/a", "nan", "null", "none", "?", "-", "unknown"}

DATETIME_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                    "%d.%m.%Y", "%m/%d/%Y", "%Y/%m/%d")


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #

def load_table(path: str | Path) -> tuple[list[str], list[dict]]:
    """Read CSV or JSONL into (columns, rows). Values stay strings."""
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append({k: ("" if v is None else v) for k, v in json.loads(line).items()})
    else:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [dict(row) for row in reader]
            columns = list(reader.fieldnames or [])
            return columns, rows
    columns = list(rows[0].keys()) if rows else []
    return columns, rows


def save_table(path: str | Path, columns: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

def is_missing(value: object) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in MISSING


def parse_number(value: object) -> float | None:
    if is_missing(value):
        return None
    try:
        return float(str(value).strip().replace(",", ""))
    except ValueError:
        return None


def parse_datetime(value: object) -> datetime | None:
    if is_missing(value):
        return None
    text = str(value).strip()
    for fmt in DATETIME_FORMATS:
        try:
            return datetime.strptime(text[:19], fmt)
        except ValueError:
            continue
    return None


def parse_bool(value: object) -> int | None:
    if is_missing(value):
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "t"}:
        return 1
    if text in {"0", "false", "no", "n", "f"}:
        return 0
    return None


def infer_kind(values: list) -> str:
    """Classify a column as numeric, datetime or categorical."""
    present = [v for v in values if not is_missing(v)]
    if not present:
        return "empty"
    numbers = sum(1 for v in present if parse_number(v) is not None)
    if numbers / len(present) >= 0.95:
        # 0/1 and small-cardinality integers are still numeric, but flagged later.
        return "numeric"
    datetimes = sum(1 for v in present if parse_datetime(v) is not None)
    if datetimes / len(present) >= 0.95:
        return "datetime"
    return "categorical"


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[int(position)]
    return sorted_values[low] * (high - position) + sorted_values[high] * (position - low)


def numeric_stats(values: list) -> dict:
    numbers = sorted(v for v in (parse_number(x) for x in values) if v is not None)
    if not numbers:
        return {"n": 0}
    mean = sum(numbers) / len(numbers)
    variance = sum((x - mean) ** 2 for x in numbers) / len(numbers)
    return {
        "n": len(numbers),
        "min": numbers[0],
        "p05": quantile(numbers, 0.05),
        "median": quantile(numbers, 0.5),
        "p95": quantile(numbers, 0.95),
        "max": numbers[-1],
        "mean": mean,
        "std": math.sqrt(variance),
        "zeros": sum(1 for x in numbers if x == 0),
    }


def auc_score(scores: list[float], labels: list[int]) -> float:
    """ROC-AUC by rank, ties averaged. 0.5 = no signal, 1.0 = perfect."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = [0.0] * len(pairs)
    index = 0
    while index < len(pairs):
        end = index
        while end + 1 < len(pairs) and pairs[end + 1][0] == pairs[index][0]:
            end += 1
        average_rank = (index + end) / 2 + 1
        for position in range(index, end + 1):
            ranks[position] = average_rank
        index = end + 1

    rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denominator = math.sqrt(var_x * var_y)
    return cov / denominator if denominator else float("nan")


def ks_statistic(a: list[float], b: list[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic on the pooled support."""
    if not a or not b:
        return float("nan")
    a_sorted, b_sorted = sorted(a), sorted(b)
    max_gap = 0.0
    i = j = 0
    for value in sorted(set(a_sorted) | set(b_sorted)):
        while i < len(a_sorted) and a_sorted[i] <= value:
            i += 1
        while j < len(b_sorted) and b_sorted[j] <= value:
            j += 1
        max_gap = max(max_gap, abs(i / len(a_sorted) - j / len(b_sorted)))
    return max_gap


def tvd(counter_a: Counter, total_a: int, counter_b: Counter, total_b: int) -> float:
    """Total variation distance between two categorical distributions."""
    if not total_a or not total_b:
        return float("nan")
    keys = set(counter_a) | set(counter_b)
    return 0.5 * sum(abs(counter_a.get(k, 0) / total_a - counter_b.get(k, 0) / total_b)
                     for k in keys)


def exact_duplicate_keys(rows: list[dict], columns: list[str]) -> Counter:
    keys = Counter()
    for row in rows:
        keys["|".join(str(row.get(c, "")).strip().lower() for c in columns)] += 1
    return keys


def parse_id_sequence(values: list) -> bool:
    """True when a string column looks like a generated identifier."""
    present = [str(v).strip() for v in values if not is_missing(v)]
    if len(present) < 10:
        return False
    patterns = [re.compile(r"^[A-Za-z]{1,5}[-_]?\d{3,}$"),
                re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)]
    matches = sum(1 for v in present if any(p.match(v) for p in patterns))
    return matches / len(present) >= 0.8


def format_float(value: float, digits: int = 3) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, float) and abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def today() -> date:
    return date.today()
