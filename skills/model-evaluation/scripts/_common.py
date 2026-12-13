"""Shared metrics for the model-evaluation skill. Standard library only."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #

def load_rows(path: str | Path) -> tuple[list[str], list[dict]]:
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return (list(rows[0].keys()) if rows else []), rows
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def to_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Binary classification
# --------------------------------------------------------------------------- #

def roc_auc(y: list[int], scores: list[float]) -> float:
    """ROC-AUC by rank, ties averaged."""
    pairs = sorted(zip(scores, y))
    n_pos = sum(y)
    n_neg = len(y) - n_pos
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


def average_precision(y: list[int], scores: list[float]) -> float:
    """PR-AUC as the step-wise area under the precision/recall curve."""
    total_pos = sum(y)
    if total_pos == 0:
        return float("nan")
    order = sorted(zip(scores, y), key=lambda pair: -pair[0])
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and order[end + 1][0] == order[index][0]:
            end += 1
        group = order[index:end + 1]
        group_pos = sum(label for _, label in group)
        tp += group_pos
        fp += len(group) - group_pos
        recall = tp / total_pos
        precision = tp / (tp + fp)
        area += (recall - previous_recall) * precision
        previous_recall = recall
        index = end + 1
    return area


def log_loss(y: list[int], probabilities: list[float], eps: float = 1e-15) -> float:
    total = 0.0
    for label, p in zip(y, probabilities):
        p = min(max(p, eps), 1 - eps)
        total -= math.log(p) if label else math.log(1 - p)
    return total / len(y)


def brier_score(y: list[int], probabilities: list[float]) -> float:
    return sum((p - label) ** 2 for label, p in zip(y, probabilities)) / len(y)


def reliability_table(y: list[int], probabilities: list[float],
                      bins: int = 10) -> list[dict]:
    table = []
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [(label, p) for label, p in zip(y, probabilities)
                   if low <= p < high or (index == bins - 1 and p == 1.0)]
        if not members:
            continue
        mean_pred = sum(p for _, p in members) / len(members)
        observed = sum(label for label, _ in members) / len(members)
        table.append({
            "bin": f"{low:.1f}-{high:.1f}",
            "count": len(members),
            "mean_predicted": round(mean_pred, 4),
            "observed_rate": round(observed, 4),
            "gap": round(observed - mean_pred, 4),
        })
    return table


def expected_calibration_error(y: list[int], probabilities: list[float],
                               bins: int = 10) -> float:
    table = reliability_table(y, probabilities, bins)
    return sum(abs(row["gap"]) * row["count"] for row in table) / len(y)


def confusion(y: list[int], predicted: list[int]) -> dict:
    tp = sum(1 for truth, pred in zip(y, predicted) if truth == 1 and pred == 1)
    tn = sum(1 for truth, pred in zip(y, predicted) if truth == 0 and pred == 0)
    fp = sum(1 for truth, pred in zip(y, predicted) if truth == 0 and pred == 1)
    fn = sum(1 for truth, pred in zip(y, predicted) if truth == 1 and pred == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y) if y else 0.0
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": f1, "accuracy": accuracy,
        "prevalence": sum(y) / len(y) if y else 0.0,
    }


def fbeta(precision: float, recall: float, beta: float) -> float:
    beta_sq = beta ** 2
    denominator = beta_sq * precision + recall
    return (1 + beta_sq) * precision * recall / denominator if denominator else 0.0


def threshold_curve(y: list[int], scores: list[float], points: int = 200) -> list[dict]:
    unique = sorted(set(scores))
    if len(unique) > points:
        step = len(unique) / points
        unique = sorted({unique[min(len(unique) - 1, int(i * step))] for i in range(points)})
    curve = []
    for threshold in unique:
        predicted = [1 if s >= threshold else 0 for s in scores]
        stats = confusion(y, predicted)
        curve.append({"threshold": round(threshold, 6), **{
            key: round(stats[key], 4) for key in
            ("precision", "recall", "f1", "specificity", "accuracy", "tp", "fp", "tn", "fn")
        }})
    return curve


def pick_threshold(curve: list[dict], metric: str = "f1", beta: float = 1.0,
                   target: float | None = None) -> dict | None:
    """Pick an operating point from the curve.

    metric=f1|fbeta|precision|recall|youden.
    With `target`, maximize the other axis subject to the constraint, e.g.
    metric=recall, target=0.90 -> highest precision with recall >= 90%.
    """
    if not curve:
        return None
    if metric == "fbeta":
        for row in curve:
            row["_score"] = fbeta(row["precision"], row["recall"], beta)
    elif metric == "youden":
        for row in curve:
            row["_score"] = row["recall"] + row["specificity"] - 1
    elif metric in ("f1", "precision", "recall"):
        for row in curve:
            row["_score"] = row[metric]
    else:
        raise SystemExit(f"unknown threshold metric: {metric}")

    candidates = curve
    constraint_met = True
    if target is not None and metric in ("precision", "recall"):
        other = "recall" if metric == "precision" else "precision"
        constrained = [row for row in curve if row[metric] >= target]
        if constrained:
            candidates = constrained
            for row in candidates:
                row["_score"] = row[other]
        else:
            constraint_met = False

    best = max(candidates, key=lambda row: (row["_score"], -row["threshold"]))
    result = {key: value for key, value in best.items() if not key.startswith("_")}
    result["constraint_met"] = constraint_met
    return result


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #

def bootstrap_metric(metric, y: list[int], scores: list[float], samples: int = 500,
                     alpha: float = 0.05, seed: int = 13,
                     predicted: list[int] | None = None) -> dict:
    """Percentile bootstrap CI for a metric.

    `metric` receives (y, scores) for score-based metrics or (y, predicted)
    when `predicted` is provided.
    """
    rng = random.Random(seed)
    n = len(y)
    values = []
    skipped = 0
    for _ in range(samples):
        index = [rng.randrange(n) for _ in range(n)]
        sample_y = [y[i] for i in index]
        if predicted is None:
            sample_scores = [scores[i] for i in index]
            if len(set(sample_y)) < 2:
                skipped += 1
                continue
            value = metric(sample_y, sample_scores)
        else:
            value = metric(sample_y, [predicted[i] for i in index])
        if value == value:
            values.append(value)
        else:
            skipped += 1
    if not values:
        return {"value": float("nan"), "low": float("nan"), "high": float("nan"),
                "samples": 0, "skipped": skipped}
    values.sort()
    low = values[int((alpha / 2) * (len(values) - 1))]
    high = values[int((1 - alpha / 2) * (len(values) - 1))]
    return {"value": sum(values) / len(values), "low": low, "high": high,
            "samples": len(values), "skipped": skipped}


def paired_bootstrap(metric, y: list[int], scores_a: list[float],
                     scores_b: list[float], samples: int = 500, alpha: float = 0.05,
                     seed: int = 13, higher_is_better: bool = True) -> dict:
    """Paired bootstrap of metric(A) - metric(B) on identical resamples."""
    rng = random.Random(seed)
    n = len(y)
    deltas = []
    skipped = 0
    for _ in range(samples):
        index = [rng.randrange(n) for _ in range(n)]
        sample_y = [y[i] for i in index]
        if len(set(sample_y)) < 2:
            skipped += 1
            continue
        score_a = [scores_a[i] for i in index]
        score_b = [scores_b[i] for i in index]
        value = metric(sample_y, score_a) - metric(sample_y, score_b)
        if value == value:
            deltas.append(value)
        else:
            skipped += 1
    if not deltas:
        return {"delta": float("nan"), "low": float("nan"), "high": float("nan"),
                "share_b_better": float("nan"), "samples": 0, "skipped": skipped}
    deltas.sort()
    low = deltas[int((alpha / 2) * (len(deltas) - 1))]
    high = deltas[int((1 - alpha / 2) * (len(deltas) - 1))]
    share = sum(1 for d in deltas if (d > 0) == higher_is_better) / len(deltas)
    return {"delta": sum(deltas) / len(deltas), "low": low, "high": high,
            "share_a_better": share, "samples": len(deltas), "skipped": skipped}


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #

def quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * q
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return sorted_values[low]
    return sorted_values[low] * (high - position) + sorted_values[high] * (position - low)


def regression_metrics(y: list[float], predicted: list[float]) -> dict:
    n = len(y)
    errors = [truth - pred for truth, pred in zip(y, predicted)]
    absolute = sorted(abs(error) for error in errors)
    mean_y = sum(y) / n
    ss_res = sum(error ** 2 for error in errors)
    ss_tot = sum((truth - mean_y) ** 2 for truth in y)
    mape_rows = [(abs(error) / abs(truth)) for truth, error in zip(y, errors) if truth != 0]
    return {
        "n": n,
        "mae": sum(absolute) / n,
        "rmse": math.sqrt(ss_res / n),
        "r2": 1 - ss_res / ss_tot if ss_tot else float("nan"),
        "medae": quantile(absolute, 0.5),
        "p90_abs_error": quantile(absolute, 0.9),
        "mape": (sum(mape_rows) / len(mape_rows)) if mape_rows else float("nan"),
        "bias": sum(errors) / n,
        "error_p05": quantile(sorted(errors), 0.05),
        "error_p95": quantile(sorted(errors), 0.95),
    }


def r2_metric(y: list[float], predicted: list[float]) -> float:
    return regression_metrics(y, predicted)["r2"]


def mae_metric(y: list[float], predicted: list[float]) -> float:
    return sum(abs(truth - pred) for truth, pred in zip(y, predicted)) / len(y)
