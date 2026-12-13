#!/usr/bin/env python3
"""Fit a probability calibration map and report whether it helped.

Methods
  isotonic  non-parametric monotone fit (PAV). Needs enough rows, does not
            extrapolate, can overfit small samples.
  platt     logistic fit on the logit of the score. Two parameters, works with
            small samples, assumes a sigmoid-shaped distortion.

Fit on a dedicated calibration file when you have one. When you do not, the
input is split (first part fits, second part evaluates) and the report says so.
Never fit and evaluate on the same rows: the improvement is then meaningless.

Example
    python calibrate.py --input examples/predictions.csv \
        --fit-file examples/calibration.csv \
        --y-col y_true --score-col y_score --out examples/calibrated
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    brier_score,
    expected_calibration_error,
    load_rows,
    log_loss,
    reliability_table,
    roc_auc,
    to_float,
)


# --------------------------------------------------------------------------- #
# Calibrators
# --------------------------------------------------------------------------- #

def _logit(probability: float, eps: float = 1e-6) -> float:
    p = min(max(probability, eps), 1 - eps)
    return math.log(p / (1 - p))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1 + exponent)


def fit_platt(scores: list[float], y: list[int]) -> tuple[float, float]:
    """Newton-Raphson fit of p = sigmoid(a*logit(s) + b)."""
    xs = [_logit(score) for score in scores]
    n = len(xs)
    a, b = 1.0, 0.0
    for _ in range(200):
        probabilities = [_sigmoid(a * x + b) for x in xs]
        residual = [p - label for p, label in zip(probabilities, y)]
        weight = [p * (1 - p) for p in probabilities]
        g_a = sum(r * x for r, x in zip(residual, xs)) / n
        g_b = sum(residual) / n
        h_aa = sum(w * x * x for w, x in zip(weight, xs)) / n
        h_ab = sum(w * x for w, x in zip(weight, xs)) / n
        h_bb = sum(weight) / n
        determinant = h_aa * h_bb - h_ab * h_ab
        if abs(determinant) < 1e-12:
            break
        step_a = (h_bb * g_a - h_ab * g_b) / determinant
        step_b = (-h_ab * g_a + h_aa * g_b) / determinant
        a -= step_a
        b -= step_b
        if abs(step_a) + abs(step_b) < 1e-10:
            break
    return a, b


def apply_platt(scores: list[float], a: float, b: float) -> list[float]:
    return [_sigmoid(a * _logit(score) + b) for score in scores]


def fit_isotonic(scores: list[float], y: list[int],
                 smoothing: float = 1.0) -> tuple[list[float], list[float]]:
    """Pool-adjacent-violators with Laplace smoothing.

    The smoothing (sum_y + 1) / (count + 2) keeps outputs inside (0, 1): a raw
    PAV fit returns exact 0/1 steps, which destroys log loss on unseen rows.
    Returns (upper_score, probability) breakpoints.
    """
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    blocks: list[list[float]] = []  # [sum_y, count, max_score]
    for index in order:
        blocks.append([float(y[index]), 1.0, scores[index]])
        while len(blocks) > 1 and \
                blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            sum_y, count, max_score = blocks.pop()
            blocks[-1][0] += sum_y
            blocks[-1][1] += count
            blocks[-1][2] = max(blocks[-1][2], max_score)
    breakpoints = [block[2] for block in blocks]
    values = [(block[0] + smoothing) / (block[1] + 2 * smoothing) for block in blocks]
    return breakpoints, values


def apply_isotonic(scores: list[float], breakpoints: list[float],
                   values: list[float]) -> list[float]:
    return [values[min(bisect.bisect_left(breakpoints, score), len(values) - 1)]
            for score in scores]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_pairs(rows: list[dict], y_col: str, score_col: str) -> tuple[list[int], list[float]]:
    y, scores = [], []
    for row in rows:
        score = to_float(row.get(score_col))
        raw = str(row.get(y_col, "")).strip().lower()
        if score is None or raw == "":
            continue
        label = 1 if raw in {"1", "1.0", "true", "yes", "y", "t"} else 0
        y.append(label)
        scores.append(score)
    if not y:
        raise SystemExit("no usable rows")
    return y, scores


def metrics(y: list[int], scores: list[float], bins: int) -> dict:
    return {
        "auc": roc_auc(y, scores),
        "brier": brier_score(y, scores),
        "log_loss": log_loss(y, scores),
        "ece": expected_calibration_error(y, scores, bins),
        "mean_score": sum(scores) / len(scores),
        "base_rate": sum(y) / len(y),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="rows to evaluate on")
    parser.add_argument("--fit-file", default=None,
                        help="rows to fit the calibrator on (recommended)")
    parser.add_argument("--fit-frac", type=float, default=0.5,
                        help="fraction used for fitting when --fit-file is absent")
    parser.add_argument("--y-col", default="y_true")
    parser.add_argument("--score-col", default="y_score")
    parser.add_argument("--method", choices=["platt", "isotonic"], default="platt",
                        help="platt is safer with small samples; isotonic needs data")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--out", default="calibrated")
    args = parser.parse_args()

    columns, rows = load_rows(args.input)
    if args.fit_file:
        _, fit_rows = load_rows(args.fit_file)
        eval_rows = rows
        split_note = f"fit on {args.fit_file}"
    else:
        cut = int(len(rows) * args.fit_frac)
        fit_rows, eval_rows = rows[:cut], rows[cut:]
        split_note = f"split {args.fit_frac:.0%} / {1 - args.fit_frac:.0%} of the input"

    fit_y, fit_scores = load_pairs(fit_rows, args.y_col, args.score_col)
    eval_y, eval_scores = load_pairs(eval_rows, args.y_col, args.score_col)
    if len(set(fit_y)) < 2:
        raise SystemExit("calibration rows contain a single class")

    if args.method == "platt":
        a, b = fit_platt(fit_scores, fit_y)
        calibrated_scores = apply_platt(eval_scores, a, b)
        if a < 0:
            print("warning: Platt slope is negative; the score direction is inverted",
                  file=sys.stderr)
        params = {"a": a, "b": b}
    else:
        breakpoints, values = fit_isotonic(fit_scores, fit_y)
        calibrated_scores = apply_isotonic(eval_scores, breakpoints, values)
        params = {"breakpoints": [round(x, 6) for x in breakpoints],
                  "values": [round(v, 6) for v in values]}

    raw = metrics(eval_y, eval_scores, args.bins)
    calibrated = metrics(eval_y, calibrated_scores, args.bins)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "calibrated.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["y_true", "score", "calibrated"])
        for label, raw_score, new_score in zip(eval_y, eval_scores, calibrated_scores):
            writer.writerow([label, raw_score, round(new_score, 6)])

    payload = {
        "input": str(Path(args.input).resolve()),
        "fit_file": str(Path(args.fit_file).resolve()) if args.fit_file else None,
        "split": split_note,
        "method": args.method,
        "params": params,
        "fit_rows": len(fit_y),
        "eval_rows": len(eval_y),
        "raw": raw,
        "calibrated": calibrated,
        "reliability_raw": reliability_table(eval_y, eval_scores, args.bins),
        "reliability_calibrated": reliability_table(eval_y, calibrated_scores, args.bins),
    }
    (out / "calibration.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = ["# Calibration", "",
          f"- method: `{args.method}` ({split_note})",
          f"- fit rows: {len(fit_y)}, evaluated rows: {len(eval_y)}", "",
          "| metric | raw | calibrated | change |", "| --- | --- | --- | --- |"]
    for name in ("auc", "brier", "log_loss", "ece"):
        delta = calibrated[name] - raw[name]
        md.append(f"| {name} | {raw[name]:.4f} | {calibrated[name]:.4f} | {delta:+.4f} |")
    md += ["", f"- mean predicted probability: {raw['mean_score']:.3f} -> "
               f"{calibrated['mean_score']:.3f} (observed rate {raw['base_rate']:.3f})", ""]

    for title, table in (("Raw reliability", payload["reliability_raw"]),
                         ("Calibrated reliability", payload["reliability_calibrated"])):
        md += [f"## {title}", "",
               "| bin | n | predicted | observed | gap |", "| --- | --- | --- | --- | --- |"]
        for row in table:
            md.append(f"| {row['bin']} | {row['count']} | {row['mean_predicted']:.3f} | "
                      f"{row['observed_rate']:.3f} | {row['gap']:+.3f} |")
        md.append("")
    md += ["## Note", "",
           "Calibration fixes probabilities, not ranking: AUC should stay the same. "
           "If AUC dropped, the fit is unstable (common with isotonic on small "
           "samples) or the score direction flipped.", ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    print(f"raw       AUC {raw['auc']:.4f} | Brier {raw['brier']:.4f} | "
          f"logloss {raw['log_loss']:.4f} | ECE {raw['ece']:.4f}")
    print(f"calibrated AUC {calibrated['auc']:.4f} | Brier {calibrated['brier']:.4f} | "
          f"logloss {calibrated['log_loss']:.4f} | ECE {calibrated['ece']:.4f}")
    print(f"-> {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
