#!/usr/bin/env python3
"""Evaluate predictions the way a review will ask you to.

Classification
  ROC-AUC, PR-AUC, log loss, Brier, calibration (ECE + reliability table),
  threshold selection (F1, F-beta, precision/recall constraints, Youden),
  confusion matrix, slice analysis, bootstrap confidence intervals.

Regression
  MAE, RMSE, R2, MedAE, MAPE, bias, residual quantiles, worst errors,
  bootstrap CI, slice analysis.

Optionally compares two prediction files with a paired bootstrap, and gates a
release with `--gate`.

Examples
    python evaluate.py --input examples/predictions.csv \
        --y-col y_true --score-col y_score --slice plan --slice country

    python evaluate.py --input examples/regression.csv --task regression \
        --y-col y_true --pred-col y_pred

    python evaluate.py --input predictions.csv --y-col y --score-col score \
        --select recall --target 0.90 --gate "auc>=0.75" --gate "f1>=0.60"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    average_precision,
    bootstrap_metric,
    brier_score,
    confusion,
    expected_calibration_error,
    load_rows,
    log_loss,
    mae_metric,
    paired_bootstrap,
    pick_threshold,
    r2_metric,
    regression_metrics,
    reliability_table,
    roc_auc,
    threshold_curve,
    to_float,
)


POSITIVE_LABELS = {"1", "1.0", "true", "yes", "y", "t"}
NEGATIVE_LABELS = {"0", "0.0", "false", "no", "n", "f"}


def load_classification(rows: list[dict], y_col: str, score_col: str,
                        positive_label: str,
                        negative_label: str = "0") -> tuple[list[int], list[float], list[dict]]:
    positive = positive_label.strip().lower()
    negative = negative_label.strip().lower()
    if positive == negative:
        raise SystemExit("--positive-label and --negative-label must differ")
    y, scores, kept = [], [], []
    unknown: set[str] = set()
    for row in rows:
        raw = str(row.get(y_col, "")).strip()
        score = to_float(row.get(score_col))
        if raw == "" or score is None:
            continue
        lowered = raw.lower()
        if lowered == positive or lowered in POSITIVE_LABELS:
            label = 1
        elif lowered == negative or lowered in NEGATIVE_LABELS:
            label = 0
        else:
            unknown.add(raw)
            continue
        y.append(label)
        scores.append(score)
        kept.append(row)
    if unknown:
        shown = ", ".join(repr(value) for value in sorted(unknown)[:5])
        raise SystemExit(
            f"unknown target values in `{y_col}`: {shown}"
            + (" ..." if len(unknown) > 5 else "")
            + ". Map them with --positive-label / --negative-label instead of "
              "letting them silently become negatives."
        )
    if not y:
        raise SystemExit("no usable rows: check --y-col and --score-col")
    if len(set(y)) < 2:
        raise SystemExit("target has a single class; metrics are undefined")
    if any(score < 0 or score > 1 for score in scores):
        raise SystemExit("scores must be probabilities in [0, 1] "
                         "(apply sigmoid/softmax first)")
    return y, scores, kept


def load_regression(rows: list[dict], y_col: str, pred_col: str) -> tuple[list[float], list[float], list[dict]]:
    y, predicted, kept = [], [], []
    for row in rows:
        truth = to_float(row.get(y_col))
        pred = to_float(row.get(pred_col))
        if truth is None or pred is None:
            continue
        y.append(truth)
        predicted.append(pred)
        kept.append(row)
    if not y:
        raise SystemExit("no usable rows: check --y-col and --pred-col")
    return y, predicted, kept


def slices_report(kept: list[dict], y: list[int], scores: list[float],
                  threshold: float, slice_columns: list[str],
                  overall_f1: float, overall_auc: float) -> tuple[list[dict], list[str]]:
    results = []
    warnings = []
    for column in slice_columns:
        values = [str(row.get(column, "")).strip() or "<missing>" for row in kept]
        counts = Counter(values)
        for value, count in sorted(counts.items(), key=lambda pair: -pair[1])[:30]:
            index = [i for i, item in enumerate(values) if item == value]
            slice_y = [y[i] for i in index]
            slice_scores = [scores[i] for i in index]
            predicted = [1 if s >= threshold else 0 for s in slice_scores]
            stats = confusion(slice_y, predicted)
            auc = roc_auc(slice_y, slice_scores) if len(set(slice_y)) == 2 else float("nan")
            results.append({
                "slice_column": column,
                "slice_value": value,
                "n": count,
                "prevalence": round(stats["prevalence"], 4),
                "auc": round(auc, 4) if auc == auc else None,
                "f1": round(stats["f1"], 4),
                "precision": round(stats["precision"], 4),
                "recall": round(stats["recall"], 4),
                "f1_delta": round(stats["f1"] - overall_f1, 4),
                "auc_delta": round(auc - overall_auc, 4) if auc == auc else None,
            })
            if count < 50:
                warnings.append(f"slice {column}={value} has only {count} rows")
            elif auc == auc and overall_auc == overall_auc and abs(auc - overall_auc) >= 0.10:
                warnings.append(f"slice {column}={value}: AUC {auc:.2f} vs overall "
                                f"{overall_auc:.2f} (gap {auc - overall_auc:+.2f})")
            elif abs(stats["f1"] - overall_f1) >= 0.15 and count >= 50:
                warnings.append(f"slice {column}={value}: F1 {stats['f1']:.2f} vs overall "
                                f"{overall_f1:.2f}")
    return results, warnings


def gate_results(gates: list[str], summary: dict[str, float]) -> list[dict]:
    results = []
    for gate in gates:
        operator = ">=" if ">=" in gate else ("<=" if "<=" in gate else None)
        if operator is None:
            raise SystemExit(f"bad gate `{gate}`: use metric>=value or metric<=value")
        name, raw = gate.split(operator, 1)
        name, raw = name.strip(), raw.strip()
        if name not in summary:
            raise SystemExit(f"bad gate `{gate}`: unknown metric `{name}`")
        target = float(raw)
        value = summary[name]
        passed = value >= target if operator == ">=" else value <= target
        results.append({"gate": gate, "metric": name, "value": round(value, 4),
                        "target": target, "passed": passed})
    return results


def render_classification(summary: dict, ci: dict, threshold_row: dict,
                          reliability: list[dict], slices: list[dict],
                          warnings: list[str], comparison: dict | None,
                          gates: list[dict]) -> str:
    lines = ["# Model evaluation", "",
             f"- rows: {summary['n']} (positives: {summary['positives']}, "
             f"prevalence: {summary['prevalence']:.1%})",
             f"- decision threshold: {summary['threshold']:.4f}", ""]

    lines += ["## Ranking and probability quality", "",
              "| metric | value | 95% CI |", "| --- | --- | --- |"]
    for name in ("auc", "average_precision", "log_loss", "brier", "ece"):
        interval = ""
        if name in ci:
            interval = f"{ci[name]['low']:.4f} - {ci[name]['high']:.4f}"
        lines.append(f"| {name} | {summary[name]:.4f} | {interval} |")
    lines.append("")

    lines += ["## At the threshold", "",
              "| metric | value |", "| --- | --- |"]
    for name in ("precision", "recall", "f1", "specificity", "accuracy"):
        lines.append(f"| {name} | {threshold_row[name]:.4f} |")
    lines += ["", f"Confusion: TP {threshold_row['tp']}, FP {threshold_row['fp']}, "
                  f"TN {threshold_row['tn']}, FN {threshold_row['fn']}", ""]
    if summary.get("threshold_note"):
        lines += [f"**Warning:** {summary['threshold_note']}", ""]

    lines += ["## Calibration", "",
              "| bin | n | predicted | observed | gap |", "| --- | --- | --- | --- | --- |"]
    for row in reliability:
        lines.append(f"| {row['bin']} | {row['count']} | {row['mean_predicted']:.3f} | "
                     f"{row['observed_rate']:.3f} | {row['gap']:+.3f} |")
    lines += ["", f"ECE: {summary['ece']:.4f} "
                  f"(0.02-0.05 is usually good, > 0.10 needs calibration).", ""]

    if slices:
        lines += ["## Slices at the chosen threshold", "",
                  "| slice | n | prev | AUC | F1 | dF1 |", "| --- | --- | --- | --- | --- | --- |"]
        for row in slices:
            auc = f"{row['auc']:.3f}" if row["auc"] is not None else "n/a"
            lines.append(f"| {row['slice_column']}={row['slice_value']} | {row['n']} | "
                         f"{row['prevalence']:.1%} | {auc} | {row['f1']:.3f} | "
                         f"{row['f1_delta']:+.3f} |")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")

    if comparison:
        lines += ["## Paired comparison (A = this file, B = compare file)", "",
                  f"- AUC A: {comparison['auc_a']:.4f}, AUC B: {comparison['auc_b']:.4f}",
                  f"- delta (A-B): {comparison['delta']:+.4f} "
                  f"[{comparison['low']:+.4f}, {comparison['high']:+.4f}]",
                  f"- share of resamples where A beats B: {comparison['share_a_better']:.1%}",
                  ""]

    if gates:
        lines += ["## Gates", "", "| gate | value | result |", "| --- | --- | --- |"]
        for gate in gates:
            lines.append(f"| {gate['gate']} | {gate['value']} | "
                         f"{'pass' if gate['passed'] else 'FAIL'} |")
        lines.append("")

    lines += ["## Reading this report", "",
              "- AUC/PR-AUC say how well scores rank; they say nothing about whether "
              "the numbers are probabilities. Check ECE and Brier for that.",
              "- The threshold is a product decision, not a metric. Report the "
              "precision/recall trade-off at 2-3 operating points, not one number.",
              "- A slice that is 0.10 AUC below the rest is a data problem, not a "
              "tuning problem. Investigate before shipping.", ""]
    return "\n".join(lines)


def render_regression(summary: dict, ci: dict, worst: list[dict],
                      slices: list[dict], gates: list[dict],
                      comparison: dict | None = None) -> str:
    lines = ["# Regression evaluation", "",
             f"- rows: {summary['n']}", ""]
    lines += ["| metric | value | 95% CI |", "| --- | --- | --- |"]
    for name in ("mae", "rmse", "r2", "medae", "mape", "bias"):
        interval = ""
        if name in ci:
            interval = f"{ci[name]['low']:.4f} - {ci[name]['high']:.4f}"
        lines.append(f"| {name} | {summary[name]:.4f} | {interval} |")
    lines += ["", "## Worst errors", "",
              "| y_true | y_pred | error |", "| --- | --- | --- |"]
    for row in worst:
        lines.append(f"| {row['y_true']:.4f} | {row['y_pred']:.4f} | {row['error']:+.4f} |")
    lines.append("")
    if slices:
        lines += ["## Slices", "", "| slice | n | MAE | R2 | dMAE |",
                  "| --- | --- | --- | --- | --- |"]
        for row in slices:
            r2 = f"{row['r2']:.3f}" if row["r2"] is not None else "n/a"
            lines.append(f"| {row['slice_column']}={row['slice_value']} | {row['n']} | "
                         f"{row['mae']:.3f} | {r2} | {row['mae_delta']:+.3f} |")
        lines.append("")
    if comparison:
        lines += ["## Paired comparison (A = this file, B = compare file)", "",
                  f"- MAE A: {comparison['mae_a']:.4f}, MAE B: {comparison['mae_b']:.4f}",
                  f"- delta (A-B, lower is better): {comparison['delta']:+.4f} "
                  f"[{comparison['low']:+.4f}, {comparison['high']:+.4f}]",
                  f"- share of resamples where A beats B: "
                  f"{comparison['share_a_better']:.1%}", ""]
    if gates:
        lines += ["## Gates", "", "| gate | value | result |", "| --- | --- | --- |"]
        for gate in gates:
            lines.append(f"| {gate['gate']} | {gate['value']} | "
                         f"{'pass' if gate['passed'] else 'FAIL'} |")
        lines.append("")
    lines += ["## Reading this report", "",
              "- RMSE punishes outliers, MAE does not: report both, decide which "
              "error the product cares about.",
              "- A non-zero bias means the model is systematically off; check whether "
              "the training labels and the live distribution still agree.",
              "- R2 is relative to the mean predictor of this sample; it is not "
              "comparable across datasets.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--task", choices=["classification", "regression"],
                        default="classification")
    parser.add_argument("--y-col", default="y_true")
    parser.add_argument("--score-col", default="y_score")
    parser.add_argument("--pred-col", default="y_pred")
    parser.add_argument("--positive-label", default="1")
    parser.add_argument("--negative-label", default="0")
    parser.add_argument("--threshold", default="auto")
    parser.add_argument("--select", default="f1",
                        choices=["f1", "fbeta", "precision", "recall", "youden"])
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--target", type=float, default=None,
                        help="constraint for --select precision|recall, e.g. 0.90")
    parser.add_argument("--slice", action="append", default=[],
                        help="column to break metrics down by (repeatable)")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=500,
                        help="resamples for confidence intervals, 0 disables")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--compare", default=None, help="second predictions file")
    parser.add_argument("--compare-score-col", default=None)
    parser.add_argument("--compare-pred-col", default=None)
    parser.add_argument("--gate", action="append", default=[],
                        help="release gate, e.g. auc>=0.75 (repeatable)")
    parser.add_argument("--out", default="evaluation")
    args = parser.parse_args()

    columns, rows = load_rows(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gates: list[dict] = []

    if args.task == "classification":
        y, scores, kept = load_classification(rows, args.y_col, args.score_col,
                                              args.positive_label, args.negative_label)
        curve = threshold_curve(y, scores)
        threshold_note = None
        if args.threshold == "auto":
            chosen = pick_threshold(curve, args.select, args.beta, args.target)
            if chosen is None:
                raise SystemExit("could not pick a threshold")
            threshold_value = chosen["threshold"]
            if not chosen.get("constraint_met", True):
                threshold_note = (f"constraint {args.select} >= {args.target} is not "
                                  "reachable; showing the best available point")
                print(f"warning: {threshold_note}")
        else:
            threshold_value = float(args.threshold)
        predicted = [1 if score >= threshold_value else 0 for score in scores]
        stats = confusion(y, predicted)
        summary = {
            "n": len(y),
            "positives": sum(y),
            "prevalence": sum(y) / len(y),
            "auc": roc_auc(y, scores),
            "average_precision": average_precision(y, scores),
            "log_loss": log_loss(y, scores),
            "brier": brier_score(y, scores),
            "ece": expected_calibration_error(y, scores, args.bins),
            "threshold": threshold_value,
            "precision": stats["precision"],
            "recall": stats["recall"],
            "f1": stats["f1"],
            "specificity": stats["specificity"],
            "accuracy": stats["accuracy"],
            "tp": stats["tp"], "fp": stats["fp"],
            "tn": stats["tn"], "fn": stats["fn"],
            "threshold_note": threshold_note,
        }

        ci: dict[str, dict] = {}
        if args.bootstrap:
            ci["auc"] = bootstrap_metric(roc_auc, y, scores, args.bootstrap, args.alpha)
            ci["average_precision"] = bootstrap_metric(average_precision, y, scores,
                                                       args.bootstrap, args.alpha)
            ci["f1"] = bootstrap_metric(
                lambda yy, pp: confusion(yy, pp)["f1"], y, scores,
                args.bootstrap, args.alpha, predicted=predicted)
            ci["brier"] = bootstrap_metric(brier_score, y, scores, args.bootstrap, args.alpha)

        results, slice_warnings = slices_report(
            kept, y, scores, threshold_value, args.slice, stats["f1"], summary["auc"])

        comparison = None
        if args.compare:
            other_columns, other_rows = load_rows(args.compare)
            other_y, other_scores, _ = load_classification(
                other_rows, args.y_col, args.compare_score_col or args.score_col,
                args.positive_label, args.negative_label)
            if len(other_y) != len(y) or other_y != y:
                raise SystemExit("compare file must align row-for-row with --input "
                                 "(same rows, same order, same target)")
            pair = paired_bootstrap(roc_auc, y, scores, other_scores,
                                    args.bootstrap or 500, args.alpha)
            comparison = {
                "auc_a": roc_auc(y, scores),
                "auc_b": roc_auc(y, other_scores),
                "delta": pair["delta"], "low": pair["low"], "high": pair["high"],
                "share_a_better": pair["share_a_better"],
                "samples": pair["samples"],
            }

        gates = gate_results(args.gate, summary)
        reliability = reliability_table(y, scores, args.bins)

        payload = {
            "input": str(Path(args.input).resolve()),
            "task": "classification",
            "summary": summary,
            "ci": ci,
            "slices": results,
            "slice_warnings": slice_warnings,
            "comparison": comparison,
            "gates": gates,
            "reliability": reliability,
            "curve": curve,
        }
        (out / "metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with (out / "thresholds.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
            writer.writeheader()
            writer.writerows(curve)
        if results:
            with (out / "slices.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
                writer.writeheader()
                writer.writerows(results)
        (out / "report.md").write_text(
            render_classification(summary, ci, stats, reliability, results,
                                  slice_warnings, comparison, gates),
            encoding="utf-8")

        print(f"AUC {summary['auc']:.4f} | AP {summary['average_precision']:.4f} | "
              f"ECE {summary['ece']:.4f} | threshold {threshold_value:.4f} | "
              f"precision {stats['precision']:.4f} | recall {stats['recall']:.4f} | "
              f"F1 {stats['f1']:.4f}")
        for name, entry in ci.items():
            print(f"  {name} CI95: {entry['low']:.4f} - {entry['high']:.4f}")
        for warning in slice_warnings:
            print(f"  warning: {warning}")
    else:
        y, predicted, kept = load_regression(rows, args.y_col, args.pred_col)
        summary = regression_metrics(y, predicted)
        ci = {}
        if args.bootstrap:
            ci["mae"] = bootstrap_metric(mae_metric, y, predicted,
                                         args.bootstrap, args.alpha)
            ci["r2"] = bootstrap_metric(r2_metric, y, predicted,
                                        args.bootstrap, args.alpha)
        results = []
        for column in args.slice:
            values = [str(row.get(column, "")).strip() or "<missing>" for row in kept]
            for value, count in Counter(values).most_common(30):
                index = [i for i, item in enumerate(values) if item == value]
                part = regression_metrics([y[i] for i in index],
                                          [predicted[i] for i in index])
                results.append({
                    "slice_column": column, "slice_value": value, "n": count,
                    "mae": round(part["mae"], 4),
                    "r2": round(part["r2"], 4) if part["r2"] == part["r2"] else None,
                    "mae_delta": round(part["mae"] - summary["mae"], 4),
                })
        errors = sorted(
            ({"y_true": truth, "y_pred": pred, "error": truth - pred}
             for truth, pred in zip(y, predicted)),
            key=lambda row: -abs(row["error"]))[:10]
        comparison = None
        if args.compare:
            _, other_rows = load_rows(args.compare)
            other_y, other_pred, _ = load_regression(
                other_rows, args.y_col, args.compare_pred_col or args.pred_col)
            if len(other_y) != len(y) or other_y != y:
                raise SystemExit("compare file must align row-for-row with --input "
                                 "(same rows, same order, same target)")
            pair = paired_bootstrap(mae_metric, y, predicted, other_pred,
                                    args.bootstrap or 500, args.alpha,
                                    higher_is_better=False)
            comparison = {
                "mae_a": summary["mae"],
                "mae_b": mae_metric(y, other_pred),
                "delta": pair["delta"], "low": pair["low"], "high": pair["high"],
                "share_a_better": pair["share_a_better"],
                "samples": pair["samples"],
            }

        gates = gate_results(args.gate, summary)

        payload = {
            "input": str(Path(args.input).resolve()),
            "task": "regression",
            "comparison": comparison,
            "summary": summary,
            "ci": ci,
            "slices": results,
            "gates": gates,
        }
        (out / "metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out / "report.md").write_text(
            render_regression(summary, ci, errors, results, gates, comparison),
            encoding="utf-8")

        print(f"MAE {summary['mae']:.4f} | RMSE {summary['rmse']:.4f} | "
              f"R2 {summary['r2']:.4f} | bias {summary['bias']:+.4f} | "
              f"MAPE {summary['mape']:.4f}")
        for name, entry in ci.items():
            print(f"  {name} CI95: {entry['low']:.4f} - {entry['high']:.4f}")

    failed = [gate for gate in gates if not gate["passed"]]
    for gate in gates:
        print(f"  gate {gate['gate']}: {'pass' if gate['passed'] else 'FAIL'}")
    print(f"-> {out / 'report.md'}")
    print(f"-> {out / 'metrics.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
