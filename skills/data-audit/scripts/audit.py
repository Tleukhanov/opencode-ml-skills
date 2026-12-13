#!/usr/bin/env python3
"""Audit a tabular dataset for the defects that silently ruin models.

Checks
  1. column profile      types, missing, cardinality, constants, id-like columns
  2. target leakage      missingness by class, single-feature AUC, category purity
  3. split leakage       duplicate rows across splits, group overlap, time overlap
  4. drift               KS for numeric, total variation for categorical
  5. redundancy          near-perfect feature correlations, target imbalance

Writes `audit.md` (human) and `audit.json` (machine). Findings carry a severity:
`error` means do not train on it before fixing, `warning` means investigate.

Examples
    python audit.py --train examples/train.csv --test examples/test.csv \
        --target churn --id account_id --group customer_id --time signup_date
    python audit.py --train data.csv --target label --fail-on error
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    auc_score,
    exact_duplicate_keys,
    infer_kind,
    is_missing,
    ks_statistic,
    load_table,
    numeric_stats,
    parse_datetime,
    parse_number,
    pearson,
    safe_div,
    tvd,
)

SUSPICIOUS_NAME = re.compile(
    r"(target|label|outcome|result|churn_?reason|reason|cancel|closed|refunded|converted|"
    r"default(ed)?|final|post_|after_)", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Findings
# --------------------------------------------------------------------------- #

def finding(code: str, severity: str, message: str, column: str | None = None,
            evidence: dict | None = None) -> dict:
    return {"code": code, "severity": severity, "column": column,
            "message": message, "evidence": evidence or {}}


# --------------------------------------------------------------------------- #
# Column profile
# --------------------------------------------------------------------------- #

def profile_columns(columns: list[str], rows: list[dict]) -> dict[str, dict]:
    profile = {}
    total = len(rows)
    for column in columns:
        values = [row.get(column, "") for row in rows]
        kind = infer_kind(values)
        present = [v for v in values if not is_missing(v)]
        counts = Counter(str(v).strip() for v in present)
        top = counts.most_common(3)
        entry = {
            "kind": kind,
            "missing_pct": round(100 * safe_div(total - len(present), total), 2),
            "n_unique": len(counts),
            "unique_ratio": round(safe_div(len(counts), len(present)), 4),
            "top_values": [{"value": value, "share": round(count / len(present), 4)}
                           for value, count in top] if present else [],
        }
        if kind == "numeric":
            stats = numeric_stats(values)
            entry["stats"] = {k: round(v, 4) if isinstance(v, float) else v
                              for k, v in stats.items()}
            numbers = [v for v in (parse_number(x) for x in values) if v is not None]
            entry["all_integers"] = bool(numbers) and all(v.is_integer() for v in numbers)
        elif kind == "datetime":
            parsed = sorted(d for d in (parse_datetime(v) for v in values) if d)
            if parsed:
                entry["range"] = [parsed[0].date().isoformat(), parsed[-1].date().isoformat()]
        profile[column] = entry
    return profile


def profile_findings(profile: dict[str, dict], id_column: str | None,
                     known_keys: set[str] | None = None) -> list[dict]:
    known_keys = known_keys or set()
    findings = []
    for column, entry in profile.items():
        if entry["kind"] == "empty":
            findings.append(finding("column.empty", "warning",
                                    "column has no usable values", column))
            continue
        if entry["n_unique"] == 1:
            findings.append(finding("column.constant", "warning",
                                    "single value in the whole column; drop it", column,
                                    {"value": entry["top_values"][0]["value"]}))
            continue
        if entry["top_values"] and entry["top_values"][0]["share"] >= 0.99:
            findings.append(finding("column.near_constant", "warning",
                                    "one value covers >=99% of rows", column,
                                    {"share": entry["top_values"][0]["share"]}))
        if column == id_column or column in known_keys:
            continue
        if entry["kind"] == "categorical" and entry["n_unique"] >= 50 \
                and entry["unique_ratio"] >= 0.5:
            findings.append(finding("column.high_cardinality", "warning",
                                    "high-cardinality column: likely an id or free text, "
                                    "not a feature", column,
                                    {"n_unique": entry["n_unique"],
                                     "unique_ratio": entry["unique_ratio"]}))
        integral = entry["kind"] == "numeric" and entry.get("all_integers")
        if entry["unique_ratio"] >= 0.98 and entry["n_unique"] >= 10 \
                and (entry["kind"] == "categorical" or integral):
            findings.append(finding("column.id_like", "warning",
                                    "near-unique column: an identifier, exclude it from features",
                                    column, {"unique_ratio": entry["unique_ratio"]}))
    return findings


# --------------------------------------------------------------------------- #
# Target checks
# --------------------------------------------------------------------------- #

def target_values(rows: list[dict], target: str) -> tuple[list[int | None], list[dict]]:
    labels: list[int | None] = []
    kept_rows = []
    for row in rows:
        raw = row.get(target, "")
        value = parse_number(raw)
        if value is None:
            labels.append(None)
            continue
        if value not in (0.0, 1.0):
            value = None
        labels.append(int(value) if value is not None else None)
        if value is not None:
            kept_rows.append(row)
    return labels, kept_rows


def target_findings(rows: list[dict], columns: list[str], target: str,
                    min_support: float, auc_threshold: float,
                    purity_threshold: float, exclude: set[str]) -> list[dict]:
    labels, kept_rows = target_values(rows, target)
    positives = [y for y in labels if y == 1]
    n = len(positives) + len([y for y in labels if y == 0])
    if n == 0:
        return [finding("target.unusable", "error",
                        "target is not binary numeric; leakage checks skipped", target)]
    rate = len(positives) / n
    findings = [finding("target.balance", "info",
                        f"positive rate {rate:.1%} on {n} labelled rows", target,
                        {"positive_rate": round(rate, 4), "n": n})]
    if rate < 0.05 or rate > 0.95:
        findings.append(finding("target.imbalance", "warning",
                                f"positive rate {rate:.1%} is extreme", target,
                                {"positive_rate": round(rate, 4)}))
    if len(positives) < 20 or (n - len(positives)) < 20:
        findings.append(finding("target.small_class", "warning",
                                "minority class has fewer than 20 rows; leakage "
                                "statistics are noisy", target))

    min_count = max(int(min_support * n), 1)
    for column in columns:
        if column == target or column in exclude:
            continue
        values = [row.get(column, "") for row in kept_rows]
        kind = infer_kind(values)
        flagged: set[str] = set()

        # 1. missingness correlated with the target
        missing_by_class = {0: [0, 0], 1: [0, 0]}
        for value, label in zip(values, [y for y in labels if y is not None]):
            missing_by_class[label][1] += 1
            if is_missing(value):
                missing_by_class[label][0] += 1
        rates = {k: safe_div(v[0], v[1]) for k, v in missing_by_class.items()}
        if abs(rates[0] - rates[1]) >= 0.5 and all(v[1] >= min_count for v in missing_by_class.values()):
            flagged.add(column)
            findings.append(finding(
                "leakage.missingness", "error",
                "missingness almost separates the classes: field is only filled "
                "for one outcome", column,
                {"missing_rate_negative": round(rates[0], 4),
                 "missing_rate_positive": round(rates[1], 4)}))

        # 2. one feature alone predicts the label
        if kind == "numeric" and column not in flagged:
            scores = [(parse_number(v), y) for v, y in
                      zip(values, [y for y in labels if y is not None])]
            scores = [(s, y) for s, y in scores if s is not None]
            if len(scores) >= 50 and len({s for s, _ in scores}) > 1:
                auc = auc_score([s for s, _ in scores], [y for _, y in scores])
                if auc == auc and (auc >= auc_threshold or auc <= 1 - auc_threshold):
                    flagged.add(column)
                    direction = " (inverse)" if auc < 0.5 else ""
                    findings.append(finding(
                        "leakage.single_feature_auc", "error",
                        f"one numeric feature nearly determines the target{direction}", column,
                        {"auc": round(auc, 4)}))

        # 3. categories (including binary numerics) that are effectively labels
        groups: dict[str, Counter] = {}
        for value, label in zip(values, [y for y in labels if y is not None]):
            if is_missing(value):
                continue
            groups.setdefault(str(value).strip(), Counter())[label] += 1
        if 2 <= len(groups) <= 30 and column not in flagged:
            usable = [c for c in groups.values() if sum(c.values()) >= min_count]
            if len(usable) >= 2:
                total_usable = sum(sum(c.values()) for c in usable)
                purity = sum(max(c.values()) for c in usable) / total_usable
                if purity >= purity_threshold:
                    findings.append(finding(
                        "leakage.single_feature_purity", "error",
                        "categories almost map one-to-one to the target", column,
                        {"weighted_purity": round(purity, 4),
                         "categories": len(groups)}))

        # 4. name smells like an outcome (only if nothing else fired for it)
        fired = {f["column"] for f in findings if f["column"] == column}
        if column not in fired and SUSPICIOUS_NAME.search(column):
            findings.append(finding("column.suspicious_name", "warning",
                                    "column name suggests an outcome or post-hoc field",
                                    column))
    return findings


# --------------------------------------------------------------------------- #
# Split checks
# --------------------------------------------------------------------------- #

def split_findings(train_rows: list[dict], test_rows: list[dict], columns: list[str],
                   id_column: str | None, group: str | None, time_column: str | None,
                   ks_threshold: float, tvd_threshold: float,
                   drift_error: float) -> tuple[list[dict], dict]:
    findings = []
    details: dict = {}

    train_dates = []
    test_dates = []
    if time_column:
        train_dates = [d for d in (parse_datetime(r.get(time_column)) for r in train_rows) if d]
        test_dates = [d for d in (parse_datetime(r.get(time_column)) for r in test_rows) if d]
        if train_dates and test_dates:
            train_max, test_min = max(train_dates), min(test_dates)
            details["time"] = {"train_max": train_max.isoformat(), "test_min": test_min.isoformat()}
            if test_min <= train_max:
                findings.append(finding(
                    "leakage.temporal_overlap", "error",
                    "test period starts before or at the end of train: future rows "
                    "are visible during training", time_column,
                    {"train_max": train_max.date().isoformat(),
                     "test_min": test_min.date().isoformat()}))
        else:
            findings.append(finding("time.unparsable", "warning",
                                    "time column could not be parsed as dates", time_column))

    if group:
        train_groups = {str(r.get(group, "")).strip() for r in train_rows} - {"", "nan"}
        test_groups = {str(r.get(group, "")).strip() for r in test_rows} - {"", "nan"}
        overlap = train_groups & test_groups
        details["group"] = {"train": len(train_groups), "test": len(test_groups),
                            "overlap": len(overlap)}
        if overlap:
            findings.append(finding(
                "leakage.group_overlap", "error",
                f"{len(overlap)} entities appear in both splits", group,
                {"overlap": len(overlap), "share_of_test": round(len(overlap) / max(1, len(test_groups)), 4),
                 "examples": sorted(overlap)[:5]}))

    compare_columns = [c for c in columns if c not in {id_column, time_column, group}]
    train_keys = exact_duplicate_keys(train_rows, compare_columns)
    test_keys = exact_duplicate_keys(test_rows, compare_columns)
    shared = set(train_keys) & set(test_keys)
    train_dups = sum(count - 1 for count in train_keys.values() if count > 1)
    details["duplicates"] = {"within_train": train_dups, "across_splits": len(shared)}
    if train_dups:
        findings.append(finding(
            "duplicate.within_train", "warning",
            f"{train_dups} duplicate rows inside train", None,
            {"duplicate_rows": train_dups}))
    if shared:
        findings.append(finding(
            "duplicate.across_splits", "error",
            f"{len(shared)} identical rows exist in both train and test", None,
            {"shared_rows": len(shared), "share_of_test": round(len(shared) / max(1, len(test_rows)), 4)}))

    drift = []
    for column in compare_columns:
        train_values = [r.get(column, "") for r in train_rows]
        test_values = [r.get(column, "") for r in test_rows]
        kind = infer_kind(train_values)
        if kind == "numeric":
            a = [v for v in (parse_number(x) for x in train_values) if v is not None]
            b = [v for v in (parse_number(x) for x in test_values) if v is not None]
            if len(a) >= 20 and len(b) >= 20:
                stat = ks_statistic(a, b)
                if stat == stat:
                    drift.append({"column": column, "metric": "ks", "value": round(stat, 4)})
                    if stat >= drift_error:
                        findings.append(finding(
                            "drift.numeric", "error",
                            "distribution shifted strongly between splits", column,
                            {"ks": round(stat, 4)}))
                    elif stat >= ks_threshold:
                        findings.append(finding(
                            "drift.numeric", "warning",
                            "distribution shifted between splits", column,
                            {"ks": round(stat, 4)}))
        elif kind == "categorical":
            ca = Counter(str(v).strip() for v in train_values if not is_missing(v))
            cb = Counter(str(v).strip() for v in test_values if not is_missing(v))
            if sum(ca.values()) >= 20 and sum(cb.values()) >= 20:
                stat = tvd(ca, sum(ca.values()), cb, sum(cb.values()))
                if stat == stat:
                    drift.append({"column": column, "metric": "tvd", "value": round(stat, 4)})
                    if stat >= drift_error:
                        findings.append(finding(
                            "drift.categorical", "error",
                            "category mix shifted strongly", column,
                            {"tvd": round(stat, 4)}))
                    elif stat >= tvd_threshold:
                        findings.append(finding(
                            "drift.categorical", "warning",
                            "category mix shifted", column,
                            {"tvd": round(stat, 4)}))
    details["drift"] = sorted(drift, key=lambda d: -d["value"])
    return findings, details


# --------------------------------------------------------------------------- #
# Redundancy
# --------------------------------------------------------------------------- #

def redundancy_findings(rows: list[dict], columns: list[str], exclude: set[str],
                        threshold: float = 0.95) -> list[dict]:
    numeric = []
    for column in columns:
        if column in exclude:
            continue
        if infer_kind([row.get(column, "") for row in rows]) == "numeric":
            numeric.append(column)
    findings = []
    for i, first in enumerate(numeric):
        xs = [parse_number(r.get(first, "")) for r in rows]
        for second in numeric[i + 1:]:
            ys = [parse_number(r.get(second, "")) for r in rows]
            pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
            if len(pairs) < 50:
                continue
            correlation = pearson([p[0] for p in pairs], [p[1] for p in pairs])
            if correlation == correlation and abs(correlation) >= threshold:
                findings.append(finding(
                    "feature.multicollinear", "warning",
                    f"near-duplicate numeric features (r={correlation:.3f}): keep one",
                    second, {"with": first, "r": round(correlation, 4)}))
    return findings


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def render_markdown(paths: dict, findings: list[dict], profile: dict[str, dict],
                    details: dict, rows: dict, target: str | None) -> str:
    order = {"error": 0, "warning": 1, "info": 2}
    findings = sorted(findings, key=lambda f: (order.get(f["severity"], 3), f["code"]))
    counts = Counter(f["severity"] for f in findings)
    lines = ["# Data audit", ""]
    for label, path in paths.items():
        lines.append(f"- {label}: `{path}` ({rows[label]} rows)")
    lines.append(f"- checks: {counts.get('error', 0)} errors, "
                 f"{counts.get('warning', 0)} warnings, {counts.get('info', 0)} notes")
    lines.append("")

    lines += ["## Findings", ""]
    if findings:
        lines += ["| severity | code | column | detail |", "| --- | --- | --- | --- |"]
        for item in findings:
            evidence = ""
            if item["evidence"]:
                evidence = ", ".join(f"{k}={v}" for k, v in list(item["evidence"].items())[:3])
            column = item["column"] or "-"
            lines.append(f"| {item['severity']} | {item['code']} | {column} | "
                         f"{item['message']}{(' (' + evidence + ')') if evidence else ''} |")
    else:
        lines.append("No findings.")
    lines.append("")

    lines += ["## Columns", "",
              "| column | kind | missing % | unique | top value (share) |",
              "| --- | --- | --- | --- | --- |"]
    for column, entry in profile.items():
        top = entry["top_values"][0] if entry["top_values"] else None
        top_text = f"`{top['value']}` ({top['share']:.1%})" if top else "-"
        lines.append(f"| {column} | {entry['kind']} | {entry['missing_pct']} | "
                     f"{entry['n_unique']} | {top_text} |")
    lines.append("")

    if details.get("drift"):
        lines += ["## Drift (train vs test)", "", "| column | metric | value |",
                  "| --- | --- | --- |"]
        for item in details["drift"][:10]:
            lines.append(f"| {item['column']} | {item['metric']} | {item['value']} |")
        lines.append("")

    if details.get("group"):
        g = details["group"]
        lines += ["## Group split", "",
                  f"- train groups: {g['train']}, test groups: {g['test']}, "
                  f"shared: {g['overlap']}", ""]
    if details.get("time"):
        t = details["time"]
        lines += ["## Time split", "",
                  f"- train max: {t['train_max']}, test min: {t['test_min']}", ""]

    if target:
        lines += ["## Target", "", f"Target column: `{target}`. "
                  "AUC near 1.0 or near 0.0 for a single feature is a leak, "
                  "not a discovery.", ""]

    lines += ["## Next", "",
              "- Fix every `error` row before training; leaks inflate offline metrics "
              "and vanish in production.",
              "- Re-run this audit on the split you actually train on, not on an "
              "approximation of it.",
              "- Use `split.py` with `--strategy group` or `--strategy time` when the "
              "audit reports overlap.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", default=None)
    parser.add_argument("--target", default=None, help="binary target column")
    parser.add_argument("--id", dest="id_column", default=None)
    parser.add_argument("--group", default=None, help="entity column that must not straddle splits")
    parser.add_argument("--time", dest="time_column", default=None)
    parser.add_argument("--exclude", default="", help="comma-separated columns to skip")
    parser.add_argument("--out", default="audit")
    parser.add_argument("--min-support", type=float, default=0.05)
    parser.add_argument("--auc-threshold", type=float, default=0.95)
    parser.add_argument("--purity-threshold", type=float, default=0.95)
    parser.add_argument("--ks-threshold", type=float, default=0.20)
    parser.add_argument("--tvd-threshold", type=float, default=0.10)
    parser.add_argument("--drift-error", type=float, default=0.30)
    parser.add_argument("--fail-on", choices=["none", "error", "warning"], default="none")
    args = parser.parse_args()

    exclude = {c.strip() for c in args.exclude.split(",") if c.strip()}
    columns, train_rows = load_table(args.train)
    if not columns:
        raise SystemExit(f"{args.train}: no columns found")
    rows = {"train": train_rows}
    paths = {"train": str(Path(args.train).resolve())}

    profile = profile_columns(columns, train_rows)
    known_keys = {key for key in (args.id_column, args.group, args.time_column) if key}
    findings = profile_findings(profile, args.id_column, known_keys)

    target = args.target
    if target and target not in columns:
        raise SystemExit(f"target column `{target}` not in {args.train}")
    if target:
        findings += target_findings(train_rows, columns, target, args.min_support,
                                    args.auc_threshold, args.purity_threshold, exclude)

    findings += redundancy_findings(train_rows, columns,
                                    exclude | ({target} if target else set()))

    details: dict = {}
    if args.test:
        test_columns, test_rows = load_table(args.test)
        if set(test_columns) != set(columns):
            findings.append(finding(
                "schema.column_mismatch", "error",
                "train and test columns differ",
                None, {"only_train": sorted(set(columns) - set(test_columns)),
                       "only_test": sorted(set(test_columns) - set(columns))}))
        rows["test"] = test_rows
        paths["test"] = str(Path(args.test).resolve())
        split_issues, details = split_findings(
            train_rows, test_rows, columns, args.id_column, args.group,
            args.time_column, args.ks_threshold, args.tvd_threshold, args.drift_error)
        findings += split_issues

        if target and args.test:
            train_labels, _ = target_values(train_rows, target)
            test_labels, _ = target_values(test_rows, target)
            train_rate = safe_div(sum(1 for y in train_labels if y == 1),
                                  sum(1 for y in train_labels if y is not None))
            test_rate = safe_div(sum(1 for y in test_labels if y == 1),
                                 sum(1 for y in test_labels if y is not None))
            details["target_rates"] = {"train": round(train_rate, 4),
                                       "test": round(test_rate, 4)}
            if abs(train_rate - test_rate) >= 0.10:
                findings.append(finding(
                    "target.drift", "warning",
                    f"positive rate moves from {train_rate:.1%} to {test_rate:.1%}",
                    target, details["target_rates"]))
    else:
        findings.append(finding("audit.partial", "info",
                                "no --test file: split, drift and duplicate checks skipped"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter(f["severity"] for f in findings)
    payload = {
        "inputs": paths,
        "rows": {k: len(v) for k, v in rows.items()},
        "target": target,
        "findings": findings,
        "summary": {severity: counts.get(severity, 0) for severity in ("error", "warning", "info")},
        "columns": profile,
        "details": details,
    }
    (out_dir / "audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    (out_dir / "audit.md").write_text(
        render_markdown(paths, findings, profile, details,
                        {k: len(v) for k, v in rows.items()}, target),
        encoding="utf-8")

    print(f"errors {counts.get('error', 0)} | warnings {counts.get('warning', 0)} "
          f"| notes {counts.get('info', 0)}")
    for item in sorted(findings, key=lambda f: {"error": 0, "warning": 1, "info": 2}[f["severity"]]):
        if item["severity"] == "info":
            continue
        column = f" [{item['column']}]" if item["column"] else ""
        print(f"  {item['severity']:<7} {item['code']}{column}: {item['message']}")
    print(f"-> {out_dir / 'audit.md'}")
    print(f"-> {out_dir / 'audit.json'}")

    if args.fail_on == "error" and counts.get("error", 0):
        return 1
    if args.fail_on == "warning" and (counts.get("warning", 0) or counts.get("error", 0)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
