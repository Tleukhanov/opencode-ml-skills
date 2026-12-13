#!/usr/bin/env python3
"""Report on dataset quality: balance, diversity, coverage and spot-check.

Writes `report.md` (human), `report.json` (machine) and `spotcheck.md`
(a review sheet with blank verdict columns, sampled evenly across labels).

Example:
    python report.py --spec examples/spec.yaml --input examples/out/valid.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
from itertools import chain

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    TOKEN_RE,
    load_spec,
    read_jsonl,
    record_label,
    record_text,
    shingles,
    write_json,
)


def bars(counts: dict[str, int], width: int = 24) -> list[str]:
    if not counts:
        return ["(empty)"]
    top = max(counts.values())
    lines = []
    for key in sorted(counts, key=lambda k: (-counts[k], k)):
        length = max(1, round(counts[key] / top * width)) if counts[key] else 0
        lines.append(f"| {key} | {counts[key]} | {'#' * length} |")
    return lines


def distinct_n(texts: list[str], n: int) -> tuple[int, int]:
    total = 0
    unique: set[str] = set()
    for text in texts:
        grams = shingles(text, n)
        total += len(grams)
        unique |= grams
    return len(unique), total


def length_histogram(lengths: list[int]) -> dict[str, int]:
    buckets = [(0, 40), (40, 80), (80, 160), (160, 320), (320, 640), (640, 10**9)]
    histogram = {}
    for low, high in buckets:
        label = f"{low}+" if high == 10**9 else f"{low}-{high}"
        histogram[label] = sum(1 for length in lengths if low <= length < high)
    return histogram


def stratified_sample(records: list[dict], per_label: int) -> list[dict]:
    by_label: dict[str, list[dict]] = {}
    for record in records:
        by_label.setdefault(record_label(record) or "<none>", []).append(record)
    sample: list[dict] = []
    for label in sorted(by_label):
        items = by_label[label]
        step = max(1, len(items) // per_label)
        sample.extend(items[::step][:per_label])
    return sample


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default=None)
    parser.add_argument("--input", required=True, help="valid.jsonl")
    parser.add_argument("--rejected", default=None, help="rejected.jsonl for reject-code stats")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--sample", type=int, default=3, help="spot-check records per label")
    args = parser.parse_args()

    records = read_jsonl(Path(args.input))
    if not records:
        raise SystemExit(f"{args.input}: no records")
    out_dir = Path(args.out_dir or Path(args.input).parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = [record_text(r) for r in records]
    lengths = [len(text) for text in texts]
    labels = Counter(record_label(r) or "<none>" for r in records)

    def meta_counts(field: str) -> dict[str, int]:
        return dict(Counter(str((r.get("meta") or {}).get(field, "unknown")) for r in records))

    tokens = [TOKEN_RE.findall(text.lower()) for text in texts]
    vocab = len(set(chain.from_iterable(tokens)))
    token_total = sum(len(t) for t in tokens)
    distinct_1, total_1 = distinct_n(texts, 1)
    distinct_2, total_2 = distinct_n(texts, 2)
    distinct_3, total_3 = distinct_n(texts, 3)

    label_difficulty: dict[tuple[str, str], int] = Counter(
        (record_label(r) or "<none>", str((r.get("meta") or {}).get("difficulty", "unknown")))
        for r in records
    )

    rejected = read_jsonl(Path(args.rejected)) if args.rejected else []
    reject_codes = Counter(issue["code"] for record in rejected
                           for issue in record.get("_reject_reasons", []))

    summary = {
        "input": str(Path(args.input).resolve()),
        "records": len(records),
        "labels": dict(sorted(labels.items())),
        "generators": meta_counts("generator"),
        "mutations": meta_counts("mutation"),
        "difficulty": meta_counts("difficulty"),
        "length_chars": {
            "min": min(lengths), "median": median(lengths),
            "mean": round(mean(lengths), 1), "max": max(lengths),
        },
        "tokens": {"total": token_total, "vocab": vocab,
                   "type_token_ratio": round(vocab / token_total, 4) if token_total else 0},
        "distinct_n": {
            "1": round(distinct_1 / total_1, 4) if total_1 else 0,
            "2": round(distinct_2 / total_2, 4) if total_2 else 0,
            "3": round(distinct_3 / total_3, 4) if total_3 else 0,
        },
        "label_difficulty": {f"{label} / {diff}": count
                             for (label, diff), count in sorted(label_difficulty.items())},
        "rejected": {"records": len(rejected), "codes": dict(sorted(reject_codes.items()))},
    }
    write_json(out_dir / "report.json", summary)

    md = [f"# Data quality report", "",
          f"- Input: `{args.input}`",
          f"- Records: **{len(records)}**",
          f"- Labels: {len(labels)}", "",
          "## Label balance", "", "| label | count | share |", "| --- | --- | --- |"]
    for label, count in sorted(labels.items(), key=lambda kv: (-kv[1], kv[0])):
        md.append(f"| {label} | {count} | {count / len(records):.1%} |")
    md += ["", "## Length (chars)", "", "| bucket | count |", "| --- | --- |"]
    for bucket, count in length_histogram(lengths).items():
        md.append(f"| {bucket} | {count} |")
    md += ["", "## Diversity", "", "| metric | value |", "| --- | --- |",
           f"| tokens | {token_total} |", f"| vocabulary | {vocab} |",
           f"| type-token ratio | {summary['tokens']['type_token_ratio']} |",
           f"| distinct-1 | {summary['distinct_n']['1']} |",
           f"| distinct-2 | {summary['distinct_n']['2']} |",
           f"| distinct-3 | {summary['distinct_n']['3']} |", ""]
    if summary["generators"] != {"unknown": len(records)}:
        md += ["## Generators", "", "| generator | count |", "| --- | --- |"]
        md += [f"| {k} | {v} |" for k, v in sorted(summary["generators"].items())]
        md += ["", "## Mutations", "", "| mutation | count |", "| --- | --- |"]
        md += [f"| {k} | {v} |" for k, v in sorted(summary["mutations"].items())]
        md += ["", "## Coverage: label x difficulty", "", "| label / difficulty | count |", "| --- | --- |"]
        md += [f"| {k} | {v} |" for k, v in summary["label_difficulty"].items()]
        empty = [f"{label} / {diff}" for label in labels
                 for diff in ("easy", "medium", "hard")
                 if (label, diff) not in label_difficulty]
        if empty:
            md += ["", "**Uncovered cells:** " + ", ".join(empty)]
        md.append("")
    if rejected:
        md += ["## Rejected", "", "| code | count |", "| --- | --- |"]
        md += [f"| {k} | {v} |" for k, v in sorted(reject_codes.items())] + [""]

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    sample = stratified_sample(records, args.sample)
    sheet = ["# Spot-check sheet", "",
             "Fill the verdict columns by hand. Target: at least 20 records, "
             "all labels represented. Flag anything below 90% correct.",
             "", "| id | label | text | label correct? | realistic? | notes |",
             "| --- | --- | --- | --- | --- | --- |"]
    for record in sample:
        text = record_text(record).replace("|", "\\|").replace("\n", " ")
        if len(text) > 220:
            text = text[:217] + "..."
        label = (record_label(record) or "").replace("|", "\\|")
        sheet.append(f"| {record.get('id', '?')} | {label} | {text} |  |  |  |")
    (out_dir / "spotcheck.md").write_text("\n".join(sheet) + "\n", encoding="utf-8")

    print("\n".join(md[:40]))
    print(f"\n-> {out_dir / 'report.md'}")
    print(f"-> {out_dir / 'spotcheck.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
