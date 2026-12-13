#!/usr/bin/env python3
"""Validate candidate synthetic data before it reaches a training set.

Checks, in the order that matters:

  1. schema        required fields, types, length bounds, allowed labels
  2. banned        boilerplate / refusal / placeholder phrases
  3. pii           emails, phones, card numbers, IBANs
  4. duplicates    MinHash+LSH near-duplicate clusters and exact dupes
  5. contamination n-gram overlap with held-out eval data

Outputs `valid.jsonl`, `rejected.jsonl` (each record annotated with
`_reject_reasons`) and `validation.json` (machine-readable report).
Exits non-zero only with --strict.

Example:
    python validate.py --spec examples/spec.yaml \
        --input examples/out/candidates.jsonl --out-dir examples/out
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    dedup_clusters,
    find_pii,
    load_spec,
    minhash_signature,
    near_duplicate_pairs,
    read_jsonl,
    record_label,
    record_text,
    shingles,
    write_json,
    write_jsonl,
)

HARD = "error"
SOFT = "warning"


def check_schema(record: dict, index: int, spec: dict) -> list[dict]:
    issues = []
    schema = spec.get("schema") or {}
    required = schema.get("required", ["id", "input", "output"])
    labels = spec.get("labels") or []

    for field in required:
        if record.get(field) in (None, "", []):
            # `output` and `label` are interchangeable in candidate files.
            if field in ("output", "label") and record_label(record):
                continue
            issues.append({"code": "schema.missing", "severity": HARD,
                           "message": f"missing required field `{field}`"})

    text = record_text(record)
    if not text.strip():
        issues.append({"code": "schema.empty_input", "severity": HARD,
                       "message": "input is empty"})

    min_chars = int(schema.get("min_input_chars", 3))
    max_chars = int(schema.get("max_input_chars", 4000))
    if len(text) < min_chars:
        issues.append({"code": "schema.input_too_short", "severity": HARD,
                       "message": f"input shorter than {min_chars} chars"})
    if len(text) > max_chars:
        issues.append({"code": "schema.input_too_long", "severity": HARD,
                       "message": f"input longer than {max_chars} chars"})

    output = record.get("output")
    if isinstance(output, str):
        max_out = int(schema.get("max_output_chars", 2000))
        if len(output) > max_out:
            issues.append({"code": "schema.output_too_long", "severity": HARD,
                           "message": f"output longer than {max_out} chars"})
    elif output is None and record_label(record) is None:
        issues.append({"code": "schema.missing", "severity": HARD,
                       "message": "missing `output`"})

    if labels:
        label = record_label(record)
        if label not in labels:
            issues.append({"code": "schema.unknown_label", "severity": HARD,
                           "message": f"label `{label}` not in spec.labels"})
    if "meta" not in record or not isinstance(record.get("meta"), dict):
        issues.append({"code": "schema.missing_provenance", "severity": HARD,
                       "message": "no meta/provenance block; untraceable records are rejected"})
    else:
        meta = record["meta"]
        if meta.get("mutation_effective") is False:
            issues.append({"code": "generation.ineffective_mutation", "severity": SOFT,
                           "message": "candidate is identical to its seed"})
    return issues


def check_banned(text: str, spec: dict) -> list[dict]:
    issues = []
    lowered = re.sub(r"\s+", " ", text.lower())
    for phrase in spec.get("banned_phrases") or []:
        if phrase.lower() in lowered:
            issues.append({"code": "banned.phrase", "severity": HARD,
                           "message": f"banned phrase: {phrase!r}"})
    return issues


def check_pii(text: str, spec: dict) -> list[dict]:
    config = spec.get("pii") or {}
    if config.get("enabled", True) is False:
        return []
    allow = {item.lower() for item in config.get("allow") or []}
    issues = []
    for hit in find_pii(text):
        if hit["value"].lower() in allow:
            continue
        issues.append({"code": f"pii.{hit['type']}", "severity": HARD,
                       "message": f"possible {hit['type']}: {hit['value'][:32]!r}"})
    return issues


def check_contamination(text: str, eval_ngrams: list[set[str]], ngram: int) -> list[dict]:
    text_ngrams = shingles(text, ngram)
    if not text_ngrams:
        return []
    for eval_set in eval_ngrams:
        overlap = text_ngrams & eval_set
        if not overlap:
            continue
        sample = sorted(overlap)[0]
        return [{"code": "decontamination.overlap", "severity": HARD,
                 "message": f"shares {len(overlap)} {ngram}-gram(s) with eval data: {sample!r}"}]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--input", required=True, help="candidates JSONL")
    parser.add_argument("--out-dir", default=None, help="default: directory of --input")
    parser.add_argument("--dedup-threshold", type=float, default=None)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--no-decontamination", action="store_true")
    parser.add_argument("--strict", action="store_true", help="exit 1 when anything was rejected")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    candidates = read_jsonl(Path(args.input))
    if not candidates:
        raise SystemExit(f"{args.input}: no records")
    out_dir = Path(args.out_dir or Path(args.input).parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    dedup_cfg = spec.get("dedup") or {}
    threshold = args.dedup_threshold if args.dedup_threshold is not None else float(dedup_cfg.get("threshold", 0.8))
    shingle_size = int(dedup_cfg.get("shingle", 5))
    use_dedup = not args.no_dedup and dedup_cfg.get("enabled", True) is not False

    dec_cfg = spec.get("decontamination") or {}
    use_decon = not args.no_decontamination and dec_cfg.get("enabled", True) is not False
    ngram = int(dec_cfg.get("ngram", 8))
    eval_ngrams: list[set[str]] = []
    eval_files: list[str] = []
    if use_decon:
        eval_files = list(dec_cfg.get("eval_files") or spec.get("eval_files") or [])
        for path in eval_files:
            records = read_jsonl(Path(path))
            eval_ngrams.append(set().union(*[shingles(record_text(r), ngram) for r in records]) if records else set())

    reasons: dict[int, list[dict]] = {i: [] for i in range(len(candidates))}
    for index, record in enumerate(candidates):
        text = record_text(record)
        reasons[index] += check_schema(record, index, spec)
        reasons[index] += check_banned(text, spec)
        reasons[index] += check_pii(text, spec)
        if use_decon:
            reasons[index] += check_contamination(text, eval_ngrams, ngram)

    exact_seen: dict[str, int] = {}
    duplicate_groups = 0
    duplicate_rejected = 0
    if use_dedup:
        signatures = [minhash_signature(record_text(r), shingle_size) for r in candidates]
        pairs = near_duplicate_pairs(signatures, threshold)
        clusters = dedup_clusters(pairs, len(candidates))
        duplicate_groups = len(clusters)
        for group in clusters:
            keep = group[0]
            for duplicate in group[1:]:
                duplicate_rejected += 1
                reasons[duplicate].append({
                    "code": "dedup.near_duplicate", "severity": HARD,
                    "message": f"near-duplicate of record #{keep} ({candidates[keep].get('id')})",
                })
    for index, record in enumerate(candidates):
        key = re.sub(r"\s+", " ", record_text(record).strip().lower())
        if key in exact_seen:
            if not any(issue["code"].startswith("dedup.") for issue in reasons[index]):
                reasons[index].append({"code": "dedup.exact", "severity": HARD,
                                       "message": f"exact duplicate of record #{exact_seen[key]}"})
        else:
            exact_seen[key] = index

    valid = [r for i, r in enumerate(candidates)
             if not any(issue["severity"] == HARD for issue in reasons[i])]
    rejected = []
    soft_codes: Counter = Counter()
    for index, record in enumerate(candidates):
        hard = [issue for issue in reasons[index] if issue["severity"] == HARD]
        soft_codes.update(issue["code"] for issue in reasons[index] if issue["severity"] != HARD)
        if hard:
            bad = dict(record)
            bad["_reject_reasons"] = hard
            rejected.append(bad)

    label_counts = Counter(record_label(r) or "<none>" for r in valid)
    warnings = []
    balance = spec.get("balance") or {}
    min_per_label = int(balance.get("min_per_label", 0))
    for label, count in label_counts.items():
        if min_per_label and count < min_per_label:
            warnings.append(f"label `{label}` has {count} valid records, below min_per_label={min_per_label}")
    if len(label_counts) > 1:
        ratio = max(label_counts.values()) / max(1, min(label_counts.values()))
        max_ratio = float(balance.get("max_ratio", 0))
        if max_ratio and ratio > max_ratio:
            warnings.append(f"label imbalance ratio {ratio:.2f} exceeds max_ratio={max_ratio}")

    reject_codes = Counter(issue["code"] for record in rejected for issue in record["_reject_reasons"])
    report = {
        "spec": spec.get("_spec_path"),
        "input": str(Path(args.input).resolve()),
        "counts": {"candidates": len(candidates), "valid": len(valid),
                   "rejected": len(rejected), "unique_labels": len(label_counts)},
        "labels": dict(sorted(label_counts.items())),
        "reject_codes": dict(sorted(reject_codes.items())),
        "warning_codes": dict(sorted(soft_codes.items())),
        "warnings": warnings,
        "checks": {
            "dedup": {"enabled": use_dedup, "threshold": threshold, "shingle": shingle_size,
                      "duplicate_groups": duplicate_groups, "rejected_as_near_duplicate": duplicate_rejected},
            "decontamination": {"enabled": use_decon, "ngram": ngram, "eval_files": eval_files},
            "pii": {"enabled": (spec.get("pii") or {}).get("enabled", True)},
        },
        "rejected_ids": [r.get("id") for r in rejected],
    }

    write_jsonl(out_dir / "valid.jsonl", valid)
    write_jsonl(out_dir / "rejected.jsonl", rejected)
    write_json(out_dir / "validation.json", report)

    print(f"candidates {len(candidates)} | valid {len(valid)} | rejected {len(rejected)}")
    for code, count in sorted(reject_codes.items()):
        print(f"  {code}: {count}")
    for code, count in sorted(soft_codes.items()):
        print(f"  warning {code}: {count}")
    for warning in warnings:
        print(f"  warning: {warning}")
    print(f"-> {out_dir / 'valid.jsonl'}")
    print(f"-> {out_dir / 'validation.json'}")
    if args.strict and rejected:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
