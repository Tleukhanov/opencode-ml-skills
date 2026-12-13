#!/usr/bin/env python3
"""Run every demo and assert the expected findings and metric ranges.

A pipeline that exits 0 is not evidence that it looked at the data. This script
checks the outputs: the deliberately broken batch must be rejected for the right
reasons, the audit must find the planted leaks, and the evaluation numbers must
stay inside the documented ranges.

Usage: python scripts/check_demos.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
failures: list[str] = []


def run(args: list[str], cwd: Path, expect: int = 0) -> subprocess.CompletedProcess:
    result = subprocess.run([PY, *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != expect:
        tail = (result.stderr or result.stdout).strip().splitlines()[-3:]
        failures.append(f"{' '.join(args[:2])}: exit {result.returncode}, expected {expect} "
                        f"({'; '.join(tail)})")
    return result


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_synthetic() -> None:
    skill = ROOT / "skills" / "synthetic-data-generation"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        run(["scripts/generate.py", "--spec", "examples/spec.yaml",
             "--mode", "mock", "--out", str(out)], skill)
        result = run(["scripts/validate.py", "--spec", "examples/spec.yaml",
                      "--input", str(out / "candidates.jsonl"), "--strict"], skill)
        if result.returncode == 0:
            report = load(out / "validation.json")
            check(report["counts"]["valid"] == 32,
                  f"synthetic: expected 32 valid rows, got {report['counts']['valid']}")
            check(report["counts"]["rejected"] == 0,
                  "synthetic: mock batch should have no rejects")
        run(["scripts/report.py", "--spec", "examples/spec.yaml",
             "--input", str(out / "valid.jsonl")], skill)

        bad_dir = Path(tmp) / "bad"
        run(["scripts/validate.py", "--spec", "examples/spec.yaml",
             "--input", "examples/bad_candidates.jsonl", "--out-dir", str(bad_dir),
             "--strict"], skill, expect=1)
        codes = set(load(bad_dir / "validation.json")["reject_codes"])
        for expected in ("pii.email", "decontamination.overlap", "dedup.near_duplicate",
                         "schema.unknown_label", "banned.phrase"):
            check(expected in codes, f"synthetic: expected reject code {expected}, got {codes}")


def check_audit() -> None:
    skill = ROOT / "skills" / "dataset-audit"
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        run(["examples/make_example.py", "--out", str(data)], skill)

        audit_dir = Path(tmp) / "audit"
        run(["scripts/audit.py", "--train", str(data / "train.csv"),
             "--test", str(data / "test.csv"), "--target", "churn",
             "--id", "account_id", "--group", "customer_id", "--time", "signup_date",
             "--out", str(audit_dir), "--fail-on", "error"], skill, expect=1)
        report = load(audit_dir / "audit.json")
        codes = {finding["code"] for finding in report["findings"]}
        check(report["summary"]["error"] >= 7,
              f"audit: expected at least 7 errors, got {report['summary']['error']}")
        for expected in ("leakage.missingness", "leakage.group_overlap",
                         "duplicate.across_splits", "leakage.temporal_overlap",
                         "leakage.single_feature_auc", "drift.numeric"):
            check(expected in codes, f"audit: expected finding {expected}, got {sorted(codes)}")

        split_dir = Path(tmp) / "split"
        run(["scripts/split.py", "--input", str(data / "train.csv"), "--target", "churn",
             "--group", "customer_id", "--time", "signup_date",
             "--strategy", "group-time", "--out", str(split_dir)], skill)
        split = load(split_dir / "split_report.json")
        checks = {entry["check"]: entry for entry in split["checks"]}
        check(checks["row_conservation"]["ok"], "split: rows were lost")
        check(checks["group_overlap"]["ok"], "split: entities straddle splits")
        check(checks["undated_rows"]["ok"], "split: undated rows were placed blindly")


def check_evaluation() -> None:
    skill = ROOT / "skills" / "model-evaluation"
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        run(["examples/make_example.py", "--out", str(data)], skill)

        eval_dir = Path(tmp) / "eval"
        run(["scripts/evaluate.py", "--input", str(data / "predictions.csv"),
             "--slice", "plan", "--out", str(eval_dir), "--bootstrap", "50"], skill)
        metrics = load(eval_dir / "metrics.json")["summary"]
        check(0.70 <= metrics["auc"] <= 0.85, f"eval: AUC out of range ({metrics['auc']})")
        check(metrics["ece"] >= 0.05, "eval: demo should look miscalibrated")
        check(metrics["f1"] > 0.40, f"eval: F1 too low ({metrics['f1']})")
        check(0 < metrics["threshold"] < 1, "eval: threshold outside (0, 1)")

        cal_dir = Path(tmp) / "cal"
        run(["scripts/calibrate.py", "--input", str(data / "predictions.csv"),
             "--fit-file", str(data / "calibration.csv"), "--out", str(cal_dir)], skill)
        calibration = load(cal_dir / "calibration.json")
        check(calibration["calibrated"]["ece"] < calibration["raw"]["ece"],
              "calibration: ECE did not improve")
        check(abs(calibration["calibrated"]["auc"] - calibration["raw"]["auc"]) < 0.01,
              "calibration: AUC changed, the map is not monotone")

        reg_dir = Path(tmp) / "reg"
        run(["scripts/evaluate.py", "--input", str(data / "regression.csv"),
             "--task", "regression", "--out", str(reg_dir), "--bootstrap", "50"], skill)
        regression = load(reg_dir / "metrics.json")["summary"]
        check(0.80 <= regression["r2"] <= 0.98,
              f"regression: R2 out of range ({regression['r2']})")
        check(regression["bias"] > 0, "regression: demo was built with a positive bias")

        gate_dir = Path(tmp) / "gate"
        run(["scripts/evaluate.py", "--input", str(data / "predictions.csv"),
             "--gate", "auc>=0.99", "--out", str(gate_dir), "--bootstrap", "0"],
            skill, expect=1)


def main() -> int:
    check_synthetic()
    check_audit()
    check_evaluation()

    if failures:
        for failure in failures:
            print(f"FAIL  {failure}")
        print(f"\n{len(failures)} failure(s)")
        return 1
    print("all demo checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
