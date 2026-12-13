#!/usr/bin/env python3
"""Generate demo predictions for the evaluation skill.

Three files, deterministic (seed 21):

  predictions.csv   binary classification, 2000 rows.
                    Scores are overconfident (shifted logits) and the ranking is
                    weaker on the `premium` plan slice, so the report has
                    something real to find.
  calibration.csv   fresh rows for fitting a calibrator (never reuse eval rows)
  regression.csv    price regression with heteroscedastic noise

Run: python make_example.py [--out .]
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

PLANS = ["basic", "standard", "premium"]
COUNTRIES = ["KZ", "RU", "DE", "US", "PL"]
COUNTRY_EFFECT = {"KZ": 0.1, "RU": 0.0, "DE": -0.2, "US": 0.05, "PL": -0.1}


def sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))


def tenure_band(months: int) -> str:
    if months <= 6:
        return "0-6"
    if months <= 18:
        return "7-18"
    if months <= 36:
        return "19-36"
    return "37+"


def make_classification(rng: random.Random, count: int, noisy_premium: bool) -> list[dict]:
    rows = []
    for index in range(count):
        tenure = rng.randint(1, 48)
        tickets = rng.choices([0, 1, 2, 3, 4, 5, 6], weights=[40, 24, 14, 9, 6, 4, 3])[0]
        plan = rng.choices(PLANS, weights=[45, 35, 20])[0]
        country = rng.choice(COUNTRIES)
        logit = (-0.2 - 0.075 * tenure + 0.38 * tickets
                 + (0.5 if plan == "premium" else 0.0) + COUNTRY_EFFECT[country])
        label = 1 if rng.random() < sigmoid(logit) else 0

        # The deployed model is overconfident: sharpened logits, slight shift.
        score_logit = 2.2 * logit + 0.35
        if noisy_premium and plan == "premium":
            score_logit += rng.gauss(0, 7.0)
        baseline_logit = 0.6 * logit + rng.gauss(0, 0.7)
        rows.append({
            "id": f"row-{index:05d}",
            "y_true": label,
            "y_score": round(sigmoid(score_logit), 6),
            "y_score_baseline": round(sigmoid(baseline_logit), 6),
            "tenure_months": tenure,
            "tenure_band": tenure_band(tenure),
            "plan": plan,
            "country": country,
        })
    return rows


def make_regression(rng: random.Random, count: int) -> list[dict]:
    rows = []
    for index in range(count):
        area = rng.uniform(30, 200)
        rooms = rng.randint(1, 6)
        age = rng.randint(0, 60)
        price = 40 + 25 * rooms + 0.8 * area - 0.4 * age + rng.gauss(0, 18)
        predicted = 0.9 * price + 12 + rng.gauss(0, 8 + area * 0.04)
        band = "small" if area < 80 else ("medium" if area < 140 else "large")
        rows.append({
            "id": f"flat-{index:05d}",
            "y_true": round(price, 2),
            "y_pred": round(predicted, 2),
            "area": round(area, 1),
            "rooms": rooms,
            "age": age,
            "segment": band,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(21)
    predictions = make_classification(rng, 2000, noisy_premium=True)
    calibration = make_classification(rng, 1200, noisy_premium=False)
    regression = make_regression(rng, 1500)

    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "calibration.csv", calibration)
    write_csv(out / "regression.csv", regression)

    rate = sum(row["y_true"] for row in predictions) / len(predictions)
    mean_score = sum(row["y_score"] for row in predictions) / len(predictions)
    print(f"predictions.csv: {len(predictions)} rows, positive rate {rate:.1%}, "
          f"mean score {mean_score:.3f}")
    print(f"calibration.csv: {len(calibration)} rows")
    print(f"regression.csv: {len(regression)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
