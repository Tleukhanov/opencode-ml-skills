#!/usr/bin/env python3
"""Generate the demo dataset for the audit and split examples.

Deterministic (seed 7). The data is synthetic, but the defects are the ones
found in real projects:

  * `account_id`      near-unique identifier
  * `is_active`       perfect reverse predictor of churn
  * `churn_reason`    filled only when the customer churned (missingness leak)
  * `cancel_date`     same, plus a future timestamp
  * `data_source`     constant column
  * `customer_id`     several rows per customer, straddling train/test
  * 5 test rows       exact copies of train rows
  * `monthly_charges` shifted upward in test (drift)
  * `avg_monthly_charge` almost identical to `monthly_charges`
  * `signup_date`     same range in both splits (time overlap)

Run: python make_example.py [--out .]
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

CUSTOMERS = 380
TRAIN_ROWS = 400
TEST_ROWS = 100
PLANS = ["basic", "standard", "premium"]
COUNTRIES = ["KZ", "RU", "DE", "US", "PL"]
REASONS = ["price", "moved", "support", "other"]
START = date(2024, 1, 1)


def make_rows(rng: random.Random, count: int, drift: float) -> list[dict]:
    rows = []
    for _ in range(count):
        customer = rng.randint(1, CUSTOMERS)
        tenure = rng.randint(1, 48)
        monthly = round(rng.uniform(20, 120) * drift + (10 if drift > 1 else 0), 2)
        total = round(tenure * monthly * rng.uniform(0.95, 1.05), 2)
        tickets = rng.choices([0, 1, 2, 3, 4, 5, 6, 7, 8],
                              weights=[38, 24, 15, 9, 6, 4, 2, 1, 1])[0]
        plan = rng.choices(PLANS, weights=[45, 35, 20])[0]
        country = rng.choice(COUNTRIES)
        trial = rng.randint(0, 30)
        signup = START + timedelta(days=rng.randint(0, 700))

        score = (-0.045 * tenure + 0.16 * tickets
                 + (-0.35 if plan == "premium" else 0.0)
                 + rng.gauss(0, 0.45))
        rows.append({
            "customer_id": f"C{customer:04d}",
            "account_id": "",
            "signup_date": signup.isoformat(),
            "tenure_months": tenure,
            "plan": plan,
            "country": country,
            "monthly_charges": monthly,
            "total_charges": total,
            "avg_monthly_charge": round(total / tenure, 2),
            "support_tickets": tickets,
            "trial_days_left": trial,
            "_score": score,
        })
    return rows


def assign_churn(rows: list[dict], rate: float, rng: random.Random) -> None:
    ordered = sorted(rows, key=lambda r: r["_score"])
    cut = int(len(ordered) * (1 - rate))
    churned = {id(row) for row in ordered[cut:]}
    for index, row in enumerate(rows, 1):
        row["account_id"] = f"ACC-{index:05d}"
        row["churn"] = 1 if id(row) in churned else 0
        row["is_active"] = 1 - row["churn"]
        row["data_source"] = "crm"
        if row["churn"]:
            row["churn_reason"] = rng.choice(REASONS)
            cancel = date.fromisoformat(row["signup_date"]) + timedelta(days=30 * row["tenure_months"])
            row["cancel_date"] = cancel.isoformat()
        else:
            row["churn_reason"] = ""
            row["cancel_date"] = ""
    for row in rows:
        row.pop("_score", None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(7)
    rows = make_rows(rng, TRAIN_ROWS + TEST_ROWS, drift=1.0)
    assign_churn(rows, rate=0.23, rng=rng)

    rng.shuffle(rows)
    train, test = rows[:TRAIN_ROWS], rows[TRAIN_ROWS:]

    # Drift: test customers are charged more.
    for row in test:
        row["monthly_charges"] = round(row["monthly_charges"] * 1.35 + 10, 2)
        row["total_charges"] = round(row["tenure_months"] * row["monthly_charges"], 2)
        row["avg_monthly_charge"] = round(row["total_charges"] / row["tenure_months"], 2)

    # Leak: five test rows are exact copies of train rows.
    for index in range(5):
        test[index] = dict(train[index])

    columns = ["customer_id", "account_id", "signup_date", "tenure_months", "plan",
               "country", "monthly_charges", "total_charges", "avg_monthly_charge",
               "support_tickets", "trial_days_left", "is_active", "data_source",
               "churn_reason", "cancel_date", "churn"]
    for name, part in (("train.csv", train), ("test.csv", test)):
        with (out / name).open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for row in part:
                writer.writerow({key: row.get(key, "") for key in columns})
        churn_rate = sum(r["churn"] for r in part) / len(part)
        print(f"{name}: {len(part)} rows, churn {churn_rate:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
