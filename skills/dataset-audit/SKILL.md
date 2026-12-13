---
name: dataset-audit
description: Use when auditing a tabular dataset before training - CSV/JSONL model inputs, a train/test pair, or an upcoming split. Detects data leakage (target leakage, missingness leakage), near-unique id columns, duplicate rows across splits, group and time overlap, feature drift, constant columns and multicollinearity, and creates leak-free random, stratified, group or time splits with self-verification. Also use when a model scores far better offline than in production, or when a "great" feature turns out to be unavailable at prediction time.
---

# Data audit

Most models that fail in production were never wrong about the math. The dataset
was wrong: a column that exists only after the outcome, an id that is unique per
row, the same customer in train and test, a shifted test period. This skill finds
those defects mechanically and produces a split that you can defend.

## When to use

- Before the first training run on a new table.
- Before reporting offline metrics that will be compared to production.
- When a feature has suspiciously high importance.
- When choosing between random, stratified, group and time splits.
- When retraining on a new data snapshot and the old test set looks stale.

## When not to use

- Image/audio datasets with no tabular targets -> check the dataset loader first.
- Model quality itself (metrics, calibration) -> `model-evaluation`.
- Annotation consistency -> `data-labeling` (planned in this repo).

## Quickstart

```bash
cd <skill-dir>   # the folder containing this SKILL.md

# demo data with known defects (deterministic)
python examples/make_example.py

# full audit of the train/test pair
python scripts/audit.py --train examples/train.csv --test examples/test.csv \
    --target churn --id account_id --group customer_id --time signup_date

# leak-free split with self-checks (exit 1 if a check fails)
python scripts/split.py --input examples/train.csv --target churn \
    --strategy group --group customer_id --out examples/split
```

Verified on the demo:

```
errors 8 | warnings 3 | notes 1
  error leakage.single_feature_auc [is_active]
  error leakage.missingness [churn_reason]
  error leakage.missingness [cancel_date]
  error leakage.temporal_overlap [signup_date]
  error leakage.group_overlap [customer_id]       58 entities in both splits
  error duplicate.across_splits                   5 identical rows
  error drift.numeric [monthly_charges]           KS=0.410
  error drift.numeric [avg_monthly_charge]        KS=0.408
```

`audit.py` writes `audit.md` and `audit.json`; `--fail-on error` turns findings
into a non-zero exit code for CI.

## Red flags and what they mean

| Code | Signal | Action |
| --- | --- | --- |
| `leakage.single_feature_auc` | one numeric feature gets AUC >= 0.95 (or <= 0.05) | drop it or prove it is available at prediction time |
| `leakage.single_feature_purity` | categories map almost 1:1 to the label | usually a post-hoc field (`reason`, `status_after`) |
| `leakage.missingness` | field filled for one class only (>= 50pp difference) | the fact that a value exists is the label; drop it |
| `leakage.group_overlap` | same entity in train and test | `split.py --strategy group` |
| `leakage.temporal_overlap` | test starts before train ends | `split.py --strategy time`, or shift the window |
| `duplicate.across_splits` | identical rows in both splits | deduplicate before splitting |
| `duplicate.within_train` | duplicated rows in train | deduplicate: they double the weight of one example |
| `drift.numeric` / `drift.categorical` | KS >= 0.20 / TVD >= 0.10 | re-check the split, or accept and monitor |
| `column.id_like` | unique ratio >= 0.98 on an integer or string key | exclude from features, keep as a join key |
| `column.high_cardinality` | 50+ categories, mostly unique | target encoding with CV, or drop |
| `column.constant` / `near_constant` | one value covers >= 99% | drop |
| `feature.multicollinear` | r >= 0.95 between two features | keep one; linear models will thank you |
| `column.suspicious_name` | `*_reason`, `cancel_*`, `final`, `post_*` | manually verify the timestamp |
| `target.small_class` / `target.imbalance` | minority class < 20 rows, rate < 5% or > 95% | leakage tests are noisy; get more data |

Severity is deliberate: `error` = do not train until resolved, `warning` =
investigate, `info` = context. A warning is not permission to ignore it.

## Workflow

```
1. Profile      what columns exist, types, missingness, cardinality
2. Leak check   single-feature power, missingness, names, ids
3. Split check  duplicates, groups, time, target drift
4. Choose split random | stratified | group | time (see below)
5. Re-audit     run the same checks on the split you will actually train on
6. Freeze       store the split files + audit.json alongside the model
```

Step 5 is the one people skip. A leak-free source file can still produce a leaky
split, and the audit is cheap enough to run twice.

## Choosing a split

| Situation | Strategy | Why |
| --- | --- | --- |
| i.i.d. rows, no entities, no time | `random` | simplest defensible baseline |
| imbalanced classification | `stratified` | keeps the positive rate in every split |
| repeated entities (users, patients, devices) | `group` | the model must generalise to unseen entities |
| temporal data, forecasting, drift | `time` | train on the past, test on the future |
| both entities and time | `group-time` | groups are assigned whole, ordered by their latest timestamp |

`split.py` verifies every strategy and fails loudly:

```
strategy group | train 277, val 41, test 82
  [ok  ] row_conservation: 400 of 400 rows kept
  [ok  ] duplicate_rows_across_splits: 0 identical rows shared between splits
  [warn] target_rate: train 21.7%, val 34.1%, test 25.6% (max deviation 10.4%)
  [ok  ] group_overlap: 0 entities in more than one split
```

A `warn` on `target_rate` under `--strategy group` is expected: group splits cannot
also control class balance. The right response is to note it, not to shuffle rows.

`--strategy group-time` keeps entities whole and puts the latest groups into test.
Row-level time order is only approximate because a group can span months; the
report says so instead of claiming a clean cut. Rows with an unparsable date make
both time strategies fail the `undated_rows` check - fix the dates or accept an
explicitly untimed split.

## Reading the numbers

- **AUC near 0 is as bad as AUC near 1.** It means the feature is a perfect
  inverse predictor, which is still a leak (`is_active = 1 - churn`).
- **AUC is computed on labelled rows only.** With fewer than 20 positives the
  estimate is noise; the audit says so instead of pretending.
- **Missingness difference >= 50pp** is the classic "field exists only after the
  outcome" signature. Do not impute it away; the missingness *is* the leak.
- **Purity** uses a minimum support of 5% per category, so a single record with a
  unique category cannot trigger it.
- **KS** compares empirical CDFs; with a 100-row test set, values up to ~0.15 are
  ordinary sampling noise. **TVD** is the categorical analogue.
- **Multicollinearity is a warning, not a bug.** Tree models tolerate it; linear
  models and coefficient interpretation do not.

## Leakage taxonomy

1. **Target leakage** - the feature is a consequence of the label (`churn_reason`,
   `cancel_date`, `is_active`).
2. **Split leakage** - the same row or entity appears on both sides.
3. **Temporal leakage** - the model sees the future (train window overlaps test).
4. **Group leakage** - the same user/patient/device in train and test.
5. **Preprocessing leakage** - scalers, encoders, imputers or target encodings
   fitted on train+test. Not visible in the table; fix it in the pipeline:
   `fit` on train only, `transform` the rest.
6. **Duplicate leakage** - the same record collected twice with small edits.
   Exact matching will miss it; check near-duplicates with MinHash
   (`synthetic-data-generation` ships an implementation).

## Fix order

1. Drop leaky columns (`is_active`, `churn_reason`, `cancel_date`).
2. Drop constants and true duplicates.
3. Pick the split strategy and regenerate the split.
4. Re-run the audit on the new split; expect errors to disappear, not move.
5. Only then tune the model. Numbers obtained before step 4 are not evidence.

## Limitations

- Reads CSV and JSONL; Parquet needs an extra dependency and is out of scope.
- Binary targets only for AUC/purity checks; multiclass needs per-class one-vs-rest.
- Drift is a two-sample comparison, not a statistical test with p-values.
- It cannot know whether a feature is available at prediction time. That question
  is answered by the data contract, not by this script.

## Acceptance checklist

- [ ] `audit.py --fail-on error` exits 0 on the final split
- [ ] No id-like column in the feature list
- [ ] No column filled only for one class
- [ ] Zero shared entities and zero identical rows across splits
- [ ] Time order verified when the data has a timestamp
- [ ] Drift warnings explained (accepted on purpose or the split changed)
- [ ] `split_report.json` and `audit.json` stored with the model
