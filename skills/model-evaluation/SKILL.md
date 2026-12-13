---
name: model-evaluation
description: Use when evaluating a trained model before shipping - choosing metrics for imbalanced or ranking tasks, picking a decision threshold, checking probability calibration (ECE, Brier, reliability), building bootstrap confidence intervals, comparing two models on the same rows with a paired bootstrap, analysing slices that underperform, or gating a release on metric thresholds. Covers binary classification and regression on predictions stored as CSV/JSONL, with runnable evaluate.py and calibrate.py.
---

# Model evaluation

A single AUC number is not an evaluation. It hides whether the probabilities are
honest, which operating point the product will actually use, which segment the
model fails on, and whether the improvement over the previous model is real.
This skill covers those four questions with code that produces evidence.

## When to use

- Before shipping a model, or before quoting a metric in a review.
- When choosing a threshold for a product decision (block, rank, alert, review).
- When probabilities feed a decision or are shown to users.
- When comparing a new model against the one in production.
- When an average metric looks fine but a segment is broken.

## When not to use

- Dataset defects before training -> `dataset-audit`.
- Loss curves and convergence -> `training-debugging` (planned in this repo).
- Building a test set or annotation guidelines -> `data-labeling` (planned).

## Quickstart

```bash
cd <skill-dir>   # the folder containing this SKILL.md

# demo predictions with known problems
python examples/make_example.py

# classification: ranking, calibration, threshold, slices, CI
python scripts/evaluate.py --input examples/predictions.csv \
    --y-col y_true --score-col y_score --slice plan --slice country

# regression
python scripts/evaluate.py --input examples/regression.csv --task regression \
    --y-col y_true --pred-col y_pred --slice segment

# calibration on a dedicated fit set
python scripts/calibrate.py --input examples/predictions.csv \
    --fit-file examples/calibration.csv --out examples/calibrated

# compare against the incumbent and gate the release
python scripts/evaluate.py --input examples/predictions.csv \
    --compare examples/predictions.csv --compare-score-col y_score_baseline \
    --gate "auc>=0.75" --gate "ece<=0.08"
```

Verified on the demo (2000 rows, 25.9% positives):

```
AUC 0.7594 | AP 0.4829 | ECE 0.1423 | threshold 0.1827
precision 0.4814 | recall 0.6486 | F1 0.5526
warning: slice plan=premium: AUC 0.66 vs overall 0.76 (gap -0.10)

calibration (Platt, fit on 1200 separate rows):
  raw        Brier 0.1901 | logloss 0.9329 | ECE 0.1423
  calibrated Brier 0.1688 | logloss 0.5403 | ECE 0.0487
```

## Start from the decision, not the metric

| The product decides | Primary metric | Threshold matters |
| --- | --- | --- |
| rank a queue (no fixed cutoff) | ROC-AUC, PR-AUC | no |
| flag at a fixed capacity | precision at k, recall at k | yes |
| block a risky action | recall at fixed precision | yes |
| show a probability to a human | Brier, log loss, ECE | no |
| compare two models | paired bootstrap on the primary metric | as configured |
| regression | MAE or RMSE (pick by cost of error), R2 for context | no |

Accuracy on a 5% positive rate is a trap: predicting "no" forever scores 95%.
Use AP/PR-AUC and per-class precision/recall instead.

## Four questions, in order

**1. Does it rank?** ROC-AUC (threshold-free, class-balanced) and PR-AUC (focuses
on the positive class, honest under imbalance). Report the confidence interval:
0.76 with CI 0.74-0.78 is a different claim than 0.76 alone.

**2. Are the probabilities real?** Brier and log loss combine calibration and
resolution; ECE isolates calibration. The reliability table shows *where* it is
wrong: overconfidence at high scores is the usual pattern and it is fixable with
`calibrate.py` without touching the model.

**3. What happens at the operating point?** Pick the threshold from the curve,
not from habit:

```bash
--select f1                       # balanced errors
--select fbeta --beta 2           # recall-heavy (missing a case costs more)
--select precision --target 0.90  # highest recall with >= 90% precision
--select recall --target 0.95     # highest precision with >= 95% recall
--select youden                   # recall + specificity - 1
--threshold 0.5                   # only when 0.5 is a real requirement
```

If the requested constraint cannot be met, the tool says so, prints a warning and
records `threshold_note` in `metrics.json`; it still shows the best available
point, so do not read the result as a satisfied constraint.

Report 2-3 operating points in the review. One threshold hides the trade-off that
the product owner is actually deciding.

**4. Where does it fail?** Slice by segment, cohort, device, country. The tool
warns when a slice's AUC is 0.10 below overall or its F1 differs by 0.15, and
separately when the slice is too small (< 50 rows) to trust. In the demo,
`plan=premium` loses 0.10 AUC: that is a data or feature problem for that
segment, not a tuning problem.

## Calibration

```bash
python scripts/calibrate.py --input eval.csv --fit-file calibration.csv \
    --method platt          # default: two parameters, stable on small samples
python scripts/calibrate.py ... --method isotonic   # flexible, needs more data
```

Rules that keep the result honest:

1. **Fit and evaluate on different rows.** The script splits the input if no
   `--fit-file` is given and says so in the report. Reusing rows guarantees an
   improvement that does not exist.
2. **Calibration must not change ranking.** AUC should stay the same to 3
   decimals (isotonic is a monotone map). If it moved, the score direction is
   inverted or the fit is unstable.
3. **Isotonic is Laplace-smoothed** in this implementation: raw PAV returns exact
   0/1 steps, which destroys log loss on unseen rows.
4. **Pick the method by held-out performance, not by which looks nicer.** Platt
   is the safe default; isotonic wins with tens of thousands of rows.
5. **Recalibrate after distribution shift.** A calibrator fitted on last quarter's
   scores is a historical document.

## Confidence intervals and model comparison

`--bootstrap 500` resamples rows with replacement and reports percentile CIs.
It answers "how much of this number is sampling noise".

Use `--compare` with a second prediction file, aligned row-for-row:

```
delta (A-B): +0.0498 [+0.0218, +0.0776]
share of resamples where A beats B: 100.0%
```

Read it as: on these rows, the ranking improvement is positive and the interval
excludes zero. The share of wins is not a p-value; do not report it as one. Both
files must contain the same rows in the same order with the same target - the
tool refuses otherwise.

For regression the comparison is built in as well:

```bash
python scripts/evaluate.py --input new.csv --task regression --y-col y     --pred-col pred --compare old.csv --compare-pred-col pred
```

The delta is `MAE(A) - MAE(B)`, so a negative value means the new file is better;
the share of wins accounts for that direction. Both files must align row-for-row.

## Regression specifics

- **MAE** is the average absolute cost; **RMSE** punishes large errors more. Pick
  the one that matches the product's cost function, report the other for context.
- **Bias** (mean error) shows systematic over/under-prediction; in the demo it is
  +8.64 on a mean price near 137, and that is a model defect, not noise.
- **MAPE** explodes near zero and is undefined at zero; it is reported only when
  the target has no zeros.
- **R2** is relative to the mean predictor of *this sample*; it is not comparable
  across datasets or splits.
- Look at the worst 10 errors: a cluster of them usually reveals missing features
  or label errors.

## Gating a release

```bash
python scripts/evaluate.py --input predictions.csv --y-col y --score-col s \
    --gate "auc>=0.75" --gate "f1>=0.55" --gate "ece<=0.08"
```

Exits 1 when a gate fails, so CI blocks the release instead of a human noticing
later. Gates belong in the evaluation script, not in a wiki page.

## Common mistakes

| Mistake | Consequence | Fix |
| --- | --- | --- |
| Accuracy on imbalanced data | looks great, model is useless | AP, per-class recall |
| AUC as "model quality" | silent miscalibration | add Brier/ECE/reliability |
| Threshold fixed at 0.5 | suboptimal precision/recall | choose from the curve |
| One split, one seed | CIs that hide noise | bootstrap, repeated splits |
| Comparing on different rows | meaningless delta | same file, paired bootstrap |
| Tuning on the test set | optimistic, unrepeatable | a validation set for tuning |
| Reporting the best of 20 configs | winner's curse | report the CI, pre-register |
| Slices ignored | segment failure in production | slice every report |
| Unknown label values | silently counted as negatives | the tool rejects them; map with `--positive-label` / `--negative-label` |

## Acceptance checklist

- [ ] Primary metric matches the product decision
- [ ] Confidence interval reported for the primary metric
- [ ] Calibration checked; ECE and Brier reported when probabilities are used
- [ ] Threshold selected explicitly with its precision/recall trade-off
- [ ] Slices reviewed; small slices marked, not over-interpreted
- [ ] Previous model compared on the same rows (paired bootstrap)
- [ ] Gates encoded in the command, and the command runs in CI
- [ ] `metrics.json` stored with the model version
