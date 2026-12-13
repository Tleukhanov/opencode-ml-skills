# Examples

Three deterministic files (seed 21) with realistic evaluation problems.

```bash
cd examples
python make_example.py
```

- `predictions.csv` - 2000 classification rows. Scores are overconfident, the
  `premium` plan slice ranks worse, and a weaker baseline is included.
- `calibration.csv` - 1200 fresh rows for fitting a calibrator (never the eval rows).
- `regression.csv` - 1500 price rows with heteroscedastic noise and a systematic
  positive bias.

## Classification

```bash
python ../scripts/evaluate.py --input predictions.csv \
    --y-col y_true --score-col y_score --slice plan --slice country --slice tenure_band
```

Expected headline: AUC around 0.76, AP around 0.48, ECE around 0.14 (the model is
overconfident), threshold selected for F1 around 0.18, and a warning for
`plan=premium` (AUC about 0.10 below overall).

Useful variations:

```bash
--select recall --target 0.90        # high-recall operating point
--select precision --target 0.60     # high-precision operating point
--threshold 0.5                      # what a naive default would do
--bootstrap 0                        # skip CIs (faster, for a quick look)
```

## Compare with the incumbent

```bash
python ../scripts/evaluate.py --input predictions.csv \
    --compare predictions.csv --compare-score-col y_score_baseline \
    --gate "auc>=0.75"
```

Expected: delta AUC about +0.05 with a CI that excludes zero, and the gate passes.
Lower the gate to `auc>=0.80` to watch it exit 1.

## Calibration

```bash
python ../scripts/calibrate.py --input predictions.csv \
    --fit-file calibration.csv --out calibrated
```

Expected (Platt): Brier 0.190 -> 0.169, log loss 0.933 -> 0.540, ECE 0.142 -> 0.049,
AUC unchanged at 0.759.

```bash
python ../scripts/calibrate.py --input predictions.csv \
    --fit-file calibration.csv --method isotonic --out calibrated_iso
```

Isotonic is Laplace-smoothed here; without smoothing it returns 0/1 steps and log
loss gets worse than the raw scores.

To see why the fit set matters, run calibration with `--fit-frac 0.5` and no
`--fit-file`: the reported improvement is smaller because half the eval rows are
spent on fitting.

## Regression

```bash
python ../scripts/evaluate.py --input regression.csv --task regression \
    --y-col y_true --pred-col y_pred --slice segment
```

Expected: MAE around 12.9, RMSE around 16.3, R2 around 0.93, bias around +8.6.
The bias is the interesting number: the demo model is systematically low, and
no amount of threshold tuning fixes that.
