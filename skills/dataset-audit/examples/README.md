# Examples

A churn table with the defects that actually reach production, generated
deterministically (seed 7).

```bash
cd examples
python make_example.py          # writes train.csv (400 rows) and test.csv (100)
```

## What is wrong with this data

| Column | Defect |
| --- | --- |
| `account_id` | near-unique identifier |
| `is_active` | exact inverse of the target |
| `churn_reason` | filled only for churned customers |
| `cancel_date` | same, and it is a future timestamp |
| `data_source` | constant `crm` |
| `customer_id` | several rows per customer, shared across splits |
| 5 test rows | exact copies of train rows |
| `monthly_charges` | shifted +35% in test |
| `avg_monthly_charge` | r = 0.997 with `monthly_charges` |
| `signup_date` | same range in both splits |

## Audit

```bash
python ../scripts/audit.py --train train.csv --test test.csv \
    --target churn --id account_id --group customer_id --time signup_date
```

Expected: `errors 8 | warnings 3 | notes 1`, including `leakage.missingness` for
`churn_reason` and `cancel_date`, `leakage.single_feature_auc` (AUC 0.0) for
`is_active`, 58 shared customers, 5 duplicated rows and KS = 0.41 drift on
`monthly_charges`.

Useful flags:

```bash
--fail-on error          # CI gate
--out audit/latest       # report directory
--exclude notes,comments # columns irrelevant to the model
--auc-threshold 0.98     # stricter leak definition
```

## Splits

```bash
python ../scripts/split.py --input train.csv --target churn \
    --strategy stratified --out split_stratified

python ../scripts/split.py --input train.csv --target churn \
    --group customer_id --strategy group --out split_group

python ../scripts/split.py --input train.csv --target churn \
    --time signup_date --strategy time --out split_time

python ../scripts/split.py --input train.csv --target churn \
    --group customer_id --time signup_date --strategy group-time --out split_group_time
```

Expected self-checks:

- `stratified`: `group_overlap` is a warning (64 shared customers), rates stay
  within 1.3pp of the overall rate.
- `group`: zero group overlap, class rate moves by 10.4pp - a real trade-off.
- `time`: `train max < test min` holds, but 57 customers still straddle the
  boundary.
- `group-time`: zero shared customers and the latest groups in test; row-level
  order is reported as approximate because groups span months.

No single strategy removes every risk; pick the one matching the deployment
question, then re-run the audit on the result.

## Fixing the leaks

Drop `is_active`, `churn_reason`, `cancel_date`, `data_source`,
`avg_monthly_charge`, then re-run the audit:

```bash
python ../scripts/audit.py --train split_group/train.csv --test split_group/test.csv \
    --target churn --id account_id --group customer_id
```

The target leaks disappear; whatever remains (time overlap, categorical drift)
is structural and must be accepted or handled by a different split.
