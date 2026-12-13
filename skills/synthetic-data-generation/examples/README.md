# Examples

A tiny, fully offline demo: 4 intents, 12 real seeds, 6 mutation operators.

```bash
cd examples

# 1. offline smoke test (mechanical variants, NOT model output)
python ../scripts/generate.py --spec spec.yaml --mode mock --out out

# 2. validation: schema, PII, banned phrases, dedup, eval contamination
python ../scripts/validate.py --spec spec.yaml --input out/candidates.jsonl

# 3. quality report + human spot-check sheet
python ../scripts/report.py --spec spec.yaml --input out/valid.jsonl

# 4. what a broken batch looks like (PII, duplicates, eval leak, bad labels)
python ../scripts/validate.py --spec spec.yaml --input bad_candidates.jsonl --out-dir out/bad
```

Expected results:

- `out/candidates.jsonl` - 32 records, 8 per label
- `out/valid.jsonl` - all 32 pass
- `out/report.md` - balance 25% per label, distinct-2 around 0.4-0.5
- `out/spotcheck.md` - review sheet to fill by hand- `out/bad/valid.jsonl` - 3 of 10 survive; the rest are rejected for PII,
  duplicates, eval overlap, an empty input, a near-duplicate and an unknown label

Mock variants are mechanical: distinct-2 stays around 0.44, below the 0.5 bar in
`SKILL.md`. That gap is exactly what real model generation is supposed to close -
judge it by running the same report on `--mode endpoint` output.

## Real generation

```bash
export OPENAI_API_KEY=...
python ../scripts/generate.py --spec spec.yaml --mode endpoint \
    --endpoint https://api.openai.com/v1 --model gpt-4.1-mini --n-per-label 40
python ../scripts/validate.py --spec spec.yaml --input out/candidates.jsonl --strict
python ../scripts/report.py --spec spec.yaml --input out/valid.jsonl
```

To fill prompts with an agent instead of an API, use `--mode plan`, then write the
answers into `out/candidates.jsonl` as `{"id": ..., "input": ..., "label": ...}`.
