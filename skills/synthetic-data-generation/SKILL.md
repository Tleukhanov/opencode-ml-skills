---
name: synthetic-data-generation
description: Synthetic data generation (SDG) and augmentation for ML/LLM training. Use when generating, augmenting, or curating a synthetic training dataset - classification data, extraction/instruction pairs, or filling rare slices. Also use when an existing synthetic dataset looks repetitive, label-imbalanced, contaminated against the eval set, or impossible to trust, when writing a dataset spec/QA report, and when the agent must produce training data with verifiable quality instead of one-shot "generate 100 examples" prompts.
---

# Synthetic data generation

Synthetic data fails in predictable ways: the model paraphrases the prompt, every row
looks the same, labels drift, the test set leaks in, and nobody measured any of it.
This skill replaces "generate 100 examples" with a pipeline that has a plan, a
verifier, a dedup step, a contamination check and a report you can show someone.

## When to use

- You need training data for classification, extraction, instruction tuning or DPO.
- A dataset exists but is repetitive, imbalanced, or its provenance is unclear.
- You must prove the data is clean before it touches a fine-tune.
- You are filling under-represented slices instead of collecting more raw data.

## When not to use

- Real labelled data already exists and only needs cleaning -> `dataset-curation`
  (planned in this repo).
- The bottleneck is annotation guidelines, not generation -> `data-labeling` (planned).
- No evaluation set exists yet: build one first, otherwise every claim about
  "better data" is unmeasurable.

## Non-negotiables

1. **Eval data is sacred.** Run decontamination before any quality claim. A dataset
   that leaks the eval set makes results meaningless.
2. **Provenance on every record.** Seed, operator, generator, date and license are
   written into `meta`. Untraceable rows get dropped.
3. **No verbatim seed copies.** A candidate equal to its seed is a failure, not a
   data point (the tooling flags `mutation_effective: false`).
4. **Human spot-check.** At least 20 records read by a person, all labels covered.
   Automated judges are evidence of *scale*, not of *correctness*.
5. **Mock mode is a smoke test.** `--mode mock` proves the pipeline runs; never ship
   its output as "model-generated" data.

## Workflow

```
0. Write the spec         spec.yaml from templates/spec.yaml
1. Prepare seeds          real, diverse, per-label examples (JSONL)
2. Plan                   generate.py --mode plan  -> requests.jsonl
3. Generate               any model fills the prompts -> candidates.jsonl
4. Validate               validate.py -> valid.jsonl / rejected.jsonl
5. Report                 report.py -> report.md / spotcheck.md
6. Spot-check             a human reads spotcheck.md and fills verdicts
7. Iterate                fix the weak axis, regenerate only that slice
```

Steps 0-5 are scripted; step 6 is the part that cannot be automated away.

## Quickstart

```bash
cd <skill-dir>   # the folder containing this SKILL.md

# offline smoke test of the whole pipeline
python scripts/generate.py --spec examples/spec.yaml --mode mock --out examples/out
python scripts/validate.py --spec examples/spec.yaml --input examples/out/candidates.jsonl
python scripts/report.py   --spec examples/spec.yaml --input examples/out/valid.jsonl

# real generation against any OpenAI-compatible endpoint
export OPENAI_API_KEY=...
python scripts/generate.py --spec my/spec.yaml --mode endpoint \
    --endpoint https://api.openai.com/v1 --model gpt-4.1-mini --out my/out

# plan-only: hand the prompts to an agent, then drop answers into candidates.jsonl
python scripts/generate.py --spec my/spec.yaml --mode plan --out my/out
```

Only the standard library is required; `pyyaml` is needed for YAML specs
(`pip install pyyaml`), JSON specs work without it.

## Evidence to check, in this order

| Axis | Question | Signal in `report.json` / `validation.json` |
| --- | --- | --- |
| Schema | Can the record be consumed? | `reject_codes` empty of `schema.*` |
| PII | Is any real person exposed? | `reject_codes` empty of `pii.*` |
| Duplicates | Is it one sentence rephrased 50 times? | `dedup.rejected_as_near_duplicate` |
| Contamination | Did eval data leak? | no `decontamination.overlap` |
| Balance | Are rare labels represented? | label share, `max_ratio` |
| Diversity | Is vocabulary collapsing? | `distinct-2`, `distinct-3`, TTR |
| Coverage | Are slices missing? | `label_difficulty` gaps |
| Truth | Are labels correct? | spot-check sheet, judge agreement |

Starting heuristic, not a standard: zero hard rejects, distinct-2 >= 0.5 for
short messages, no uncovered label x difficulty cell, spot-check >= 90% label
correctness on 20+ records. Calibrate the numbers on your own data and treat them
as tripwires, not targets to game.

## Spec (the whole contract)

`templates/spec.yaml` is the annotated starting point. Fields that matter:

| Field | Meaning |
| --- | --- |
| `seeds` | JSONL of real examples with `input` and `label` |
| `labels` | Round-robin generation order; also the allowed label set |
| `n_per_label` | Plan size per label (the main cost knob) |
| `mutations` | Operators assigned round-robin: `paraphrase`, `entity_swap`, `context_perturb`, `constraint_perturb`, `register_shift`, `shorten` |
| `generation.*` | System prompt and user template with `{label} {locale} {difficulty} {mutation} {seed_input}` |
| `schema` | Required fields and length bounds |
| `banned_phrases` | Boilerplate, refusals, `TODO`, unrendered `{{` |
| `pii` | Detection toggle and an allow-list of safe values |
| `dedup` | Jaccard threshold on word shingles |
| `decontamination` | Held-out eval files and n-gram size |
| `balance` | `min_per_label`, `max_ratio` |

## Record format

Canonical (what the scripts read and write):

```json
{
  "id": "sdg-0007",
  "input": "The app crashes when I upload a photo",
  "output": "technical",
  "label": "technical",
  "meta": {
    "label": "technical",
    "seed_id": "seed-technical-01",
    "mutation": "entity_swap",
    "difficulty": "medium",
    "generator": "endpoint:gpt-4.1-mini",
    "provenance": {"source": "synthetic", "created": "2026-12-13", "spec": "spec.yaml", "license": "CC-BY-4.0"}
  }
}
```

Candidate files may use `label` instead of `output`; `input` may also be a chat
list (`[{"role": "user", "content": "..."}]`). Preference (DPO) data is **not**
generated by these scripts: the plan prompt produces a single target per item.
For preference pairs, write your own prompt that returns `chosen`/`rejected` and
extend `check_schema` before using this pipeline.

## Scripts

| Script | Purpose | Key flags |
| --- | --- | --- |
| `scripts/generate.py` | Plan, endpoint generation, offline mock | `--mode plan\|endpoint\|mock`, `--n-per-label`, `--limit`, `--model` |
| `scripts/validate.py` | Schema, PII, banned phrases, dedup, contamination | `--dedup-threshold`, `--no-dedup`, `--strict` |
| `scripts/report.py` | Balance, diversity, coverage, spot-check sheet | `--sample 3`, `--rejected` |

`validate.py --strict` exits 1 when anything was hard-rejected, so it fits CI.
`--mode plan` is the cheapest path: it emits prompts, an agent or a batch job fills
them, and the answers go into `candidates.jsonl` unchanged.

## Quality levers, cheapest first

1. **Seed coverage** - one seed per slice, not one per label.
2. **Operators** - change what the *problem* is, not just the wording
   (`constraint_perturb` adds requirements, `entity_swap` moves entities).
3. **Verifiers** - run a checker per record: unit tests for code, arithmetic for
   numbers, JSON Schema for structured output, label keyword rules for text.
4. **Judges** - a rubric-scored judge on a sample (`rubric.md`), always paired with
   human verdicts on the same sample.
5. **Dedup** - MinHash on word shingles catches paraphrases that exact match misses.
6. **Decontamination** - n-gram overlap with the eval set, checked on every batch.
7. **Hard negatives** - near-miss labels (refund vs billing) usually teach more
   than additional easy positives; measure the effect on your eval set instead of
   assuming a multiplier.
8. **Label-noise model** - if a judge says 8% of labels are wrong, budget for the
   review instead of pretending the number is zero.

## Rubric

`rubric.md` holds the judge prompt and 1-5 anchors per dimension: label
correctness, realism, diversity, difficulty fit, safety, format. Judge on a
stratified sample, report agreement with the human spot-check, and never quote a
judge score without that agreement number.

## Failure modes

`antipatterns.md` lists the ones that actually happen: prompt echoing, label drift,
template stutter, seed leakage, "diversity" measured only by wording, and datasets
that pass every check while being unlearnable. Read it before the second iteration,
not after.

## Acceptance checklist

- [ ] Spec committed next to the data, seeds are real examples
- [ ] Every record carries provenance; generator mode is visible
- [ ] `validate.py` reports zero hard rejects (or each reject is understood)
- [ ] No eval-set overlap; dedup rejected count is not zero by accident
- [ ] Balance within `max_ratio`, every label x difficulty cell covered
- [ ] distinct-2 >= 0.5 and not falling between iterations
- [ ] Spot-check sheet filled by a human, >= 90% label correctness
- [ ] Judge agreement with human sample reported
- [ ] Reproducible: same spec + same seed -> same plan
