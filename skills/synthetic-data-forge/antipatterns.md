# Antipatterns

Each entry: what it looks like, why it hurts, what to do instead.

## 1. Prompt echo

**Looks like:** "Generate one training example for the label billing..." in the
record, or an answer that repeats the instructions.

**Why:** it teaches the model to complete your prompt, not the task.

**Fix:** `banned_phrases` includes prompt scaffolding; reject any record that
shares an n-gram with the system prompt; strip wrappers before validation.

## 2. Paraphrase inflation

**Looks like:** 500 rows, 12 distinct sentences, 480 near-duplicates that swap
"refund" for "money back".

**Why:** gradients are dominated by one pattern; the model memorises a phrase.

**Fix:** MinHash threshold around 0.8, and a hard rule: duplicates count toward
nothing. Report `distinct-2` per iteration.

## 3. Label drift

**Looks like:** generated `billing` rows that are really `refund`, growing from
iteration to iteration.

**Why:** the seed set had ambiguous examples, so the generator amplified ambiguity.

**Fix:** fix the seed set first, add a judge with a boolean `label_correct`, and
reject score < 4 instead of "balancing" the labels.

## 4. Template stutter

**Looks like:** every row starts the same way ("Hi, I have a problem with...").

**Why:** the model latched onto the first token pattern; diversity looks fine on
n-grams but the opening is fixed.

**Fix:** check first-5-token diversity separately, use `context_perturb` and
`register_shift`, and sample with temperature 1.0 rather than 0.2.

## 5. Seed leakage

**Looks like:** the "synthetic" record is the seed with a typo.

**Why:** zero information gain, and any contamination check on the seed source now
also covers your train set.

**Fix:** `mutation_effective` must be true; the mock generator skips unchanged
outputs; compare candidates against seeds by n-gram, not by eye.

## 6. Eval leakage

**Looks like:** a great benchmark jump after adding synthetic data.

**Why:** the generator saw the eval set, or the eval set was used as seeds.

**Fix:** decontamination on every batch, eval files listed in the spec and never
used as seeds; keep a held-out slice the generator has never seen.

## 7. Mojibake and fake entities

**Looks like:** "Sincerely, John Doe", "example.com", "123 Main Street".

**Why:** placeholder entities teach the model to output placeholders.

**Fix:** entity pools with realistic values, and a ban on `Doe`, `example.com`,
`lorem`, `123 Main`.

## 8. Difficulty collapse

**Looks like:** 95% of rows are one-sentence easy samples because the prompt was
never asked for hard ones.

**Why:** the model learns the shortcut, fails on the cases that matter.

**Fix:** request difficulty explicitly, verify it with the judge, and report the
label x difficulty matrix; fill empty cells before increasing `n_per_label`.

## 9. Metric theatre

**Looks like:** "10,000 high-quality examples" with no source, no checks, no
report.

**Why:** the number is unfalsifiable.

**Fix:** ship `report.json` with the dataset: rejects by code, dedup count,
contamination count, diversity, judge agreement.

## 10. Judge without calibration

**Looks like:** "the judge rated it 4.6/5", no human comparison.

**Why:** judges reward fluency and long answers; they disagree with humans in
systematic ways.

**Fix:** 20+ human labels, exact agreement rate published, and pairwise wins
against the previous batch as the decision signal.

## 11. Scaling before fixing

**Looks like:** 100k rows generated from a spec that already produced 30% label
errors at 1k rows.

**Why:** cost scales linearly, defects scale linearly too.

**Fix:** 200 rows -> validate -> spot-check -> fix -> then scale. Only scale a
slice that passed.

## 12. PII laundering

**Looks like:** "replace emails with [EMAIL]" but phone numbers, order IDs and
addresses stay.

**Why:** a partial scrub is still a leak, and it is harder to notice.

**Fix:** detection for email, phone, card, IBAN; allow-list only values you know
are synthetic; prefer regenerating the record over masking it.
