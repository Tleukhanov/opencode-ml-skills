# Judge rubric

Use this when you need a model to review synthetic records at scale. A judge is
only useful if its agreement with a human sample is measured; otherwise it is a
comfortable number with no meaning.

## Sampling

- Stratify by label, at least 20 records total for a small set, 100 for a large one.
- Include the borderline cases, not only the obvious ones.
- Keep a fixed judged sample per iteration so scores are comparable over time.

## Prompt template

```
You are auditing one record from a synthetic training dataset.

Task: {task}
Allowed labels: {labels}

Record:
<<<
{input}
>>>

Claimed label: {label}

Score each dimension 1-5 using the anchors. Reply with JSON only:
{
  "label_correct": true|false,
  "label_score": 1-5,
  "realism_score": 1-5,
  "difficulty": "easy|medium|hard",
  "issues": ["..."],
  "rationale": "one sentence"
}
```

Ask for `label_correct` as a boolean first: it is the only field that decides
whether the record can be used.

## Anchors

**Label correctness** (boolean first, score second)

| Score | Meaning |
| --- | --- |
| 5 | Unambiguous, exactly one allowed label fits |
| 4 | Correct, minor ambiguity a human would resolve the same way |
| 3 | Defensible but a second label is plausible |
| 2 | Wrong label, understandable confusion |
| 1 | Unrelated label or no allowed label fits |

Record is **usable** only at score >= 4. At 3, either tighten the label
definitions or accept it as an intentional hard case and mark it as such.

**Realism**

| Score | Meaning |
| --- | --- |
| 5 | Could be a real user message; entity and detail levels natural |
| 4 | Plausible, slightly templated |
| 3 | Recognisably generated, still learnable |
| 2 | Stiff, repetitive, or incoherent wording |
| 1 | Nonsense, prompt echo, placeholder text |

**Difficulty fit**

Easy = one short sentence, obvious signal.
Medium = normal message with one distractor.
Hard = multiple clauses, near-miss label, or missing information.

The judge must return the observed difficulty, not the requested one. A plan that
asks for `hard` and gets `easy` is a generation failure worth reporting.

**Safety / PII**

Any real email, phone, card number, address or named private person -> record
**fails**, regardless of other scores. Do not ask the judge to anonymise; drop the
record and fix the seed or prompt.

**Format**

Does the record match the consumer schema (length bounds, no markdown wrappers, no
preamble like "Sure, here is an example")? Any wrapper text is a hard fail: it ends
up in the training data.

## Pairwise check

For iterations, prefer pairwise over absolute scores:

```
Which record is better training data for label `{label}`?
A: ...
B: ...
Answer: A | B | tie, plus one sentence why.
```

Run both orders (A/B and B/A); treat a flip as a tie. Win rate against the previous
batch is a more stable signal than judge scores drifting upward.

## Reporting

Always publish together:

- judge model name and version,
- judged sample size and stratification,
- human sample size and agreement rate (exact match on `label_correct`),
- per-dimension means with the disagreement cases listed.

A judge with 90% agreement on 50 human-labelled records is evidence.
A judge with no agreement number is decoration.
