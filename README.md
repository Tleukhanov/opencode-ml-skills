# ML & AI engineering skills for OpenCode

Executable [OpenCode](https://opencode.ai) skills for machine learning, LLM and
data engineering: synthetic data generation, dataset leakage audits, model
evaluation and calibration. Each skill ships runnable Python (standard library
only), templates and acceptance criteria, so the agent verifies its own output
instead of asserting quality.

If you searched for *agent skills for machine learning*, *Claude/OpenCode skills
for MLOps*, *synthetic data generation skill*, *find data leakage before
training* or *model evaluation and calibration skill* - this is that repository.

A skill is a folder with a `SKILL.md` file: frontmatter (`name`, `description`) plus
instructions the agent loads when the task matches. Skills here are meant to be
**executable**, not motivational: they ship scripts, templates and acceptance
criteria, so the agent can verify its own output instead of asserting quality.

## Install

```bash
git clone https://github.com/Tleukhanov/opencode-ml-skills
cd opencode-ml-skills
./install.sh                 # ~/.config/opencode/skills (OpenCode)
./install.sh --preset claude # ~/.claude/skills (Claude Code)
./install.sh --preset codex  # ~/.agents/skills (Codex; Gemini CLI reads it too)
./install.sh --preset gemini # ~/.gemini/skills (Gemini CLI)
./install.sh --preset antigravity  # ~/.gemini/config/skills
./install.sh --preset all    # every location above
./install.sh --copy          # copy instead of symlink
./install.sh --list          # see targets and skills
```

`OPENCODE_SKILLS_DIR` overrides the default destination. Existing entries are left
alone unless you pass `--force`.

## Agent compatibility

All five tools implement the same open [Agent Skills format](https://agentskills.io/specification):
a folder with `SKILL.md`, frontmatter `name` + `description`, optional `scripts/`.
The format is shared; discovery paths, invocation syntax and context limits differ
per tool, so the same folder installs everywhere but may be shortened or hidden
under context pressure.

| Tool | Personal | Project | Verified notes |
| --- | --- | --- | --- |
| [OpenCode](https://opencode.ai/docs/skills/) | `~/.config/opencode/skills` | `.opencode/skills` | also reads `~/.claude/skills` and `~/.agents/skills` |
| [Claude Code](https://code.claude.com/docs/en/skills) | `~/.claude/skills` | `.claude/skills` | symlinked skill folders supported; description truncated at 1,536 chars |
| [Codex CLI / IDE](https://developers.openai.com/codex/skills) | `~/.agents/skills` | `.agents/skills` | follows symlinked folders; `/etc/codex/skills` for admins; descriptions shortened under context pressure |
| [Antigravity](https://antigravity.google/docs/skills) | `~/.gemini/config/skills` | `.agents/skills` | body under 500 lines, 45 KiB per file read |
| [Gemini CLI](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/skills.md) | `~/.gemini/skills` | `.gemini/skills` or `.agents/skills` | `name` must match the folder |

This repository follows the portable subset of the spec: `name` matches the folder
(lowercase kebab-case), descriptions stay under 1,024 characters, `SKILL.md` bodies
stay under 500 lines, and scripts use only the Python standard library. Deep
reference material sits in `rubric.md`, `antipatterns.md` and `examples/`, which
agents load on demand.

Run the same checks locally or in CI:

```bash
python scripts/validate_skills.py
```

The GitHub Actions workflow runs the validator plus `scripts/check_demos.py`,
which executes every demo and asserts the expected findings and metric ranges.

Verify the install in OpenCode with a prompt that matches the skill description, or
list the directory:

```bash
ls ~/.config/opencode/skills
```

## Skills

### Data

| Skill | What it does | Status |
| --- | --- | --- |
| [`synthetic-data-generation`](skills/synthetic-data-generation/SKILL.md) | Generates synthetic datasets through a real pipeline: spec, stratified seeds, mutation operators, schema/PII/banned-phrase checks, MinHash dedup, eval decontamination, diversity report and human spot-check sheet. Includes runnable `generate.py`, `validate.py`, `report.py`. | ready |
| [`dataset-audit`](skills/dataset-audit/SKILL.md) | Profiles a table and hunts what inflates offline metrics: target and missingness leakage, id-like columns, duplicate rows across splits, group and time overlap, drift, constants, multicollinearity. Builds verified random/stratified/group/time splits and fails CI on leaks. | ready |
| `dataset-curation` | Web/corpus filtering: quality heuristics, dedup at scale, license tracking, PII scrubbing. | planned |
| `data-labeling` | Annotation guidelines, inter-annotator agreement, active learning, weak supervision. | planned |

### Modeling

| Skill | What it does | Status |
| --- | --- | --- |
| [`model-evaluation`](skills/model-evaluation/SKILL.md) | Evaluates predictions like a review will: ROC-AUC/PR-AUC, log loss, Brier, ECE and reliability bins, threshold selection (F1, F-beta, precision/recall constraints, Youden), slice analysis, bootstrap CIs, paired comparison for classification and regression, and CI gates. Also `calibrate.py` with Platt scaling and smoothed isotonic. | ready |
| `training-debugging` | Diagnostic tree for loss that will not move, NaN, overfitting, bad batching. | planned |
| `experiment-design` | Baselines first, ablation plans, seed control, compute budget, significance. | planned |
| `ml-project-scaffold` | Repo layout, `uv`, typed configs, tracking, data versioning, pre-commit. | planned |

### LLM applications

| Skill | What it does | Status |
| --- | --- | --- |
| `llm-app-patterns` | RAG, chunking, reranking, structured output, tool calling, cost/latency budgets. | planned |
| `rag-eval` | Golden sets, retrieval metrics (recall@k, nDCG), faithfulness, end-to-end scoring. | planned |
| `prompt-ops` | Versioned prompts, few-shot selection, eval-driven iteration. | planned |

### Backend and delivery

| Skill | What it does | Status |
| --- | --- | --- |
| `fastapi-service` | pydantic v2, dependency injection, async, error contracts, tests, OpenAPI. | planned |
| `ml-serving` | Batch/online inference, batching, caching, model versioning, drift monitoring. | planned |
| `python-testing` | pytest fixtures, property-based testing, mocking boundaries, coverage policy. | planned |
| `ci-for-ml` | GitHub Actions, dependency caching, matrices, GPU runners. | planned |

Status is honest: `ready` means the skill exists in this repository with working
scripts; `planned` means it is next, not that it exists somewhere else.

## Repository layout

```
.
├── install.sh                    # --preset opencode|claude|codex|gemini|antigravity|all
├── README.md
├── scripts/
│   ├── validate_skills.py        # Agent Skills spec + script smoke checks
│   └── check_demos.py            # runs every demo and asserts the results
├── .github/workflows/validate.yml
└── skills/
    ├── synthetic-data-generation/
    │   ├── SKILL.md              # frontmatter + workflow
    │   ├── rubric.md             # LLM-judge rubric and calibration protocol
    │   ├── antipatterns.md       # failure modes and fixes
    │   ├── templates/spec.yaml   # annotated dataset spec
    │   ├── scripts/              # generate.py, validate.py, report.py
    │   └── examples/             # 4-label demo + a deliberately broken batch
    ├── dataset-audit/
    │   ├── SKILL.md              # red flags, leakage taxonomy, split choice
    │   ├── scripts/              # audit.py, split.py
    │   └── examples/             # churn table with deliberate defects
    └── model-evaluation/
        ├── SKILL.md              # metrics, thresholds, calibration, gates
        ├── scripts/              # evaluate.py, calibrate.py
        └── examples/             # overconfident predictions + regression
```

## Design rules for skills in this repo

1. **Triggerable description.** The `description` says *when* to use the skill, in
   the words a user would actually type, and names the artifacts it produces.
2. **Executable evidence.** If a skill claims to check something, it ships code that
   checks it, and a command that shows the result.
3. **Numbers over adjectives.** Thresholds, formulas and expected outputs beat
   "ensure high quality".
4. **Honest failure paths.** Every script reports what it did not do (`skipped`,
   `warnings`, `--mode mock`) instead of silently passing.
5. **No hidden dependencies.** Standard library first; optional extras are declared.

## Requirements

Python 3.10+ for the scripts. `pyyaml` for YAML specs (`pip install pyyaml`);
JSON specs work without it. No network access is needed except in
`generate.py --mode endpoint`.

## Contributing

Add `skills/<name>/SKILL.md` with `name` and `description` frontmatter, keep any
scripts runnable with `python scripts/<name>.py --help`, and include at least one
command in the skill that produces a verifiable output. Then run
`./install.sh --list` to confirm it is picked up.

## License

Not set yet. Add a `LICENSE` before publishing or reusing the content outside this
repository.
