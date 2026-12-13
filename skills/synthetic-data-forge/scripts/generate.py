#!/usr/bin/env python3
"""Build a synthetic-data generation plan and produce candidate records.

Three modes, in order of usefulness:

  plan      Write prompts to fill (out/requests.jsonl). Any agent or LLM
            runtime can answer them; no API key needed here.
  endpoint  Call an OpenAI-compatible /v1/chat/completions endpoint directly.
  mock      Deterministic label-preserving augmentation of the seed set.
            This is a PIPELINE SMOKE TEST, not a substitute for model output:
            the records are mechanical variants and must be labelled as such.

Every candidate keeps provenance in `meta`, including the generator mode and
the mutation operator, so downstream reports stay honest.

Examples:
    python generate.py --spec examples/spec.yaml --mode plan
    python generate.py --spec examples/spec.yaml --mode mock
    python generate.py --spec examples/spec.yaml --mode endpoint \
        --endpoint https://api.openai.com/v1 --model gpt-4.1-mini
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import load_spec, read_jsonl, record_label, record_text, write_json, write_jsonl

DEFAULT_SYSTEM = (
    "You write realistic, diverse training data for a machine learning dataset. "
    "Follow the requested label exactly. Vary length, register and entities. "
    "Never copy the seed wording verbatim. Never add explanations or metadata, "
    "only the data point body."
)

DEFAULT_USER = (
    "Task: generate one training example for the label `{label}`.\n"
    "Locale: {locale}. Difficulty: {difficulty}.\n"
    "Variation operator to apply: {mutation}.\n\n"
    "Seed example (do not copy it):\n{seed_input}\n\n"
    "Reply only with the example text."
)

DIFFICULTIES = ["easy", "medium", "hard"]

# --------------------------------------------------------------------------- #
# Deterministic mock mutations
# --------------------------------------------------------------------------- #

SYNONYM_MAP = {
    "want": ["need", "would like to"],
    "need": ["want", "require"],
    "please": ["kindly", ""],
    "can't": ["cannot", "am unable to"],
    "won't": ["will not"],
    "bought": ["purchased", "ordered"],
    "refund": ["reimbursement"],
    "order": ["purchase"],
    "delivery": ["shipment"],
    "problem": ["issue"],
    "help": ["assistance"],
    "fast": ["quick"],
    "broken": ["not working"],
}

CONTEXT_PREFIXES = {
    "support": ["In the mobile app,", "During checkout,", "After the last update,", "On the website,"],
    "default": ["Yesterday", "Last week", "This morning", "On my second attempt"],
}

ENTITY_POOLS = {
    "city": ["Almaty", "Astana", "Warsaw", "Lisbon", "Tbilisi", "Prague"],
    "number": ["2", "3", "5", "7", "12"],
    "product": ["Pro plan", "Starter plan", "Family plan", "Annual plan", "Basic plan"],
}

CONSTRAINTS = [
    "This happened twice in the last month.",
    "I already contacted support about it.",
    "The payment went through but nothing changed.",
    "I have the receipt and screenshots.",
    "I need it resolved before the weekend.",
]

REGISTER_MAP = {
    "give me": ["I would like", "please provide"],
    "gimme": ["please provide"],
    "nope": ["no"],
    "yeah": ["yes"],
    "asap": ["as soon as possible"],
    "wanna": ["want to"],
    "gonna": ["going to"],
    "pls": ["please"],
    "plz": ["please"],
    "thx": ["thanks"],
}

CONTRACTIONS = [
    ("can't", "cannot"), ("won't", "will not"), ("don't", "do not"),
    ("doesn't", "does not"), ("didn't", "did not"), ("isn't", "is not"),
    ("aren't", "are not"), ("wasn't", "was not"), ("weren't", "were not"),
    ("haven't", "have not"), ("hasn't", "has not"), ("hadn't", "had not"),
    ("couldn't", "could not"), ("shouldn't", "should not"), ("wouldn't", "would not"),
    ("i'm", "I am"), ("it's", "it is"), ("i've", "I have"), ("i'd", "I would"),
    ("there's", "there is"), ("that's", "that is"),
]

GREETINGS = ["Hello, ", "Good afternoon, ", "Hi support team, "]


def _stable_rng(*parts: object) -> random.Random:
    digest = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _swap_synonyms(text: str, rng: random.Random) -> str:
    """Expand contractions first, then swap a synonym when one is present."""
    expanded = text
    for short, long in CONTRACTIONS:
        if short in expanded.lower():
            expanded = re.sub(re.escape(short), long, expanded, flags=re.IGNORECASE)
    if expanded != text:
        return expanded

    def repl(match: re.Match) -> str:
        word = match.group(0)
        options = SYNONYM_MAP.get(word.lower())
        if not options:
            return word
        replacement = rng.choice(options)
        if word[0].isupper():
            replacement = replacement[:1].upper() + replacement[1:]
        return replacement or word

    pattern = re.compile(r"\b(" + "|".join(map(re.escape, SYNONYM_MAP)) + r")\b", re.IGNORECASE)
    return pattern.sub(repl, text)


def _entity_swap(text: str, rng: random.Random) -> str:
    def digits(match: re.Match) -> str:
        return rng.choice(ENTITY_POOLS["number"])

    text = re.sub(r"(?<!\w)\d{1,4}(?!\w)", digits, text, count=2)
    for city in ENTITY_POOLS["city"]:
        if city in text:
            text = text.replace(city, rng.choice([c for c in ENTITY_POOLS["city"] if c != city]), 1)
            break
    for product in ENTITY_POOLS["product"]:
        if product.lower() in text.lower():
            text = re.sub(re.escape(product), rng.choice(ENTITY_POOLS["product"]), text,
                          count=1, flags=re.IGNORECASE)
            break
    return text


def _context_prefix(text: str, rng: random.Random) -> str:
    pool = CONTEXT_PREFIXES["support"] + CONTEXT_PREFIXES["default"]
    prefix = rng.choice(pool)
    # Keep "I" as a pronoun, lowercase anything else so the sentence reads
    # naturally after the adverbial: "This morning my card..."
    if not text.startswith("I ") and not text.startswith("I'") and text[:1].isupper():
        text = text[:1].lower() + text[1:]
    return f"{prefix} {text}"


def _append_constraint(text: str, rng: random.Random) -> str:
    return f"{text.rstrip()} {rng.choice(CONSTRAINTS)}"


def _register_shift(text: str, rng: random.Random) -> str:
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, REGISTER_MAP)) + r")\b", re.IGNORECASE)

    def repl(match: re.Match) -> str:
        replacement = rng.choice(REGISTER_MAP[match.group(0).lower()])
        return replacement[:1].upper() + replacement[1:] if match.group(0)[0].isupper() else replacement

    shifted = pattern.sub(repl, text)
    if shifted != text:
        return shifted
    # No informal marker found: add a greeting to move the register up.
    greeting = rng.choice(GREETINGS)
    if not text.startswith("I ") and not text.startswith("I'") and text[:1].isupper():
        text = text[:1].lower() + text[1:]
    return greeting + text


def _shorten(text: str, rng: random.Random) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) > 1:
        return rng.choice(sentences[:2])
    # Never cut a single sentence mid-clause: that produces broken grammar.
    return text


MUTATIONS = {
    "entity_swap": _entity_swap,
    "paraphrase": _swap_synonyms,
    "context_perturb": _context_prefix,
    "constraint_perturb": _append_constraint,
    "register_shift": _register_shift,
    "shorten": _shorten,
}


def mutate(text: str, operator: str, seed_key: str) -> str:
    func = MUTATIONS.get(operator)
    if func is None:
        raise SystemExit(f"unknown mutation operator: {operator}")
    return func(text, _stable_rng(seed_key, operator))


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #

def build_items(spec: dict, seeds: list[dict], n_per_label: int, rng: random.Random) -> list[dict]:
    labels = spec.get("labels") or sorted({record_label(s) or "unlabelled" for s in seeds})
    operators = spec.get("mutations") or list(MUTATIONS)
    by_label: dict[str, list[dict]] = {}
    for seed in seeds:
        by_label.setdefault(record_label(seed) or "unlabelled", []).append(seed)

    items = []
    for label in labels:
        pool = by_label.get(label) or seeds
        if not pool:
            continue
        for index in range(n_per_label):
            seed = pool[index % len(pool)]
            items.append({
                "id": f"sdg-{len(items) + 1:04d}",
                "label": label,
                "seed_id": seed.get("id") or f"seed-{pool.index(seed)}",
                "seed_input": record_text(seed),
                "mutation": operators[index % len(operators)],
                "difficulty": DIFFICULTIES[index % len(DIFFICULTIES)],
            })
    rng.shuffle(items)
    for position, item in enumerate(items, 1):
        item["id"] = f"sdg-{position:04d}"
    return items


def render_prompt(spec: dict, item: dict) -> dict:
    generation = spec.get("generation") or {}
    system = generation.get("system_prompt") or DEFAULT_SYSTEM
    template = generation.get("user_template") or DEFAULT_USER
    user = template.format(
        label=item["label"],
        locale=spec.get("locale", "en"),
        difficulty=item["difficulty"],
        mutation=item["mutation"],
        seed_input=item["seed_input"],
    )
    return {
        "id": item["id"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "meta": {k: item[k] for k in ("label", "seed_id", "mutation", "difficulty")},
    }


def make_record(item: dict, input_text: str, generator: str, spec: dict,
                mutation_effective: bool | None = None) -> dict:
    record = {
        "id": item["id"],
        "input": input_text,
        "output": item["label"],
        "label": item["label"],
        "meta": {
            "label": item["label"],
            "seed_id": item["seed_id"],
            "mutation": item["mutation"],
            "difficulty": item["difficulty"],
            "generator": generator,
            "provenance": {
                "source": "synthetic",
                "created": date.today().isoformat(),
                "spec": Path(spec.get("_spec_path", "spec")).name,
                "license": spec.get("license", "unspecified"),
            },
        },
    }
    if mutation_effective is not None:
        record["meta"]["mutation_effective"] = mutation_effective
    return record


# --------------------------------------------------------------------------- #
# Endpoint mode
# --------------------------------------------------------------------------- #

def call_endpoint(url: str, model: str, api_key: str, messages: list[dict],
                  timeout: int, retries: int) -> str:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 1.0,
        "max_tokens": 512,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_error = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                         data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode())
            return body["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))
    raise SystemExit(f"endpoint failed after {retries + 1} attempts: {last_error}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True, help="path to spec.yaml")
    parser.add_argument("--out", default=None, help="output directory (default: spec.output.path parent)")
    parser.add_argument("--mode", choices=["plan", "mock", "endpoint"], default="plan")
    parser.add_argument("--n-per-label", type=int, default=None, help="override spec.n_per_label")
    parser.add_argument("--seed", type=int, default=13, help="shuffle seed for the plan")
    parser.add_argument("--endpoint", default="https://api.openai.com/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--model", default=None, help="model name for endpoint mode")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="only generate the first N items")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    seeds_path = spec.get("seeds")
    if not seeds_path:
        raise SystemExit("spec.seeds is required (path to a JSONL seed file)")
    seeds = read_jsonl(Path(seeds_path[0] if isinstance(seeds_path, list) else seeds_path))
    if not seeds:
        raise SystemExit("seed file is empty")

    n_per_label = args.n_per_label or int(spec.get("n_per_label", 10))
    out_dir = Path(args.out or Path(spec.get("output", {}).get("path", "out/dataset.jsonl")).parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    items = build_items(spec, seeds, n_per_label, rng)
    if args.limit:
        items = items[: args.limit]
    requests = [render_prompt(spec, item) for item in items]
    write_jsonl(out_dir / "requests.jsonl", requests)

    candidates: list[dict] = []
    skipped = 0
    if args.mode == "plan":
        print(f"planned {len(requests)} requests -> {out_dir / 'requests.jsonl'}")
        print("fill them with any model, then write candidates.jsonl "
              "(fields: id, input, output) and run validate.py")
    elif args.mode == "mock":
        # Smoke-test mode: every candidate must differ from its seed and from
        # every other candidate, otherwise the item is skipped, not faked.
        seen: set[str] = set()
        for item in items:
            rest = [op for op in MUTATIONS if op != item["mutation"]]
            _stable_rng(item["id"], "fallback-order").shuffle(rest)
            ordered = [item["mutation"]] + rest
            chosen = None
            for operator in ordered:
                attempt = mutate(item["seed_input"], operator, item["id"])
                key = re.sub(r"\s+", " ", attempt.strip().lower())
                if attempt != item["seed_input"] and key not in seen:
                    chosen = (attempt, operator, key)
                    break
            if chosen is None:
                skipped += 1
                continue
            text, operator, key = chosen
            seen.add(key)
            record = make_record(item, text, "mock-mutation", spec, mutation_effective=True)
            record["meta"]["mutation"] = operator
            candidates.append(record)
    else:
        model = args.model or os.environ.get("SDG_MODEL")
        if not model:
            raise SystemExit("--model (or SDG_MODEL) is required for endpoint mode")
        api_key = os.environ.get(args.api_key_env, "")
        for item, request in zip(items, requests):
            body = call_endpoint(args.endpoint, model, api_key, request["messages"],
                                 args.timeout, args.retries)
            effective = re.sub(r"\s+", " ", body.strip().lower()) != \
                re.sub(r"\s+", " ", item["seed_input"].strip().lower())
            candidates.append(make_record(item, body, f"endpoint:{model}", spec,
                                          mutation_effective=effective))
            print(f"  {request['id']} ok")

    if candidates:
        write_jsonl(out_dir / "candidates.jsonl", candidates)

    manifest = {
        "spec": spec.get("_spec_path"),
        "mode": args.mode,
        "model": args.model if args.mode == "endpoint" else None,
        "seed_count": len(seeds),
        "n_per_label": n_per_label,
        "planned": len(items),
        "written": len(candidates),
        "skipped_duplicate": skipped,
        "labels": sorted({i["label"] for i in items}),
        "mutations": sorted({i["mutation"] for i in items}),
        "output": str(out_dir),
    }
    write_json(out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
