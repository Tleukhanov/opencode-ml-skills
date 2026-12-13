"""Shared helpers for the synthetic-data-generation scripts.

Only the standard library is required. PyYAML is used when available;
JSON specs work without it.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

TOKEN_RE = re.compile(r"[\w']+", re.UNICODE)


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #

def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, skipping blank lines."""
    records: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON ({exc})") from exc
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records as JSONL, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Spec loading
# --------------------------------------------------------------------------- #

def load_spec(spec_path: str | Path) -> dict:
    """Load a YAML/JSON spec and resolve its relative paths against the spec dir.

    Paths are resolved for the documented keys that point at files, so scripts
    can be run from any working directory.
    """
    path = Path(spec_path).expanduser().resolve()
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:
        if path.suffix.lower() == ".json":
            spec = json.loads(text)
        else:
            raise SystemExit(
                "PyYAML is required for YAML specs.\n"
                "  pip install pyyaml\n"
                "  (or pass a .json spec instead)"
            )
    else:
        spec = yaml.safe_load(text)

    if not isinstance(spec, dict):
        raise SystemExit(f"{path}: spec must be a mapping at the top level")

    base = path.parent
    for key in ("seeds", "eval_files"):
        if key in spec and spec[key]:
            spec[key] = _resolve_list(base, spec[key])
    for section, key in (("output", "path"), ("decontamination", "eval_files")):
        section_data = spec.get(section)
        if isinstance(section_data, dict) and key in section_data:
            value = section_data[key]
            section_data[key] = _resolve_list(base, value) if isinstance(value, list) else _resolve_path(base, value)

    spec["_spec_path"] = str(path)
    spec["_base_dir"] = str(base)
    return spec


def _resolve_path(base: Path, value: str) -> str:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str((base / candidate).resolve())


def _resolve_list(base: Path, value: object) -> list[str]:
    if isinstance(value, str):
        return [_resolve_path(base, value)]
    if isinstance(value, list):
        return [_resolve_path(base, str(item)) for item in value]
    raise SystemExit(f"expected a path or list of paths, got {type(value).__name__}")


# --------------------------------------------------------------------------- #
# Record accessors
# --------------------------------------------------------------------------- #

def record_text(record: dict) -> str:
    """Return the prompt side of a record as plain text.

    Supports both `input: "..."` and chat-style
    `input: [{"role": "user", "content": "..."}]`.
    """
    value = record.get("input")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for turn in value:
            if isinstance(turn, dict):
                parts.append(str(turn.get("content", "")))
            else:
                parts.append(str(turn))
        return "\n".join(parts)
    return ""


def record_label(record: dict) -> str | None:
    """Return the target label/output string when it is a plain string."""
    label = record.get("label")
    if isinstance(label, str) and label:
        return label
    output = record.get("output")
    if isinstance(output, str) and output:
        return output
    return None


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# --------------------------------------------------------------------------- #
# MinHash / LSH dedup
# --------------------------------------------------------------------------- #

_MERSENNE = (1 << 61) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def shingles(text: str, size: int) -> set[str]:
    """Word n-grams (lowercased). Short texts degrade to a single shingle."""
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < size:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def minhash_signature(text: str, size: int, num_perm: int = 128) -> tuple[int, ...]:
    hashes = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")
              for s in shingles(text, size)]
    if not hashes:
        return tuple([_MERSENNE] * num_perm)
    signature = []
    for i in range(num_perm):
        a = _splitmix64(i) % (_MERSENNE - 1) + 1
        b = _splitmix64(i + 1_000_003) % _MERSENNE
        signature.append(min((a * h + b) % _MERSENNE for h in hashes))
    return tuple(signature)


def near_duplicate_pairs(signatures: list[tuple[int, ...]], threshold: float,
                         bands: int = 32) -> list[tuple[int, int, float]]:
    """Find near-duplicate pairs with banded LSH, verified by Jaccard estimate."""
    if not signatures:
        return []
    num_perm = len(signatures[0])
    bands = max(1, min(bands, num_perm))
    rows = num_perm // bands
    if rows == 0:
        return []
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, signature in enumerate(signatures):
        for band in range(bands):
            key = (band, hash(signature[band * rows : (band + 1) * rows]))
            buckets.setdefault(key, []).append(idx)

    def estimate(i: int, j: int) -> float:
        a, b = signatures[i], signatures[j]
        return sum(1 for x, y in zip(a, b) if x == y) / num_perm

    found: dict[tuple[int, int], float] = {}
    for members in buckets.values():
        if len(members) < 2:
            continue
        for pos, i in enumerate(members):
            for j in members[pos + 1 :]:
                pair = (i, j) if i < j else (j, i)
                if pair in found:
                    continue
                score = estimate(*pair)
                if score >= threshold:
                    found[pair] = score
    return [(i, j, score) for (i, j), score in sorted(found.items())]


def dedup_clusters(pairs: list[tuple[int, int, float]], count: int) -> list[list[int]]:
    """Group duplicate pairs into connected components."""
    parent = list(range(count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = {}
    for idx in range(count):
        groups.setdefault(find(idx), []).append(idx)
    return sorted((sorted(g) for g in groups.values() if len(g) > 1), key=lambda g: g[0])


# --------------------------------------------------------------------------- #
# PII detection
# --------------------------------------------------------------------------- #

PII_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?){2,3}\d{2,4}(?!\d)"),
    "card": re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
}


def find_pii(text: str) -> list[dict]:
    """Return PII matches with type, value and span."""
    hits = []
    for kind, pattern in PII_PATTERNS.items():
        for match in pattern.finditer(text):
            hits.append({"type": kind, "value": match.group(0), "span": list(match.span())})
    return hits
