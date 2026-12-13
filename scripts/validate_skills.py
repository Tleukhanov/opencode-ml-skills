#!/usr/bin/env python3
"""Validate skills against the Agent Skills specification.

Checks that every `skills/<name>/SKILL.md`:
  - has YAML frontmatter with `name` and `description`
  - uses a valid id (lowercase kebab-case, <= 64 chars) that matches the folder
  - keeps the description within 1024 characters
  - keeps the body under 500 lines (progressive disclosure recommendation)

Also byte-compiles every Python file and runs `--help` on each script, so a
broken import fails here instead of inside an agent session.

Usage: python scripts/validate_skills.py [--root .]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_NAME = 64
MAX_DESCRIPTION = 1024
MAX_BODY_LINES = 500


def read_frontmatter(path: Path) -> tuple[dict[str, str], str]:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    body = text[end + 4:].lstrip("\n")
    fields: dict[str, str] = {}
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line[0].isspace():
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip().strip('"').strip("'")
    return fields, body


def validate_skill(skill_dir: Path) -> list[str]:
    errors: list[str] = []
    skill_file = skill_dir / "SKILL.md"
    if not skill_file.is_file():
        return [f"{skill_dir.name}: missing SKILL.md"]

    fields, body = read_frontmatter(skill_file)
    name = fields.get("name", "")
    description = fields.get("description", "")

    if not name:
        errors.append(f"{skill_dir.name}: frontmatter `name` is missing")
    else:
        if name != skill_dir.name:
            errors.append(f"{skill_dir.name}: name `{name}` does not match folder")
        if len(name) > MAX_NAME:
            errors.append(f"{skill_dir.name}: name longer than {MAX_NAME} characters")
        if not NAME_RE.match(name):
            errors.append(f"{skill_dir.name}: name is not lowercase kebab-case")

    if not description:
        errors.append(f"{skill_dir.name}: frontmatter `description` is missing")
    elif len(description) > MAX_DESCRIPTION:
        errors.append(f"{skill_dir.name}: description longer than {MAX_DESCRIPTION} characters "
                      f"({len(description)})")

    lines = body.count("\n") + 1
    if lines > MAX_BODY_LINES:
        errors.append(f"{skill_dir.name}: body has {lines} lines "
                      f"(recommended <= {MAX_BODY_LINES})")
    if not body.strip():
        errors.append(f"{skill_dir.name}: body is empty")

    for python_file in sorted(skill_dir.rglob("*.py")):
        try:
            compile(python_file.read_text(encoding="utf-8"), str(python_file), "exec")
        except SyntaxError as exc:
            errors.append(f"{python_file.relative_to(skill_dir)}: {exc}")

    for script in sorted((skill_dir / "scripts").glob("*.py")):
        result = subprocess.run([sys.executable, str(script), "--help"],
                                capture_output=True, text=True)
        if result.returncode != 0:
            errors.append(f"scripts/{script.name}: --help failed: "
                          f"{(result.stderr or result.stdout).strip().splitlines()[:1]}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    skill_dirs = sorted(path for path in (root / "skills").glob("*") if path.is_dir())
    if not skill_dirs:
        print(f"no skills found under {root / 'skills'}", file=sys.stderr)
        return 1

    failures = 0
    for skill_dir in skill_dirs:
        errors = validate_skill(skill_dir)
        if errors:
            failures += len(errors)
            for error in errors:
                print(f"FAIL  {error}")
        else:
            print(f"ok    {skill_dir.name}")

    print(f"\nskills: {len(skill_dirs)}, problems: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
