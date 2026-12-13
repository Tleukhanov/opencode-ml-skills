#!/usr/bin/env bash
# Install the skills in this repository into an agent skills directory.
#
#   ./install.sh                     # ~/.config/opencode/skills (OpenCode)
#   ./install.sh --preset claude     # ~/.claude/skills (Claude Code)
#   ./install.sh --preset codex      # ~/.agents/skills (Codex, Gemini CLI alias)
#   ./install.sh --preset gemini     # ~/.gemini/skills (Gemini CLI)
#   ./install.sh --preset antigravity# ~/.gemini/config/skills (Antigravity)
#   ./install.sh --preset all        # every location above
#   ./install.sh --copy              # copy instead of symlink
#   ./install.sh --force             # replace existing entries
#   ./install.sh --target DIR        # custom destination (wins over preset)
#   ./install.sh --list              # show targets and skills
#
# Env: OPENCODE_SKILLS_DIR overrides the default destination.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="link"
FORCE=0
LIST_ONLY=0
PRESET=""
TARGET_OVERRIDE=""
TARGETS=()

usage() {
  sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --copy) MODE="copy"; shift ;;
    --force|-f) FORCE=1; shift ;;
    --list) LIST_ONLY=1; shift ;;
    --preset) PRESET="$2"; shift 2 ;;
    --target) TARGET_OVERRIDE="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done

preset_targets() {
  case "$1" in
    opencode) echo "$HOME/.config/opencode/skills" ;;
    claude) echo "$HOME/.claude/skills" ;;
    codex|agents) echo "$HOME/.agents/skills" ;;
    gemini) echo "$HOME/.gemini/skills" ;;
    antigravity) echo "$HOME/.gemini/config/skills" ;;
    all)
      echo "$HOME/.config/opencode/skills"
      echo "$HOME/.claude/skills"
      echo "$HOME/.agents/skills"
      echo "$HOME/.gemini/skills"
      echo "$HOME/.gemini/config/skills"
      ;;
    *) echo "unknown preset: $1" >&2; exit 1 ;;
  esac
}

if [ -n "$TARGET_OVERRIDE" ]; then
  TARGETS=("$TARGET_OVERRIDE")
elif [ -n "$PRESET" ]; then
  mapfile -t TARGETS < <(preset_targets "$PRESET")
elif [ -n "${OPENCODE_SKILLS_DIR:-}" ]; then
  TARGETS=("$OPENCODE_SKILLS_DIR")
else
  TARGETS=("$HOME/.config/opencode/skills")
fi

if [ ! -d "$REPO_DIR/skills" ]; then
  echo "error: $REPO_DIR/skills does not exist" >&2
  exit 1
fi

skills=()
for dir in "$REPO_DIR"/skills/*/; do
  [ -f "${dir}SKILL.md" ] || continue
  skills+=("$dir")
done

if [ ${#skills[@]} -eq 0 ]; then
  echo "no skills found in $REPO_DIR/skills" >&2
  exit 1
fi

if [ "$LIST_ONLY" -eq 1 ]; then
  echo "targets:"
  for target in "${TARGETS[@]}"; do
    echo "  $target"
  done
  echo "skills:"
  for dir in "${skills[@]}"; do
    name="$(basename "$dir")"
    desc="$(awk '/^description:/{sub(/^description:[[:space:]]*/, ""); print; exit}' "${dir}SKILL.md")"
    echo "  $name - ${desc:0:110}"
  done
  exit 0
fi

installed=0
skipped=0

for target in "${TARGETS[@]}"; do
  mkdir -p "$target"
  echo "==> $target"
  for dir in "${skills[@]}"; do
    dir="${dir%/}"
    name="$(basename "$dir")"
    dest="$target/$name"

    if ! grep -q '^name:' "$dir/SKILL.md" || ! grep -q '^description:' "$dir/SKILL.md"; then
      echo "skip  $name: SKILL.md needs name and description frontmatter" >&2
      skipped=$((skipped + 1))
      continue
    fi

    if [ -L "$dest" ] && [ "$(readlink "$dest")" = "$dir" ]; then
      echo "ok    $name (already linked)"
      skipped=$((skipped + 1))
      continue
    fi

    if [ -e "$dest" ] || [ -L "$dest" ]; then
      if [ "$FORCE" -ne 1 ]; then
        echo "skip  $name: $dest exists (use --force)" >&2
        skipped=$((skipped + 1))
        continue
      fi
      rm -rf "$dest"
    fi

    if [ "$MODE" = "copy" ]; then
      cp -R "$dir" "$dest"
      echo "copy  $name -> $dest"
    else
      ln -s "$dir" "$dest"
      echo "link  $name -> $dest"
    fi
    installed=$((installed + 1))
  done
done

echo
echo "installed: $installed, skipped: $skipped"
