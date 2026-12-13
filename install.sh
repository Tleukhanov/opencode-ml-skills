#!/usr/bin/env bash
# Install the skills in this repository into the OpenCode skills directory.
#
#   ./install.sh                 # symlink every skill
#   ./install.sh --copy          # copy instead of symlink
#   ./install.sh --force         # replace existing entries
#   ./install.sh --target DIR    # custom destination
#   ./install.sh --list          # show what would be installed
#
# Env: OPENCODE_SKILLS_DIR overrides the destination.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${OPENCODE_SKILLS_DIR:-$HOME/.config/opencode/skills}"
MODE="link"
FORCE=0
LIST_ONLY=0

usage() {
  sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --copy) MODE="copy"; shift ;;
    --force|-f) FORCE=1; shift ;;
    --target) TARGET="$2"; shift 2 ;;
    --list) LIST_ONLY=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done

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
  for dir in "${skills[@]}"; do
    name="$(basename "$dir")"
    desc="$(awk '/^description:/{sub(/^description:[[:space:]]*/, ""); print; exit}' "${dir}SKILL.md")"
    echo "$name - ${desc:0:110}"
  done
  exit 0
fi

mkdir -p "$TARGET"
installed=0
skipped=0

for dir in "${skills[@]}"; do
  dir="${dir%/}"
  name="$(basename "$dir")"
  dest="$TARGET/$name"

  if ! grep -q '^name:' "$dir/SKILL.md" || ! grep -q '^description:' "$dir/SKILL.md"; then
    echo "skip $name: SKILL.md needs name and description frontmatter" >&2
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

echo
echo "installed: $installed, skipped: $skipped"
echo "target:    $TARGET"
