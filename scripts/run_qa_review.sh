#!/usr/bin/env bash
# Run the multi-CLI QA review panel on a brief and store the answers in docs/reviews/.
#
# Usage: scripts/run_qa_review.sh BRIEF TOPIC [DATE]
#   BRIEF  path to the review brief (markdown), e.g. docs/reviews/2026-12-05-hotpath-qa-brief.md
#   TOPIC  short slug used in the output names, e.g. hotpath
#   DATE   output date prefix, default: today (YYYY-MM-DD)
#
# Panel: codex, grok, claude, agy (override with QA_TOOLS="codex grok").
# Each tool reviews read-only and its answer is written to
# docs/reviews/DATE-TOPIC-TOOL.md. Existing files are kept unless FORCE=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QA_TOOLS="${QA_TOOLS:-codex grok claude agy}"

if [[ $# -lt 2 ]]; then
  sed -n '2,12p' "${BASH_SOURCE[0]}"
  exit 2
fi

BRIEF="$1"
TOPIC="$2"
DATE="${3:-$(date +%F)}"

[[ -f "$BRIEF" ]] || { echo "brief not found: $BRIEF" >&2; exit 2; }
PROMPT="$(cat "$BRIEF")"

run_tool() {
  local tool="$1"
  case "$tool" in
    codex)  codex exec -s read-only --ephemeral -C "$ROOT" "$PROMPT" ;;
    grok)   grok -p "$PROMPT" --cwd "$ROOT" --no-memory ;;
    claude) claude -p "$PROMPT" --allowedTools "Read,Grep,Glob" ;;
    agy)    agy --sandbox --print="$PROMPT" ;;
    *)      echo "unknown QA tool: $tool" >&2; return 2 ;;
  esac
}

declare -a pids=() names=()
existing=0
for tool in $QA_TOOLS; do
  out="$ROOT/docs/reviews/$DATE-$TOPIC-$tool.md"
  if [[ -e "$out" && "${FORCE:-0}" != "1" ]]; then
    echo "skip $tool: $out exists (FORCE=1 to overwrite)"
    existing=$((existing + 1))
    continue
  fi
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "skip $tool: not on PATH"
    continue
  fi
  run_tool "$tool" >"$out" 2>"$out.err" &
  pids+=($!)
  names+=("$tool")
done

rc=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "done ${names[$i]}: docs/reviews/$DATE-$TOPIC-${names[$i]}.md"
  else
    echo "FAILED ${names[$i]} (see docs/reviews/$DATE-$TOPIC-${names[$i]}.md.err)" >&2
    rc=1
  fi
done

if [[ ${#pids[@]} -eq 0 ]]; then
  if [[ $existing -gt 0 ]]; then
    echo "nothing to do: every requested review already exists"
    exit 0
  fi
  echo "no QA tool ran" >&2
  exit 2
fi
exit "$rc"
