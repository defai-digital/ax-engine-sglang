#!/usr/bin/env bash
# Run the multi-CLI QA review panel on a brief and store the answers in docs/reviews/.
#
# Usage: scripts/run_qa_review.sh BRIEF TOPIC [DATE]
#   BRIEF  path to the review brief (markdown), e.g. docs/reviews/2026-12-05-hotpath-qa-brief.md
#   TOPIC  short slug used in the output names, e.g. hotpath
#   DATE   output date prefix, default: today (YYYY-MM-DD)
#
# Panel: codex, grok, claude, agy, muse, MiniMax-M4 and glm-5.4 (override with QA_TOOLS="grok agy muse").
# QA_TOOLS also accepts kimi (Kimi Code CLI) and qwen4-max.
# MiniMax-M4, glm-5.4 and qwen4-max use ax-code.
# Each tool reviews the brief and its answer is written to
# docs/reviews/DATE-TOPIC-TOOL.md. Existing files are kept unless FORCE=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QA_TOOLS="${QA_TOOLS:-codex grok claude agy muse MiniMax-M4 glm-5.4}"

if [[ $# -lt 2 ]]; then
  sed -n '2,12p' "${BASH_SOURCE[0]}"
  exit 2
fi

BRIEF="$1"
TOPIC="$2"
DATE="${3:-$(date +%F)}"

[[ -f "$BRIEF" ]] || { echo "brief not found: $BRIEF" >&2; exit 2; }
PROMPT="$(cat "$BRIEF")"

# Validate the whole selection before a background review creates any files.
for tool in $QA_TOOLS; do
  case "$tool" in
    codex|grok|claude|agy|kimi|muse|MiniMax-M4|glm-5.4|qwen4-max) ;;
    *) echo "unknown QA tool: $tool" >&2; exit 2 ;;
  esac
done

run_tool() {
  local tool="$1"
  case "$tool" in
    codex)  codex exec -s read-only --ephemeral -C "$ROOT" "$PROMPT" ;;
    grok)   grok -p "$PROMPT" --cwd "$ROOT" --no-memory ;;
    claude) claude -p "$PROMPT" --allowedTools "Read,Grep,Glob" ;;
    agy)    (cd "$ROOT" && agy --sandbox --print="$PROMPT") ;;
    kimi)   (cd "$ROOT" && kimi --prompt "$PROMPT") ;;
    muse)   (cd "$ROOT" && muse exec --disable-write --disable-shell "$PROMPT") ;;
    MiniMax-M4|glm-5.4|qwen4-max)
      ax-code run --sandbox read-only --dir "$ROOT" --model "defai-01-ax-trust-com/$tool" -- "$PROMPT" ;;
  esac
}

write_review() (
  local tool="$1" out="$2" draft
  draft=$(mktemp "$out.tmp.XXXXXX") || exit 1
  trap 'rm -f "$draft"' EXIT
  run_tool "$tool" >"$draft" || exit 1
  if ! grep -q '[^[:space:]]' "$draft"; then
    echo "reviewer returned an empty response" >&2
    exit 1
  fi
  mv -f "$draft" "$out"
)

declare -a pids=() names=()
existing=0
for tool in $QA_TOOLS; do
  out="$ROOT/docs/reviews/$DATE-$TOPIC-$tool.md"
  if [[ -s "$out" && "${FORCE:-0}" != "1" ]]; then
    echo "skip $tool: $out exists (FORCE=1 to overwrite)"
    existing=$((existing + 1))
    continue
  fi
  command_name="$tool"
  case "$tool" in MiniMax-M4|glm-5.4|qwen4-max) command_name=ax-code ;; esac
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "skip $tool: $command_name not on PATH"
    continue
  fi
  write_review "$tool" "$out" 2>"$out.err" &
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
    echo "nothing to do: kept $existing existing review(s)"
    exit 0
  fi
  echo "no QA tool ran" >&2
  exit 2
fi
exit "$rc"
