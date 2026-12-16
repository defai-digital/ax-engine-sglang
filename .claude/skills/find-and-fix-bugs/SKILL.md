---
name: find-and-fix-bugs
description: >-
  Find, reproduce, and fix bugs with minimal scoped patches. Use when asked to
  debug a failure, add regression or end-to-end tests, verify fixes, run
  read-only QA with Grok, Muse, and Agy, or delegate bounded non-overlapping
  coding or review work to DeepSeek through AX Code. Includes final diff review
  and committing only when explicitly requested.
---

# Find and Fix Bugs

## Before Editing

1. Read `AGENTS.md` and any nearby repository instructions.
2. Inspect `git status` and `git diff`; preserve all pre-existing user changes.
3. Run the commands below from the repository root. Locate the smallest code
   path involved using repo search, tests, and logs before broad refactoring.

## Reproduce First

- Capture a concrete failing signal before editing: a failing regression test
  or reproducible runtime evidence (command, input, environment, output).
- Add tests only where the project already has tests. For plugin changes in
  this repo, run `python -m unittest discover -s ax-engine-sglang/tests`; for
  other areas, use the original failing command and the relevant project suite.
- Prefer the smallest failing test that proves the reported behavior.
- If the bug cannot be reproduced, stop before editing and report the missing
  information or environment limitation; do not guess at a fix.

## Fix the Root Cause

1. Trace the execution path and identify the root cause.
2. Make the smallest scoped fix; do not refactor unrelated code.
3. Check nearby code for the same defect pattern when relevant.
4. Re-run the reproduction check and confirm it now passes.

## Bounded Delegation

Use AX Code with DeepSeek only when it adds value for a bounded, independent
task:

```bash
ax-code run --model defai-01-ax-trust-com/deepseek-flash \
  --sandbox workspace-write --dir "$PWD" \
  -- "<bounded coding task with exact file paths and ownership>"
```

Use `--sandbox read-only` instead for an independent review. Specify exact
paths, ownership boundaries, expected output, and validation commands to avoid
concurrent edits.
- Never run concurrent writers on overlapping files. In the delegation prompt,
  forbid edits outside the assigned paths and prohibit commits, pushes, and Git
  configuration changes.
- After delegation, immediately inspect its diff and verify it stayed within
  the assigned paths before building on its work. Stop and report any boundary
  violation without reverting pre-existing user changes.
- Skip delegation for trivial fixes or when it adds no value.

## Verify the Fix

- Run focused tests for the changed code.
- Run the relevant standard test suite and the original end-to-end scenario.
  For research changes, also run the relevant smoke configuration required by
  `AGENTS.md`.
- Never claim success when any required check is red, skipped, or unrun.
- Report exact commands and observed results, including failures.

## Read-Only QA Review

For non-trivial fixes, write a dated read-only brief to
`docs/reviews/YYYY-MM-DD-<topic>-qa-brief.md` containing instructions, an
ordered reading list, and the required answer format. Run:

```bash
QA_TOOLS="grok muse agy" scripts/run_qa_review.sh \
  docs/reviews/YYYY-MM-DD-<topic>-qa-brief.md <topic>-qa [DATE]
```

Reviewers must stay read-only. Snapshot the working-tree status before and
after review; if a reviewer modifies files, mark it failed, stop, and report
without reverting pre-existing user changes. Check the exit status and every
expected output; report failed, empty, or missing reviewers explicitly and
never describe a partial panel as complete. Triage each finding against
evidence; fix valid issues and re-run affected checks. Summarize agreements and
disagreements. Skip the panel for a trivial fix where a three-model review adds
no value.

If `scripts/run_qa_review.sh` is unavailable, run these read-only direct CLI
fallbacks from the repository root with self-contained prompts and no write
permissions. Grok has no explicit read-only flag in this invocation, so its
brief must forbid file edits and shell commands; the status checks above still
apply. Save non-empty answers using the same `docs/reviews/` naming convention
and preserve non-zero exit codes:

```bash
grok -p "<brief>" --cwd "$PWD" --no-memory
muse exec --disable-write --disable-shell "<brief>"
agy --sandbox --print="<brief>"
```

Keep existing review files unless overwrite is explicitly intended; use
`FORCE=1` with the review script to replace them. Never reuse an old answer as
evidence for a different diff; choose a new topic or rerun the reviewer.

## Finalize

1. Inspect the final `git diff` and remove task-generated temporary probes and
   empty `.err` logs; leave unrelated pre-existing files untouched.
2. Stage only files belonging to this task, including intended QA briefs and
   answers when repository conventions require them.
3. Create an imperative git commit only when the user explicitly requests one
   (for example `Fix: ...`), and never push unless explicitly requested.
4. Report what changed, verification results, and any unverified gaps.
