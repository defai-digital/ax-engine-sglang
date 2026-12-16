1. **Findings**:

- **MEDIUM** — [SKILL.md lines 22-23](/Volumes/Ext16TR0/code/ax-engine-sglang/.claude/skills/find-and-fix-bugs/SKILL.md:22): requires “Capture a concrete failing signal before editing” but doesn't say what to do when none exists. Evidence: no stop/ask clause. Smallest fix: add “If none can be captured, stop, report attempts, and ask; don't edit.”
- **MEDIUM** — [SKILL.md lines 24-25](/Volumes/Ext16TR0/code/ax-engine-sglang/.claude/skills/find-and-fix-bugs/SKILL.md:24): only documents `python -m unittest discover -s ax-engine-sglang/tests`, while [AGENTS.md lines 38-43](/Volumes/Ext16TR0/code/ax-engine-sglang/AGENTS.md:38) requires smoke configs for research changes. Smallest fix: append “For research changes, also run the relevant smoke config per AGENTS.md.”
- **MEDIUM** — [SKILL.md lines 70-72](/Volumes/Ext16TR0/code/ax-engine-sglang/.claude/skills/find-and-fix-bugs/SKILL.md:70): says “Triage each finding” but doesn't check panel failures. Evidence: [run_qa_review.sh lines 76-91](/Volumes/Ext16TR0/code/ax-engine-sglang/scripts/run_qa_review.sh:76) can skip/FAIL with `.err` and non-zero exit. Smallest fix: add “Check exit code; report skipped/FAILED tools with `.err` paths as gaps, not passes.”
- **LOW** — [SKILL.md lines 77-81](/Volumes/Ext16TR0/code/ax-engine-sglang/.claude/skills/find-and-fix-bugs/SKILL.md:77): fallback `grok`/`muse`/`agy` commands print to stdout with no save, while [run_qa_review.sh lines 53-68](/Volumes/Ext16TR0/code/ax-engine-sglang/scripts/run_qa_review.sh:53) saves to `docs/reviews/DATE-TOPIC-TOOL.md`. Smallest fix: redirect each fallback output to that path.
- **LOW** — [SKILL.md line 83](/Volumes/Ext16TR0/code/ax-engine-sglang/.claude/skills/find-and-fix-bugs/SKILL.md:83): says “Keep existing review files unless overwrite is explicitly intended” without the mechanism documented in [run_qa_review.sh lines 69-72](/Volumes/Ext16TR0/code/ax-engine-sglang/scripts/run_qa_review.sh:69). Smallest fix: change to “…intended (use `FORCE=1`).”

2. **Requirements**:

- bug reproduction: **PASS**
- scoped fixing: **PASS**
- testing: **PASS**
- three-CLI QA: **PASS**
- DeepSeek coding delegation: **PASS**
- safe committing: **PASS**

3. **Residual risks**:

- DeepSeek model string isn't documented in-repo (only MiniMax-M4/glm-5.4/qwen4-max are), so first delegation may need a name correction.
- Workspace-write delegation relies on prompt ownership, not file enforcement.
- Partial QA panel (missing CLI on PATH) must still be reported as a gap, not consensus.
