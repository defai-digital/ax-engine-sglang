# Qwen4 routed expert and MoE backend follow-up

Read-only. Do not start a server, use a GPU or edit files.
Read `results/qwen4_rtx5090_warm_state/REPORT.md`, then
`benchmarks/sglang/probe_qwen4_moe_backend.py` and its launcher.

The mixed-precision checkpoint has NVFP4 weights for the routed expert
layers and separate quantization for other weights. Prior Nsight target
verify windows contain Marlin MoE kernels. The follow-up uses the pinned
SGLang expert recorder in a separate diagnostic launch to capture the
per-forward top-k expert IDs. It compares AUTO against the only initially
selected alternative, FlashInfer CUTLASS, at unchanged graph and request
settings on an RTX 5090. The candidate must start and return valid samples
before ABBA timing. No throughput figures from recorder or JIT startup
enter the comparison. Greedy token equality remains a diagnostic.

Return up to three concrete review findings. In particular distinguish
expert loads from graph/padding dimensions, kernel backend from requested
server flag, and failed startup from a measured performance loss.

## Decisions after review

The ABBA run now requires an explicit successful streaming feasibility
launch, caps JIT build concurrency, and keeps recorded expert routes
separate from timed serving. Exact output counts do not establish
quality. The report distinguishes observed routing IDs, hypothetical
padding and captured CUDA kernels from the requested runner flag.
Each launch checks the resolved flag before driving its timed workload,
and the consolidated comparison is only published after both pairs pass.

Codex, Grok, Claude Code, agy, Muse, MiniMax M4, GLM 5.4 and Qwen4 Max
reviewed the design or the measurement protocol. The feedback converged
on counting restarts as the independent units, recording kernel identity
separately from launch flags, and treating successful full-length streams
as a feasibility check rather than an output-quality gate. Source and
prior kernel receipts settled a disagreement about AUTO. The pinned AX
Qwen4 DFlash2 launcher does not inject CUTLASS, and upstream SGLang's
SM120 default rule for `modelopt_fp4` does not match this mixed checkpoint.
For a future near-tie, add the mirrored BAAB block and a workload with
independent output-quality checks before proposing a new default.
