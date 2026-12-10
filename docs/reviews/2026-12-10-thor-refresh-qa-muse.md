## Verdict

Request changes. The single-host rerun matches the frozen block and workload shape, and the QSFP script correctly separates idle-link probes from socket-only AR inference, but a path-selection typo breaks link attribution and the refresh lacks fixed-revision and matched-drafter enforcement.

## Findings

### 1. QSFP path attribution is broken (highest priority)

[QSFP script](../../benchmarks/sglang/bench_thor_qsfp.py#L129) sets `NCCL_SOCKET_IFNAME==mgbe0_0` with a double `=`, so Docker receives value `=mgbe0_0`. NCCL can then ignore the filter and fall back to management. The bootstrap check in [QSFP confirmation](../../benchmarks/sglang/bench_thor_qsfp.py#L210) only records a flag and still returns timing as a QSFP datapoint. Counters in [QSFP counters](../../benchmarks/sglang/bench_thor_qsfp.py#L195) read only the intended interface, so a fallback would appear as a valid but misattributed result.

Remedy: use single `=`, fail the link condition unless both rank logs contain `Bootstrap : Using {interface}:`, and capture `rx/tx_bytes` on both `enP2p1s0` and `mgbe0_0` with a dominance requirement for the intended interface.

### 2. Refresh is not pinned to a fixed source and checkpoint revision

[Refresh script](../../benchmarks/sglang/bench_thor_v1_refresh.py#L23) checks only pip versions `1.0.0`, while the frozen study in [Tendem report](../../results/jetson_thor_tendem/REPORT.md#L40) records image digest, AX commit `64b2c57`, three HF revisions, and prompt receipt `2b5502ab`. [Workload loader](../../benchmarks/sglang/bench_thor_v1_refresh.py#L173) computes prompt hashes but never compares them, and `--tendem-target` and `--tendem-bf` accept any path.

Remedy: record `git rev-parse HEAD`, image digest, HF revisions or weight SHA-256, and receipt SHA in `run.json` and `launch.json`, and abort on mismatch against frozen values including `prompt_sha256`.

### 3. Headline comparison risks quantization and workload substitution

[Current Thor table](../../README.md#L225) omits drafter precision and checkpoint revision, adds C2 and C8, and reports one host. The frozen [equal-weight mean](../../README.md#L830) is BF16-matched, C1 and C4 only, and averages only identical successful lanes on both hosts. The frozen [compatibility note](../../results/jetson_thor_tendem/REPORT.md#L81) shows stock rejects the NVFP4 drafter, and AX NVFP4 led AX BF16 by 18% at C1, so cross-quant substitution would inflate the gain. The PP2 smoke in [PP2 client](../../benchmarks/sglang/bench_thor_qsfp.py#L151) uses 8 prompts with 64 tokens, not the frozen 24 prompts with 128 tokens.

Remedy: label drafter precision plus revision per row, make BF16-vs-BF16 the only headline, report `stock-nvfp4` startup refusal as incompatibility rather than a rate, and keep single-host C2/C8 and 8×64 PP2 results separate from the frozen 24×128 two-host mean.

## Evidence

Passing runs with those fixes would establish BF16-matched SGLang 1.0.0 single-host Tendem rates and the measured socket-only PP2 AR difference between management and one QSFP lane, but would not establish cross-runtime, cross-quant, or cross-workload superiority, exact-output parity, or that higher TCP goodput implies faster autoregressive decoding.
