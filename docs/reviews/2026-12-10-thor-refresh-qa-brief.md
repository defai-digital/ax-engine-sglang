# Thor 1.0.0 refresh and QSFP test design review

Read only. Do not edit files, start benchmark or server processes, or contact the
Thor hosts. Review the design and analysis independently of the other reviewers.

Read in this order:

1. `README.md`, the current and historical Jetson Thor sections.
2. `results/jetson_thor_tendem/REPORT.md`, the historical frozen workload.
3. `benchmarks/sglang/bench_thor_v1_refresh.py`, the 1.0.0 single-host rerun.
4. `benchmarks/sglang/bench_thor_qsfp.py`, the interconnect and two-rank smoke test.
5. `docs/reports/2026-11-19-jetson-thor.md`, the earlier two-node experiment.

The single-host rerun pins stock SGLang 1.0.0 and builds AX 1.0.0 from a fixed
source revision. Only identical, successful lanes on both hosts get an equal
host-weight mean. Compare the BF16 drafter matched by checkpoint. Do not
substitute results of different inference runtimes, quantization, or prompt
workloads. A startup refusal is not a performance datapoint.

After the local runs, reserve both hosts for a socket-only PP2 autoregressive
A/B, then release them. Measure an idle management link and a single dedicated
QSFP lane separately from inference. Leave the management routing intact. Do
not recommend 4x25GbE reflashing or assume that higher TCP goodput speeds up
autoregressive decoding. Integrated DFlash and AX GDN Replay are not PP2
configurations.

Reply in Markdown with a verdict, up to three prioritized findings with file
references and concrete remedies, and a sentence on what the evidence would
and would not establish. Focus on measurement fairness, real network path
attribution, and reproducibility.
