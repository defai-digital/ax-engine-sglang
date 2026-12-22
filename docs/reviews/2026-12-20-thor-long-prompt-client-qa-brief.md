# Thor long-prompt client QA

Read only. Review the working files, including untracked benchmarks.
Do not run services, contact hosts, read private settings, edit files,
run tests, consult another model or fetch data. The extended 8,192-token
trials are planned. Review the proposed method and executable checks.

Read in order.

1. [Client](../../benchmarks/sglang/check_thor_capacity.py) and
   [tests](../../ax-engine-sglang/tests/test_thor_capacity.py).
2. [The stream helper](../../benchmarks/sglang/bench_tree_core.py),
   [response checks](../../benchmarks/sglang/bench_27b_nvfp4.py)
   and [server metadata](../../benchmarks/sglang/bench_thor_sustained.py).
3. [Workload description](../../benchmarks/sglang/README.md#kv-capacity-at-the-context-limit-on-thor),
   [comparison](../../results/thor_nvfp4_hotpath/REPORT.md#testing-8192-token-requests)
   and [equivalent commands](../../results/thor_nvfp4_hotpath/REPORT.md#launching-at-8192-tokens).

Check whether the extended client still measures the published
shorter tests, correctly associates per-request TTFT when order is
reversed, distinguishes capacity from repeatability, and catches
changes after a stop or retraction. Look for a defect that can
actually misstate an outcome on the dedicated server. Consider
the measurement limits of a sampled scheduler metric.

Use at most 300 words. Return a verdict, up to three concrete issues
in descending order with file and function, a way to reproduce each
and a minimal fix or test. If you find no blockers, name one limit
the performance report should state. Skip unrelated style changes.
