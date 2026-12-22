# Thor deterministic prefill with native page sizes

Read-only design review. Do not change files, run workloads, log in to a
device or use the network. Review the stated SGLang 1.0.0 behavior as
a hypothesis. Separate evidence from conjecture.

## Question

Tendem NVFP4 on one SM110 with fixed 32-node verification, overlap,
deterministic Triton attention, a 4,096 context and disabled radix cache
loses short-prompt speed if only one prompt can prefill at a time. An
unreleased diagnostic wrapper around PrefillAdder.add_one_req allows a
subsequent prompt only when it fits the remainder of the chunk. At eight
slots and a 1,024-token chunk it preserved all greedy rows on 32 long,
16 medium and staggered workloads. Throughput on the eight-slot short
screen was 223.63 fixed and 239.71 stream against 200.34 and 226.02 for
native single-request prefill. Long stream output rates were 74.17 and
72.44 respectively. These are one cold start per setting.

Can we get comparable speed and output stability with the stock scheduler
and no new patch? On this build PrefillAdder charges the compute budget
in page-rounded tokens on CUDA. Its exact-fill exception is for some HIP
devices. The ignore-EOS admission path and the regular admission path are
different. The GDN chunk size is 64. We will test --page-size 64, 128
and 256 with --chunked-prefill-size 1024. This could keep splits aligned
to kernel tiles. There is no evidence yet that these page settings are
valid or sufficient. Please flag implications for noncontiguous tree KV,
memory, normal EOS, context limits and request admission. Evaluate when
a simpler unchunked profile should remain preferable.

## Ordered reading

1. results/thor_nvfp4_hotpath/REPORT.md, sections on chunked prefill,
   deterministic tree startup, long prompts and prefill budgets.
2. docs/decisions/2026-12-17-thor-nvfp4.md, where a prefill chunk starts.
3. benchmarks/sglang/run_tendem_thor.sh and bench_tendem.py.
4. ax-engine-sglang/ax_engine_sglang/{defaults,config,doctor,plugin}.py.
5. ax-engine-sglang/ax_engine_sglang/{worker_gen,fc1_fused,ax_btree}.py.

## Answer format

Give three short sections under 550 words in total. Identify the safest
native experiment, the most dangerous silent failure and the tests that
could rule it out, then a quantitative adoption gate. Cite relevant
repository locations. Do not claim a result from a test that has not run.
