# Audit of the Thor streamed verification counts

Use read-only repository access only. Do not write files, run tests, use the
network, contact other tools or reviewers, or change a server. Answer in
English in at most 350 words. Start with a verdict. Then give up to three
findings in order of severity with file and function, a triggering response
or sequence, and one focused test per issue. Distinguish an observable
measurement error from an optional hardening suggestion. Use plain relative
repository paths.

Read in this order.

1. `benchmarks/sglang/bench_qwen4_dflash2.py`, focusing on
   `stream_request`, `stream_pass`, per-client warmup, `--verify-counts`
   and the data consumed by other clients.
2. `ax-engine-sglang/tests/test_benchmark_tools.py` covering streamed IDs
   and verification counts.
3. `benchmarks/sglang/README.md` on validating the exact Qwen4 runs.
4. `results/thor_nvfp4_hotpath/REPORT.md` sections Qwen4 without the plugin
   and Qwen4 at half occupancy.

The installed day-0 SGLang build streams IDs from the original
/v1/completions endpoint and the optional field
`sglext.spec_tokens_details.spec_verify_ct`. A details event can have no
choices. Each measured pass requests 24 times 128 tokens, ignores EOS and
records one positive verification count for every request. A four-slot
test at two clients obtained 911 request verifications for 3,072 tokens,
or 3.372 output tokens per request verification. This is not a count of
GPU graph replays. We compare both arms using the option, with the same
requests and prompt order in both. No default change is planned.

Check for silent measurement errors, changes to the default client,
and claims unsupported by the experiment. Keep unrelated performance
ideas and deployment advice out of scope.
