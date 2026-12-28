# First use on a Jetson Thor, with and without prebuilt kernels

Run on 2026-12-27 on df-thor-02 (Jetson Thor, SM110, driver 595.78) with SGLang
1.0.1, FlashInfer 0.7.7, PyTorch 2.15.0+cu134 and the unreleased checkout after
1.2.0. One start per case. Both used
`ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto` (DFlash2, eight
slots, `MAX_JOBS=4`) with empty kernel caches. The models were already on disk.

| Start | Serve to ready | Lowest available host memory |
|---|---:|---:|
| With `flashinfer-jit-cache-sm110a` | 12 min 36 s | 22 GB |
| Without it | 29 min 24 s | 13 GB |

The run without the package came second, so its model files were probably still
in the page cache: the target loaded in 34 s against 108 s. That favors the
slower case.

| Phase | With | Without |
|---|---:|---:|
| FlashInfer autotune, dummy forward runs | 64 s | 297 s |
| Target prefill graph capture | 402 s | 101 s |
| After the draft graphs, up to the sampling pre-warm | 24 s | 1,018 s |

The longer prefill graph capture with the package was not explained.

`scripts/install.sh` took 5 min 38 s from an empty environment and picked the
`sm110a` package (220 MB) by itself. The quick start's `curl` request then
returned an answer. That answer contained the model's `</think>` tag, because the
launch sets no reasoning parser.

Uninstalling the package with `pip uninstall` left an empty `flashinfer_jit_cache`
directory in `site-packages`. FlashInfer 0.7.7 then failed to import until the
directory was deleted.

Not covered: the RTX 5090 defaults of `--ax-auto`, which were not started from this
checkout, and the `sm120` kernel package.

The full server logs were not kept: the copy from the host failed and the test
directory was deleted afterwards. The times above were read from those logs before
that.
