# Design discussion: move AX Engine from SGLang 1.0.0 to SGLang 1.0.1

Read only. Do not edit files, start servers or contact any host. No progress notes.
We want your judgement on the approach, not a line review. Disagree where you see reason to.

## Layout of this directory

- `ax-engine-sglang/ax_engine_sglang/`: the plugin. It patches SGLang at startup.
- `upstream/1.0.0/sglang`, `upstream/1.0.1/sglang`: the Python sources of the two wheels.
- `upstream/anchors-1.0.1.txt`: our static integration check against 1.0.1 (8 errors; 0 on 1.0.0).
- `upstream/symbols.txt`: every SGLang symbol the plugin imports whose code or signature changed.
- `upstream/gone.txt`: names the plugin uses that no longer exist anywhere in 1.0.1.

## Facts

- The published AX 1.0.1 pins `sglang==1.0.0`. The plugin refuses other versions unless
  `AX_ALLOW_UNTESTED_SGLANG=1`. When we moved from SGLang 0.5.23 to 1.0.0 we dropped 0.5.23.
- SGLang 1.0.1 has about 2,300 commits over 1.0.0. It pins torch 2.15.0 for CUDA 13.4 (was 2.14.1),
  FlashInfer 0.7.7 (was 0.7.4) and sglang-kernel 0.4.12. The cu134 torch wheels, x86_64 and aarch64,
  are only on download.pytorch.org; PyPI's default torch 2.15 is built for CUDA 13.2, and pip
  ignores SGLang's uv index setting.
- Our two Jetson Thor hosts have driver 595.78, which reports CUDA 13.2. We have not tested cu134 there.
- `worker_gen.py` builds the tree worker by exact text edits of the installed `dflash_worker_v2.py`.
  In 1.0.1 the grammar-tree anchor is gone. Sampling parameters moved to a table indexed by request
  slot (`stage_sampling_params` is now `prepare_step`), verify logits go through
  `sampling_pipeline.bind_verify` / `verify.adjust` / `verify.commit`, and the accept result is an object.
- `run_eagle_verify`, used by our tree verify (`fc1_branch64.py`), lost `metadata_ready_pre_pad`;
  `grammar_barrier` became `sampling_barrier`.
- GDN state commit: AX uses a raw-input fold (`ax_gdn_chain_replay.py`). SGLang's own
  `--enable-linear-replayssm-spec` uses a compact ring for GDN in both versions; 1.0.1 adds an SM100
  kernel for it (#55046) and a tuple replay (#42388). Its raw fold now also serves Mamba2.
- 1.0.1 also adds a fused DFlash2 candidate selection for SM100 (#50621) and raises the default decode
  graph ceiling on 20 to 35 GiB GPUs (#53433). Both can change our baseline.
- All published AX speed results, and the qualification table, are for SGLang 1.0.0.
- GPU time is rented (H200, B200, RTX PRO 6000, RTX 5090); the two Thor hosts are free to use.

## Questions

1. Support only 1.0.1 in the next AX release, or 1.0.0 and 1.0.1 together? What would make you change
   your answer?
2. Is exact-text patching with a hard failure still the right mechanism for `worker_gen.py`, or should
   the tree branch move to a subclass or upstream hooks that 1.0.1 now offers? Name the hooks.
3. For GDN replay, port our raw fold as it is, or adopt SGLang's implementation? What evidence decides?
4. Which runtime changes would our static checks miss and be most likely to give wrong tokens
   silently, rather than a crash? Point to code in both versions.
5. The smallest GPU validation, in order, that would justify a release, and what may be skipped.
   Which parts can the Thor hosts cover before we rent anything?
6. Installation: how should users get the cu134 torch build without a manual step, and what should the
   installer or `doctor` check?
7. Which step would you do first, and what are we not asking that we should?

## Answer format

At most 700 words. One short section per question with a clear recommendation first. Cite
`path:line` for claims about code. Mark each claim you did not confirm in the sources as unconfirmed.
