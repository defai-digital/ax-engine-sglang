**Verdict.** 指定章節的最終數字與 `profile-choice.json`、`qPeak`/`qTileTail`/`tPeak*`、`after_stress`、`validation.json` 相符。換輪子（Qwen4 +0.37%、Tendem −0.09%）與換整段指令有分開寫；逐請求 p95 與 per-pass p95 有區分。啟動建議有一處會開到不同 profile。

**須改**

1. `README.md`（Jetson Thor）與 `results/thor_nvfp4_hotpath/REPORT.md`「Choosing a launch」把 `bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8` 當成 width 8（45.16 s）。`benchmarks/sglang/run_qwen4_5090.sh` 第 72 行是 `QWEN4_TUNE_WIDTH=${QWEN4_TUNE_WIDTH:-8}`。同一節又要設 `QWEN4_TUNE_WIDTH=4` 跑短流。未清掉時該指令會啟動 width 4，不是 45.16 s 的 profile。

2. `results/thor_nvfp4_hotpath/REPORT.md` 第 37 行：八槽 Tendem launcher 比較寫「4,096 KV positions per slot」。`benchmarks/sglang/run_tendem_thor.sh` 的 throughput 是 `--max-total-tokens $(((4096+64)*slots))`，每槽 4,160。

**審查範圍.** 唯讀工作樹；未重跑、未開 repo 外 log、未核對未點名的 JSON。
