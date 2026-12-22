1. **各路径的风险**
   - **Qwen4**：八槽总 KV 为 `8 × (8,192 + 256) = 67,584`。physical table 必然超过 QSA 的 2,048 上限，因此 short-QSA 会回退 native indexing（`ax-engine-sglang/ax_engine_sglang/qsa_short_context.py:41`）。4,096 实测已发生此回退，且 throughput 模式在 3,072-token prompt 出现跨次输出变化（`results/thor_nvfp4_hotpath/REPORT.md:1677`、`:1694`）。draft subset 只看最近 64 个 ID，且会改变 proposal distribution（`ax_dflash_draft_vocab.py:39`），不能当作等价路径。较小 KV pool 曾使八槽只能运行七个请求（`REPORT.md:1736`）。
   - **Tendem**：deterministic 配置应保留 64-token pages、32 nodes、draft width 16，总 KV 为 `8 × (8,192 + 512) = 69,632`（`run_tendem_thor.sh:53`、`:70`）。更多 prompt 会跨越 1,024 chunk；既有 512/1,024 实验曾改变并发回复，较小 pool 也出现 retraction（`REPORT.md:2116`、`:2340`）。unchunked 虽提供参考输出，但长 prompt p95 TTFT 明显较差，且统一内存峰值仍需观察。

2. **受控比较**

   仅比较 deterministic 路径：以各自改成 8,192 context、上述 KV budget 的等价 AX 命令为 baseline，固定宽度、graph list、输入、请求顺序及 warmup，用 ABBA 冷启动只改变 `--chunked-prefill-size`（现行值对一个明确候选值）；记录 C1、八请求 fixed/reversed-stream 的 TTFT、p95 与整组完成时间。**任一并发输出不同于同服务器 serial C1，或发生 retraction，即失败**；这只是该 workload 的 repeatability，不宣称 target-only/AR parity。扩展 `check_thor_capacity.py`，用 8,128+64、8,064+128 两组双向 burst，要求四次均观察到八槽且 `num_used_tokens` 覆盖输入总长，日志无 retraction、结束后 KV 归零；120 ms sampling 可能漏掉短暂满载（`REPORT.md:2590`）。

3. **通过后的仓库内容**

   只暴露 opt-in 的 8,192 context/KV/chunk launcher 参数与测量报告，保留现有默认值。occupancy client 应从 `/server_info` 读取 context，取代 1,792/4,096 硬编码（`check_thor_capacity.py:236`），并保存有效配置、原始延迟、occupancy、retraction 与 digest。无需新增 attention 或插件 hot-path 开关。
