本次僅靜態審查，未執行測試；硬體結果採用指定報告與題述證據。

1. **高（假說，最高風險 fallback）— graph-eligible 不代表 sampler 已執行。**
   `ax-engine-sglang/ax_engine_sglang/worker_gen.py:44`（`generate`）以 `draft_out.can_run_graph` 判定 features ready；`ax_lattice.py:233`、`ax_btree.py:295` 隨後直接讀取 sampler buffers。若 graph 符合條件但實際 eager fallback、capture tail 未執行，B1 與 B2–B4 會用上一輪 lattice 建樹，造成候選品質與接受率靜默崩跌。最小測試：令 `can_run_graph=True`、實際不寫 sampler，對 B1/B2–B4 放入不同 sentinel，要求轉 chain 或偵測未寫入。緩解：改用「本輪 replay／sampler 已完成」訊號，而非資格旗標。

2. **中（驗證缺口）— SM110 QSA 尚缺原生 same-forward 邊界證明。**
   `qsa_short_context.py:24`（`forward_cuda`）、`qsa_prefill.py:16`（`paged_blocks`）在 2,048-token 邊界、padded verify counts 與 graph replay 下，若順序或 padding 不同會選錯 attention blocks。`bench_qsa_prefill.py:12` 的 reference 與 candidate 共用相同公式，不能取代原生 oracle。最小測試：SM110 同一 forward 比較全部 index／順序／padding，changed-input graph 覆蓋 511/512/513 blocks、2,044–2,048 tokens，以及 `row_width` 2,048→2,049 fallback。

3. **中—SM110 MoE 預設在 config 讀取失敗時退回已知故障路徑。**
   `defaults.py:858`（`plan`）依賴 target/drafter config；`defaults.py:1111`（`read_json`）將讀取錯誤轉成 `None`。暫時性 cache/Hub 讀取失敗會略過 Qwen4 分支，不再補 CUTLASS/BF16，可能重現 TRT-LLM `g1_scale_c` warmup 失敗。最小測試：分別模擬 target、drafter 單次讀取失敗；要求明確啟動錯誤或要求顯式 backend/KV flags，並核對 resolved `/server_info`。

4. **中（量測）— refresh harness 強制 16-node policy，不能支持固定 32-node 或 buffer-reuse 的提速結論。**
   `benchmarks/sglang/bench_thor_v1_refresh.py:110` 設 `AX_BTREE_NODES_BY_BATCH="2:16"`。175.6 對 154.6 tok/s 且僅 1/24 序列一致，混合了 policy、輸出與接受率差異；grouped 134.2 對 134.5 亦未顯示收益。證偽方式：兩臂固定 `AX_BTREE_NODES_BY_BATCH=0`，要求 buffer-reuse 前後 token 與 accept-length 一致，做反向順序重複量測；若優勢消失即撤回提速宣稱。16/32 policy 比較應另報接受數與 round 時間。

**建議**
- **SM110 MoE launch default：Ship**，依既有 live-server 證據；補第 3 項降級測試。
- **Bounded QSA SM110 port：Hold**，等待 same-forward oracle 與近邊界測試。
- **DFlash2 graph buffer reuse：Hold**，先確認第 1 項 fallback 語意並完成 B1、B2–B4 changed-input 整合驗證。
