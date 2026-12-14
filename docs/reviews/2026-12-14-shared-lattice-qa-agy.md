### 審查結論：查無可重現的阻擋問題

1. **單筆與多筆建樹共用（[ax_lattice.py](../../ax-engine-sglang/ax_engine_sglang/ax_lattice.py#L191-L247)、[ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L24-L149)、[tree_ops.py](../../ax-engine-sglang/ax_engine_sglang/tree_ops.py#L7-L102)、[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L181-L235)）**
   - **分數、排序與剪枝**：`LatticeBuilder.run` 經 `build_trees(..., lmax=lmax)` 呼叫 `beam_tree_batched(need_spine=False)`；`S=15, M=16, N∈{16,32,64}` 時 `W=max(N-1,M)`、分數累加、`chain_first`（`big=10000.0`）、`lmax` 與 `topk` 後依 `ss*W + rank` `argsort` 的同分排序均與 `tree_ops.beam_tree` 一致。
   - **遮罩、型別與索引**：`tree_arrays` 4 次倍增可覆蓋深度 31（>`S=15`），`anc` 為 `float32`，`parent/depth/nxt/sib/cidx` 為 `int64`；`LatticeBuilder.run` 以 `tokens[0].long()` 保留原本 `torch.cat` 的 `int64` 型別。[test_btree.py](../../ax-engine-sglang/tests/test_btree.py#L44-L180) 已對照驗證 `N=16/32/64`、同分全零、遮罩、型別與 `need_spine=False`。
   - **未覆蓋缺口**：`defaults.py` 預設 `FC1_COMPILE_BUILD=1`，但 `test_btree.py` 僅直呼 `LatticeBuilder.run(obj)`，未測 `torch.compile(fullgraph=True)` 搭配 `CUDAGraph`（尤其 `run` 內動態 `import build_trees`）。建議補測 `compile_build=True` 的 CUDA Graph 重放。

2. **`AX_GDN_TREE_FINISH` 條件與驗證盲點（[ax_gdn_verify_tiles.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py#L37-L47)、[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L150-L187)、[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L1072-L1076)、[bench_tree_finish.py](../../benchmarks/sglang/bench_tree_finish.py#L24-L139)）**
   - **條件誤用風險低**：`defaults.py` 僅於 SM110、`(48,48)`、`head_dim=(128,128)`、`FC1_FUSED=1`、`FC1_TREE_N∈{16,32}` 開啟；`tree_finish_launch` 再檢核形狀與 `bf16/fp32` 型別，不符時回傳 `{}`。惟未檢核 `q/v` 連續性與 `pool` stride，且手動於非目標硬體開啟會靜默退回。
   - **微基準盲點**：`bench_tree_finish.py` 僅測 8 層、`pool` 僅 9 槽位（約 28 MB，易駐留 L2），無法反映 48 層真實 `ssm_states` stride、L2/DRAM 競爭，亦無 GEMM/Attention/Conv/Snapshot 與端到端排程開銷。

---

### 低風險單請求加速點與兩台 Thor 驗證方案

- **具體加速點**：[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L153) 在單請求（`bs=1`）一律呼叫 3 段式 `tree_gdn_split`。在 [tree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/tree_kernels.py#L36-L108) 為現有單核心 `tree_gdn_fused`（`N≤32`）補上 `state_indices`（比照 `_tree_finish` 的 `HAS_SLOT`）與 `y.dtype` 輸出，單輪驗證可省 `48×2=96` 次 kernel launch 及 `X` 全域記憶體讀寫。
- **測量方案**：於兩台 Jetson Thor 運行 `Qwen3.8-27B NVFP4`（`FC1_TREE_N=32`、`AX_GDN_TREE_FINISH=1`、`bs=1`），各自執行多組對照伺服器 A/B 測試（code/math/chat 各 ≥24 prompts），比較端到端平均請求時間與輸出 tok/s，並對照 profile 確認 GDN verify 佔比下降。
- **停止條件**：雙機單請求端到端加速 `<1.5%`（低於機台波動）或因 register/shared-mem 壓力造成退化即停止。
- **精度驗收**：隨機與 trace 輸入下 `tree_gdn_fused` 與 `tree_gdn_split` 輸出逐位元相等；端到端 24/24 greedy prompts 輸出與現有基線完全一致。
