以下為純靜態審查；未執行 GPU、伺服器或測試。

## 1. Qwen4：優先啟用 non-atomic HC

**介入**：設定 `AX_QWEN4_STABLE_HC=1`，其餘維持原生 `DFLASH`、width 4、BF16 KV、CUTLASS MoE 與既有 prefill graphs。

- **機制**：`ax_qwen4_stable_hc.py:25-31` 只把已標記 target mixer 從 persistent split-K atomic 路徑導向 upstream compiled fallback；`ax_qwen4_stable_hc.py:73-107` 在載入後標記 target，排除 drafter。
- **證據**：Thor 報告中，同負載重複由 0–1/24 提升至 24/24，跨主機為 48/48；C4 吞吐增加 3.5%／10.9%（`results/qwen4_thor_stable_hc/REPORT.md:95-117`）。
- **替代解釋**：接受長度與生成軌跡也改變，不能把加速全歸因於 HC kernel；stable 與 native 輸出本身幾乎不一致。
- **可達穩定性風險**：同負載可重現不代表跨負載不變；C1 對 C4 仍只有 1/24 完全相同，且有首 token 差異（同報告 `:130-152`）。不得宣稱 AR parity。
- **守衛**：僅 Qwen4 MoE、SM110/SM120、TP/PP/DP1；啟動時必須完整辨識 `2 × layers + 1` 個 target mixers。`defaults.py:858-871` 讓 Qwen4 提前走原生驗證，因此 **btree、GDN replay、FC1 tree 不會執行**；width 4 也不符合 direct KV 的 width-8 守衛。 pinned 0.5.24 仍屬 `compat.py:95-105` 的未測試版本，需現有 launcher 的明確允許。
- **最小測試**：`test_qwen4_stable_hc.py`；serving 端沿用 `retest_qwen4_stable_hc.py:76-93` 的 mixer 數量與 resolved-settings 檢查，另做固定批次跨重啟 token-ID 比較及跨並發首 token 追蹤。

## 2. Tendem：先修正 batched-tree 節點策略，再評估 direct KV

**P0 介入**：mixed NVFP4 必須留在 AX `FC1_DFLASH_TREE`；將 refresh 固定的 `AX_BTREE_NODES_BY_BATCH=2:16`（`bench_thor_v1_refresh.py:108-114`）改成 SM110 自動表 `2:32,5:16`。四 slots 實際效果是所有 batched rounds 由 16 改為 32 nodes。

- **機制**：較大的樹提高每次 verify 的接受 token 數；`defaults.py:597-658` 的既有量測認為 16-node 的成本交叉點約在五请求，而非兩请求。
- **證據／假設**：tree32 整合版在 BF16 drafter 上 C8 加速 7.77%，且 verification/s 增加 6.95%（`results/sglang_v1_tree_thor_2026-12-14/REPORT.md:56-80`）；**對 mixed NVFP4、四 slots 的 16→32 淨收益仍是待測假設**。
- **替代解釋／風險**：排程成員、prefill 與接受軌跡均會改變輸出；既有連續請求 C8 僅 71.5% paired IDs，七例首 token 已不同。mixed loader 只在 tree 安裝（`plugin.py:267-272`、`tendem.py:52-69`），stock `DFLASH` 不適用。
- **熱路徑成本**：Triton mirrorless 條件不成立時，`fc1_branch64.py:54-77` 會執行 `prefix.detach().to("cpu")`，造成每輪 GPU→CPU readback；應以 `btree_fast` 統計確認快路徑，而非只看啟動參數。
- **守衛／測試**：保持 fused tree、replay、chain width 8、Triton full-mask 與有效 reservation；跑 `test_branch_state.py`、`test_btree.py`，並記錄 `btree_nodes`、verification counts、固定批次完整 token IDs。

**P1 才單獨測** `AX_DFLASH_KV_DIRECT=1`：它只在 BF16 NHD pool、無 SWA、width 8 chain append 生效（`ax_dflash_kv_direct.py:83-116`），tree16/32 會 fallback。先用 `gpu_dflash_kv_graph_check.py --direct` 要求 KV bit-exact，再決定是否做 serving A/B。

## 成對 serving 實驗與退件條件

每台主機至少六組新 process AB/BA，交替啟動順序；只改上述單一開關。固定 checkpoints、prompts、seed、C1/C2/C4、128-token greedy 輸出，另加入固定批次及 8-token streaming TTFT。

出現任一啟動／請求錯誤、預期 mixer／graph／`btree_fast` 未生效、同臂固定批次重複不一致，即退件。吞吐幾何平均未改善，或短回覆 p95 TTFT 惡化超過 5%，也退件；連續請求的輸出差異率不得高於各臂自身重啟基線。
