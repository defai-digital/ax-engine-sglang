### 結論：**Conditional（有條件放行）**
**最強理由**：程式碼層的安裝順序、回滾（`compat.installation`）、混批貪婪分流與未支援裝置/版本防護皆已到位，但 [REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md) 尚有進行中的最終啟動器實測，且部分 SGLang 執行期行為（例如單一長提示詞在 `--max-prefill-tokens 1024` 下的准入）屬執行期假設，需等實機收尾確認。

---

### 發現（依嚴重度排序）

1. **中 — 長提示詞准入依賴 SGLang 1.0.0 執行期假設**
   - **位置**：[run_tendem_thor.sh](../../benchmarks/sglang/run_tendem_thor.sh#L34-L35)、[run_tendem_thor.sh](../../benchmarks/sglang/run_tendem_thor.sh#L54)
   - **觸發條件**：`deterministic` 設定 `--chunked-prefill-size -1` 與 `--max-prefill-tokens 1024`，但 `--context-length 4096`。此設定假設 SGLang 1.0.0 在批次為空時允許單一 >1024 token 的提示詞繞過預算上限；若未繞過，1025–4096 token 的請求將無法 prefill。
   - **最小驗證/修正**：於 Thor-02 實機測試單一 >1024 token（如 3,904 token）請求；若遭拒絕，將 `--max-prefill-tokens` 設為 `4096`（維持 1024 prefill graph 列表）。

2. **低 — 持續負載檢查未驗證與 C1 的跨並發一致**
   - **位置**：[bench_thor_sustained.py `measure`](../../benchmarks/sglang/bench_thor_sustained.py#L63-L112) 與 [`main`](../../benchmarks/sglang/bench_thor_sustained.py#L150-L161)
   - **觸發條件**：`--require-exact` 僅比對同並發（C4/C8）各 pass 與 pass 1 的一致，以及測試前後 12 筆 C1 `sentinels()`，未比對 pass 1 與 C1 基準。
   - **最小修正**：報告中將此項限縮為「同並發跨輪次重複性與狀態復用」，或為 `bench_thor_sustained.py` 增加選用的 C1 `--reference` 比對。

3. **低 — 混批檢查僅覆蓋固定批次 `/generate`**
   - **位置**：[check_qwen4_mixed.py `audit`](../../benchmarks/sglang/check_qwen4_mixed.py#L59-L91) 與 [`server_settings`](../../benchmarks/sglang/check_qwen4_mixed.py#L94-L107)
   - **觸發條件**：`/server_info` 無法確認 `AX_DFLASH_MIXED_GREEDY=1` 是否生效，且 `audit()` 僅測固定 128-token `/generate` 批次（`3*slots//4` greedy + `slots//4` sampled），未測串流補位。
   - **最小測試**：搭配伺服器啟動日誌確認 `AX_DFLASH_MIXED_GREEDY=1`，並以 [check_stream_reuse.py](../../benchmarks/sglang/check_stream_reuse.py#L155-L200) 加上 `--sampled-peers --require-exact` 驗證串流補位。

*(註：`ax_dflash_mixed.py` 的同質批次僅多一次 `is_any_greedy and not is_all_greedy` 判斷即直接返回；`ax_dflash_draft_vocab.py` 亦於 `finally` 還原 `_pool` 與重設 `_capture_subset` 並檢查儲存位址不變，未見實質缺陷。)*

---

### 可能遺漏的回歸與預設值範圍

- **可能遺漏的回歸**：在動態串流併發與斷線重試（`check_stream_reuse.py --sampled-peers --require-exact`）下，目前缺少對 `AX_DFLASH_MIXED_GREEDY=1` 的成對正/負對照門檻，無法單獨區分失敗是來自混批 tie-breaking 還是排程批次變化。
- **一般預設值是否超出測試範圍變更**：**否**。[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py) 的自動變更（`_plan_qwen4_thor` 與 `_thor_tree_pair` 的 deterministic Triton/matmul 選擇、停用自適應節點表）皆嚴格限縮於單卡 SM110（`capability == (11, 0)`、`tp=pp=dp=1`）與對應 NVFP4 模型；`AX_DFLASH_MIXED_GREEDY`、`AX_DFLASH_DRAFT_VOCAB`、`AX_GDN_TREE_INVERSE`、`AX_BTREE_FUSED_BUILD` 與 `AX_QSA_SHORT_CONTEXT` 均維持 opt-in，未影響 SM120、多卡或非 NVFP4 預設值。
