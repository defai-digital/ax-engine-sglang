APPROVE

經唯讀檢視工作樹，未發現具體的正確性回歸（regression）。**前述五項問題皆已實際修復**：

1. **非恆等（non-identity）GDN slot 對應不一致（已修復，CPU 邏輯已確認；實際 SGLang pool 行為屬 GPU 執行期路徑）**
   - [qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L17-L18) 定義共用的 `live_gdn_slots()`，依序呼叫 `pool.translate_mamba_indices(pool.get_mamba_indices(req_pool_indices)).long()`，與 [test_gdn_chain_replay.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_gdn_chain_replay.py#L85-L90) 的既有慣例一致。
   - [qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L168-L169) 與 [qwen4_state_reference.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L284-L318) 的 `StateReference.compare_next_logits()` 皆改為呼叫 `live_gdn_slots()`，並由 [test_qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_commit_probe.py#L35-L45) 驗證。

2. **`summarize()` 輕信快取的 `expected_*` 欄位（已修復，已確認）**
   - [qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L36-L40) 與 [L72-L81](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L72-L81) 改為以 `plan_greedy_commit(row["draft"], row["predicted"], len(row["predicted"]), ())` 重新計算每次 commit，並與 `expected_tokens`、`expected_commit_len`、`worker_tokens`、`commit_len`、`visible`、`finished` 及 `published_lengths` 比對，與 [contracts.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/contracts.py#L19-L36) 及 [audit_linear_verify.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/audit_linear_verify.py#L62-L81) 一致。
   - 註：[qwen4_state_reference.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L109) 的 `summarize_reference()` 仍讀取 `row["expected_commit_len"]`，但在 CLI 主程式 [L423-L426](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L423-L426) 會先經過 `summarize()` 驗證，未構成回歸。

3. **Draft KV 層 ID 位移驗證漏洞（已修復，已確認）**
   - [qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L33-L35) 要求 `sorted(layer["layer"] for layer in layers) == list(range(draft_layers))`，可攔截位移的層 ID（例如僅有 layer `1`），已由 [test_qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_commit_probe.py#L79-L83) 覆蓋。

4. **`summarize_reference()` 未檢查 `sum_abs` 與 `unequal` 一致性（已修復，已確認）**
   - [qwen4_state_reference.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L84-L92) 在 `checked()` 新增 `(m["sum_abs"] == 0) != (m["unequal"] == 0)` 與 `m["max_abs"] <= m["sum_abs"]` 檢查，並由 [test_qwen4_state_reference.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_state_reference.py#L62-L66) 覆蓋。

5. **字串型布林值（如 `"false"`）與無效元素數量通過檢查（已修復，已確認）**
   - [qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L30-L59)、[L74-L77](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L74-L77) 與 [qwen4_state_reference.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L85-L86) 對所有證據旗標與 `finite`/`equal` 強制檢查 `type(...) is bool`，並對 `elements` 強制檢查 `type(...) is int` 且 `>= 1`，已由 [test_qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_commit_probe.py#L53-L65) 覆蓋。

**未以本機執行確認之 GPU 僅限假設**：`StateReference.compare_next_logits()` 與 `live_gdn_slots()` 在真實 SGLang GPU 模型執行期（含非恆等 `translate_mamba_indices` 與 CUDA 圖關閉條件）下的實際張量形狀與槽位對應，僅透過靜態閱讀與 CPU 單元測試檢視，未在本機 GPU 上實測。
