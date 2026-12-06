本次針對指定檔案（[qwen4_state_reference.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py)、[test_qwen4_state_reference.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_state_reference.py)、[qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py)、[test_qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_commit_probe.py)、[audit_linear_verify.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/audit_linear_verify.py)、[test_linear_verify_audit.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_linear_verify_audit.py)，以及相關的 [contracts.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/contracts.py) 與 [ax_gdn_chain_replay.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py)）進行唯讀審查後，**未發現可由程式碼直接證實的正確性錯誤（concrete correctness bug）**。

（註：在沙盒環境執行 `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests` 共 582 項測試，其中 572 項通過、8 項略過，另有 2 項 `test_runtime_tools.py` 因沙盒禁止網路 socket 連線而失敗。）

以下列出目前測試覆蓋不足、最具驗證價值的邊界案例：

1. **`replay_prefix` 的半精度捨入、bias 與較大卷積視窗**
   - 位置：[qwen4_state_reference.py:11-53](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L11-L53)
   - 現況：[test_qwen4_state_reference.py:82-106](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_state_reference.py#L82-L106) 僅測試 `float32`、`round_beta=False`、`round_state=False`、`bias=None`、`weight.shape=(4, 2)` 與 `k_heads=1, v_heads=2`。
   - 缺口：實際 Qwen4 推論以 `bfloat16` 輸入執行並可能觸發 `round_beta=True`（`lines 218-219`）；`bias` 相加（`lines 34-35`）、`round_beta` / `round_state`（`lines 44-45, 49-50`）以及卷積寬度 `> 2` 的位移滑窗皆未在 CPU 測試中覆蓋。

2. **`StateReference` 線上 hook 與 `compare_next_logits` 的 slot 映射／狀態還原**
   - 位置：[qwen4_state_reference.py:195-404](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L195-L404)
   - 現況：僅 `first_trace_difference`（`lines 183-193`）有單元測試。
   - 缺口：`compare_next_logits`（`line 312`）使用 `get_mamba_indices(fb.req_pool_indices).long()`，未經 `translate_mamba_indices(...)`，而 [qwen4_commit_probe.py:153](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L153) 則有轉譯；若未來出現非恆等映射，將於 `line 315` 觸發 `RuntimeError`。此外，`capture_layer`、`compare_committed`、`compare_kv` 與 `lane()` 的緩衝區快照／還原（`lines 326-341`）及 `self.probing` 切換均缺乏 mock CPU 測試。

3. **`summarize_reference` 的多批次配對與 `native_first_divergence` 校驗**
   - 位置：[qwen4_state_reference.py:78-147](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py#L78-L147)
   - 現況：[test_qwen4_state_reference.py:32-66](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_state_reference.py#L32-L66) 僅測試 `gdn_layers=1, draft_layers=1, pair_sizes=[1]` 且 `native_first_divergence=None`。
   - 缺口：`native_first_divergence` 的合法階段與指標檢查（`lines 134-138`）、跨輪次 dtype 一致性（`lines 97-98`）、`unequal == 0` 但 `top1_diff != 0` 的拒絕邏輯（`line 130`）皆未測試。

4. **`qwen4_commit_probe` 的預算截斷與 hook 整合邏輯**
   - 位置：[qwen4_commit_probe.py:55-65](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L55-L65)、[137-340](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py#L137-L340)
   - 現況：[test_qwen4_commit_probe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_commit_probe.py) 僅驗證 `summarize()`，未覆蓋 `budget < expected_commit_len` 的尾輪截斷案例，也未以 mock 物件驗證 `forward`、`decode_output`、`accept`、`scatter`、`append_kv` 與 `write_kv` 之間的狀態傳遞。

5. **`audit_linear_verify.audit` 的邊界組合**
   - 位置：[audit_linear_verify.py:27-92](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/audit_linear_verify.py#L27-L92)
   - 缺口：`worker.emitted[-1]` 同時命中 `eos` 與 `len(visible.emitted) == budget` 的雙重終止邊界，以及 `draft=[]`（驗證寬度為 0）的合法輸入尚未納入 [test_linear_verify_audit.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_linear_verify_audit.py)。
