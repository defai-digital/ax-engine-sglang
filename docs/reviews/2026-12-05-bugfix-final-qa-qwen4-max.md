APPROVE

已依指示僅用 Read/Grep/Glob 唯讀審查，未編輯、未執行伺服器或變更 git。六個回報的 bug 全部確實修好，未發現具體的正確性回归。

## 六項修補確認（含 exact path:line）

1. **共享 translated slots**：`qwen4_commit_probe.py:17-18` 的 `live_gdn_slots()` 依序 `get_mamba_indices → translate_mamba_indices → .long()`，與 `test_gdn_chain_replay.py:85-90` 的 fallback  convention 一致。commit probe（`:171`）與 paired-logits（`qwen4_state_reference.py:314`）現在共用同一 helper；`scatter` 的 `torch.equal(live, expected_slots)`（`:251`）與 `compare_committed` 的 `observed_slots == slots`（`:236`）形成交叉驗證。✓
2. **重算 commit**：`qwen4_commit_probe.py:38-39` 以 `plan_greedy_commit(draft, predicted, len(predicted), ())` 重算，`:77/:81-82` 將 `expected_*`、`worker_tokens`、`commit_len` 比對重算值而非快取欄位。預測被竄改時 `emitted` 改變→與 frozen worker_tokens 不符→raise。✓
3. **layer ID 0..N-1**：`:33-34` `sorted(...) != list(range(draft_layers))` 拒絕 shifted/duplicate。✓
4. **sum_abs 一致性**：`qwen4_state_reference.py:89` `(sum_abs==0) != (unequal==0)`，與既有 max_abs 檢查（`:88`）對稱。✓
5. **JSON boolean / 正整數**：`:30,:46,:53,:59-61,:76,:79` 用 `type(...) is bool` / `is int`；`qwen4_state_reference.py:107` `replayed_graph is not False` 拒絕 0/None/""/"false"。✓
6. **width 長度**：`:36` `len(draft)==width-1 and len(predicted)==width`。✓
7. **回归測試**：`test_qwen4_commit_probe.py:35-71,85-89`、`test_qwen4_state_reference.py:62-80` 確實觸發各修補路徑，fixture 提供 frozen draft/prediction。✓

## 非阻塞 GPU-only 假設（未確認，非 regression）

- `qwen4_state_reference.py:314` 傳入 `fb.req_pool_indices` 未先 `.long()`/`[:bs]`，與 `qwen4_commit_probe.py:170-171` 不對稱。若 verify 與 decode 的 indices dtype/padding 不同，`get_mamba_indices` 行為可能差異；但 `:296` 的 `torch.equal(fb.req_pool_indices, self.current_indices)` 與 `:291` eager-only 檢查會 fail-closed。需 GPU 確認 dtype。
- `lane()` 的 `restore()`（`:339-343`）快照 KV/QSA/PLE/GDN+RNG，但 `fresh.bind(arm, runner.runner_ids)`（`:369`）可能 mutate 共享 IdSpace 而未還原；`assert_frozen` 只檢查 fb 欄位。此為 paired diagnostic 既有設計，需 GPU 驗證 scratch 確實 write-only。

以上兩點屬未驗證假設，不構成已確認回归，亦不阻擋 APPROVE。
