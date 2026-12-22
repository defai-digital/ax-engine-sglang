## 建議

應該提供 Tendem 穩定性設定，但只能是預設關閉的診斷用途。目前的證據還不夠，不能把它設為預設：C8 與 C1 比對，串流只有 23/24 一致，固定組只有 21/24，而且證據本身混了兩個因素。

**根本問題（確定）：** 只要明確傳入 `--attention-backend triton`，`tree_attention_candidate` 就不成立（`defaults.py:697`）。節點表只會在 `defaults.py:1120-1123` 的分支裡設定，所以 8 槽預設的 `2:32,5:16` 會消失，B5–8 跟著變成 32 節點。因此診斷結果同時改了兩樣東西：deterministic 本身，和節點表。

**假說（未驗證）：** SGLang 1.0.0 的 deterministic 步驟可能比 AX 的 attention hook 先執行（見 `defaults.py:1262-1265`）。如果是這樣，就算不寫 `--attention-backend`，也一樣拿不到 Triton 和節點表。

## 上線前的實測門檻

1. **拆開兩個因素：** 8 槽、72 題，測四組：預設、`AX_BTREE_NODES_BY_BATCH=0`、deterministic 加 `2:32,5:16`、deterministic 加 32 節點。每組至少兩次冷啟動，C4/C6/C8 正反順序都跑。
2. **一致性：** C1 和 C8 在串流與固定組都要 72/72 完全一致，持續 28 輪也要 100% 重現（目前是 1,857/1,944）。不一致的請求要記錄 `tree_fallback`（`ax_chain.py:857`）和各 batch 的節點數。我推測剩下的差異來自 tree/chain 回合組成，以及 `round_nodes` 依照 graph batch 取值（`policy.py:52`）。
3. **其他：** 88 題數值檢查不能退步；C1/C4/C8 的平均請求時間和 p95 TTFT 都要列出成本。

## 介面設計

- **限定範圍的啟動參數：** 用第三個位置參數，例如 `serve 8 stable`。目前 `run_tendem_thor.sh:7-11` 拒絕多餘參數，所以只能這樣加。stable 模式由啟動器設定 deterministic、Triton、明確的節點表，以及 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`。
- **DeepGEMM 開關：** 這個值在 27B 上是否必要還沒驗證。`_plan_qwen4_thor` 只處理 Qwen4 MoE。
- **保留明確設定：** 沿用 `:17-24` 的衝突檢查迴圈，遇到衝突就拒絕啟動，不要直接覆寫。
- **Graph 大小與 batch 選擇：** 不要加 `--cuda-graph-bs-decode` 清單。少了大小 4 時，節點表會被停用（`defaults.py:660-666`）。
- **回滾與驗證：** 不帶 stable 參數時，argv 和環境變數要與現在完全相同，用 `test_tendem.py:45-68` 鎖住。`doctor 8 stable` 要顯示 triton、節點表和 DeepGEMM=0。

## Qwen4 位置參數審查

按嚴重程度排列：

1. **可重現：** width 仍然從環境繼承（`run_qwen4_5090.sh:31`）。`QWEN4_TUNE_WIDTH=3` 能通過 `:107-108` 的檢查，但 deterministic 只測過 4、6、8。這也跟 `:9-10` 的註解不符（註解說只有 backend 和槽數由命令列決定）。測試的 dirty 環境（`test_qwen4_optuna.py:73-74`）沒有涵蓋 width。
2. **可重現：** server 的槽數改用位置參數，但 `bench` 仍讀 `QWEN4_TUNE_SLOTS`（`:45`、`:81-84`）。用 `thor-deterministic triton 8` 啟動 server 時，如果 client shell 沒設這個變數，就會悄悄少跑 C8。
3. **可重現：** 在 rtx5090 profile 下，殘留的 `QWEN4_TUNE_SLOTS` 現在會讓 `ax-tune` 報錯（`:125`）。會明確失敗，不會悄悄出錯。
4. **假說：** 如果環境殘留 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=1` 或 `AX_AUTO_DEFAULTS=0`，啟動器不會清除。`defaults.py:179` 會尊重明確值，可能重現 DeepGEMM 或 FA3 失敗。
5. **介面缺口：** `auto 8` 會被拒絕（`:13-15`），所以預設 backend 加 8 槽無法用位置參數表達。
