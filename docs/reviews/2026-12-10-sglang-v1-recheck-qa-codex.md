### Verdict

CHANGES

### Findings

- 高｜`ax_gdn_chain_replay.py:177` — 新增的 pool 條件只接受 `is_dflash()`，但 v1 的 `FC1_DFLASH_TREE` 對此回傳 `False`。唯讀驗證確認，同一次啟動會讓 pool 收到 `enable_linear_replayssm_spec=False`，預算卻仍判定 `replayssm_active=True`。結果是樹服務的鏈式回合不走 raw fold，而退回中間 SSM 快照，預算也沒有為這些快照保留空間。最小修正是在 pool 條件明確納入 `FC1_DFLASH_TREE`，並用同一條件判定配置與預算。

### Missed risks

已確認的是 pool 與預算的分歧，未在 GPU 上重現 OOM 或資料損壞。修正後仍需在 H200 驗證樹與鏈式回合交替、跨 radix checkpoint 的狀態提交，以及 KV graph replay 與原生寫入的結果一致。端到端結果仍待確認。
