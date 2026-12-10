### Verdict
APPROVE

### Findings
None.

（查核重點：`FOLD` 將 `replayssm_spec_fold` 由 KDA 限定放寬為全部 linear replay，與 `_replay_commit` 中「fold 且非 KDA」的守衛一致；record_len 在 pool 與 budget 兩端都經 `_ax_gdn_fold_width`，tree 取 chain/graph/draft widths 最大值，覆蓋 chain round 的最大 commit 長度；`raw_gdn_ring_bytes` 的 k/v（conv dtype）+ 2×hv fp32 純量與 delta-rule 狀態重建所需輸入（k、v、a、b，不需 q）吻合；`request_scoped` 正確縮限為 KDA + host-only checkpoint；`track_steps` 的 grid 邊界與 clamp 推導無誤。）

### Missed risks
位元組公式與 `replayssm_is_kda`、`get_speculative_mamba2_params_all_layers` 等名稱相依於未在本次重讀的 SGLang 1.0.0 上游內部佈局，若 fold kernel 實際儲存的張量集合不同，預算會無聲地低估記憶體。
