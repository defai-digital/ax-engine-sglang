我先按指定順序讀上游副本與本機契約，只核對實際能走到的錯誤。

建議：CPU 上界只能代表已提交 prefix，而且每一列都必須大於等於裝置上的 prefix。`runner_ids.py` 的頁表會再加 `read_extent`。重疊排程裡，只有 `resolve_seq_lens_cpu` 同步之後的鏡像可當精確長度，而且要與 `future_indices` 同序；prepare 寫入的 `kv_committed_len` 不行。固定組與連續送件已分開，`compare_27b_runs.py` 在兩邊的 `fixed_groups` 不同時會拒絕比較，不會合成一個加速比。

1. 短上界會剪掉遮罩（機制已證實；此副本沒有 headroom 函式，不能證實配置一定短於 prefix）
   - `fc1_branch64.py` 66–73、`ax_btree.py` 171–181 與 202–212、`triton_backend.py` 831–837
   - 條件：`AX_FAST`、Triton、`needs_cpu_seq_lens` 為假，且某一列 `nxt_kv_lens_cpu` 小於裝置 prefix。`AX_CHECK` 只在 `bs>1` 時檢查；單請求與 `bs==1` 的 btree 沒有這道檢查。
   - 結果：kernel 用上界決定 grid 與 `Total`，卻用裝置 prefix 打包。indptr 仍按裝置長度讀，尾端是未寫入的遮罩。
   - 修正：任一列上界不足就改為精確讀回。
   - 驗證：reservation 設成 prefix 減 1，遮罩應與 `tree_mask_reference` 一致，且不呼叫 verify。

2. verify 已搬動 KV，長度卻可能沒發佈（已證實）
   - `fc1_branch64.py` 135–140 與 217–225；上游 `eagle_worker_common.py` 1078–1090；`scheduler.py` 5309–5314
   - 條件：`run_eagle_verify` 成功後，`_append_draft_kv` 在 `on_publish` 之前拋錯（`hidden` 為空，或無法 `view` 成 `bs` 乘節點數）。
   - 結果：`finalize_tree_path` 已把接受路徑的目標 KV 移到每列前端。`_tree_plan` 只還原 `seq_lens_cpu` 與 `seq_lens_sum`；isolation 把 batch 回到 forward 前快照，future map 也沒有新長度。
   - 修正：verify 成功後先 `on_publish(new_seq_lens)`，再寫 drafter KV。
   - 驗證：mock 讓 append 失敗，確認已發佈的長度等於 prefix 加 `accept_lens`，且 host 鏡像仍被還原。
