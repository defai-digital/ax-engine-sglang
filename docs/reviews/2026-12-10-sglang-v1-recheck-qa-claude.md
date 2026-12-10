### 結論
APPROVE

這三個檔案裡沒有找到能確認的執行期失敗或狀態損壞。下面那個 Low 問題只會讓記憶體預算估少，不會寫錯 GDN 狀態。

### 發現

**Low｜`ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py:185`｜pool 與記憶體預算用的 draft 長度來源不一致**

- **問題**：`MambaPool.__init__` 收到的 `speculative_num_draft_tokens` 是 `max_speculative_num_draft_tokens()`（`kv_cache_configurator.py:1773`），它會把 `spec.max_speculative_num_draft_tokens` 也算進去。但改寫後的 `_handle_max_mamba_cache` 用的是 `get_spec().speculative_num_draft_tokens`。
- **影響範圍**：tree 模式下兩邊都經過 `fold_record_len`，結果同樣是 config 的最大鏈寬（8），不受影響。原生 DFLASH 只要 `max_speculative_num_draft_tokens` 比 `speculative_num_draft_tokens` 大，ring 的實際配置就會比預算多 `(max − n) × raw_gdn_ring_bytes / n`。
- **後果**：mamba 或 KV 記憶體預算會略為超額承諾，最壞是啟動或高負載時 OOM。不會損壞資料。
- **最小修正**：預算改寫改用 `_ax_gdn_fold_width(max_speculative_num_draft_tokens())`。這個名字已經在 configurator 的 globals 裡。

附帶一個 nit：`fold_record_len` 用 `!= "FC1_DFLASH_TREE"` 做大小寫敏感的比對，但 `ax_chain.py:391` 會先 `.upper()`。如果演算法名稱用小寫傳進來，會落到 `draft_tokens` 分支，ring 跟預算都會用較大的值。這只浪費記憶體，不影響正確性。

### 已核對、沒有問題的部分
- **MambaPool 改寫**：GDN 進入 fold 時，`request_ring` 是 False，所以 slot 數是每個 mamba slot 一個（`size+1`）。不配置 d/k，rawv/rawk/beta/g 的長度都是 `record_len`。`raw_gdn_ring_bytes` 和實際配置的位元組數一致，`request_scoped=False` 也和「依每個 slot 計費」對得上。v1 的 fold verify（`gdn_backend.py:1899`）和 fold commit 都用 `cache_indices` 或 working slot 當索引，跟這個配置一致。
- **`_build_hybrid_req_pool` 的 `is_dflash()` 限制**：`TreeSpec` 會把 `is_*` 委派給 DFLASH，所以 tree 不會被誤擋。
- **`_tree_round_verify`**：簽章和 v1 的 `_replayssm_fold_target_verify` 一致。fused tree 用的是 `current_mixed`，不受 v1 strided QKV 視圖影響。
- **tree round 的 commit**：設定強制要求 `AX_SSM_POSITIONS`，兩條 POS 分支都在呼叫上游 commit 之前就 `return None`。所以上游 `spec_utils` 的 GDN fold 分支不會在 tree round 對過期的 ring 再 fold 一次。chain round 走 `_replay_commit`。
- **`forward_state_slots`**：chain 或 tree 的私有 runner 在 commit 結束前都不會被還原（`ax_chain.py:319` 要到下一輪 `begin_round` 才還原），所以讀到的是本輪 verify 的 metadata。
- **ForwardStateSlots 拒絕**：唯一會傳入 `state_slots` 的上游呼叫端是 `eagle_post_verify_graphs`，只用在 EAGLE worker v2。tree 經由 `run_eagle_verify` 時不會傳，所以不會誤觸。`fused_commit` 內部呼叫的 `commit` 是 patch 前抓到的原函式，沒有遞迴。
- **KV graph**：只在 `swa_cache_loc is None and not projected` 時才走 replay，其餘照原樣轉給上游。graph 用 `pool.set_kv_buffer_prefix_valid`，在 `type(pool) is MHATokenToKVPool` 的情況下，等同 v1 plain router 的 `store_prefix`（plain 路由不會帶 `layer_id_override`）。graph 對形狀的嚴格檢查也自然排除了 v1 的 padding 截斷情況。

### 還沒覆蓋的風險
確認的缺陷只有上面那個 Low：預算用的 draft 長度不一致，只會造成記憶體估算偏差。以下是還需要實測的項目，不是已確認的缺陷：

- **H200 端到端**：證據還沒有，不能假設已通過。
- **chain round 的 fold 正確性**：v1 的 CuTeDSL 與 Triton fold verify 在 `record_len=8` 時的實際 ring 寫入與 fold 結果，需要在 GPU 上和 stock DFlash 比對輸出。
- **KV graph 是否真的啟用**：v1 下 draft pool 的型別如果不是剛好 `MHATokenToKVPool`，graph 會悄悄退回一般路徑。這不影響正確性，但效能數字會失真。需要確認 activity 裡有 `kv_graph`。
- **extra-buffer 模式**：開啟 radix cache 的 extra-buffer 模式後，`state_slots.track` 在 graph replay metadata 裡是否已填好、track checkpoint 寫入的位置是否正確。
- **原生 DFLASH 的記憶體**：在 `max > n` 的設定下，確認實際記憶體用量和預算一致。
