我先讀取指定的三個變更檔案與共用契約。
六個檔案已讀完。接著確認共用函式與契約的其他呼叫點，以及既有的轉譯槽位慣例。
其他面板成員的回覆已存在，我會獨立判斷。先查閱 repo 內既有的槽位轉譯慣例實作，並找找是否有真實 receipt 可佐證層 ID。
`ax_gdn_chain_replay.py:56-65` 確認了「verify metadata 已轉譯、fallback 走 `translate(get(...[:bs]))`」的慣例。接著確認本機是否有 SGLang 原始碼可佐證 GPU 端假設（草稿層 ID 是否 0-based、pool 方法簽名）。
本機 `.venv` 沒有 SGLang，GPU 端假設無法在地驗證。再快速檢視 `fc1_fused.py` 中同類的槽位用法，判斷是否為修補範圍外的同類缺口。
APPROVE

未發現由這些修正引入的具體正確性回歸。以下為靜態閱讀結論（僅 Read/Grep/Glob，未執行任何指令）。

**六項回報的 bug 皆已修正**

1. **槽位轉譯**：`qwen4_commit_probe.py:17-18` 的 `live_gdn_slots()` 與 `ax_gdn_chain_replay.py:63`、`test_gdn_chain_replay.py:85-90` 的 fallback 慣例一致；`:171` 與 `qwen4_state_reference.py:314` 共用，並由 `:251` 與 `qwen4_state_reference.py:236-237` 交叉驗證。
2. **重算 commit**：`qwen4_commit_probe.py:38-43` 以 frozen `draft`/`predicted` 重算，`:77`、`:81-82` 將 `expected_*`、`worker_tokens`、`commit_len`、`published_lengths` 對比重算值，與 `contracts.py:19-36`、`audit_linear_verify.py:62` 相同。
3. **層 ID**：`:33-34` 要求 `sorted(...) == range(draft_layers)`。
4. **`sum_abs`**：`qwen4_state_reference.py:89`。`metrics()`（`:65-67`）以同一份 float32 `delta` 計算 `max_abs` 與 float64 累加的 `sum_abs`，合法資料不會被誤拒。
5. **布林／正整數**：`qwen4_commit_probe.py:30,46,53,59-61,76,79`；`qwen4_state_reference.py:85-86,107`。
6. **寬度**：`:36-37` 先於重算（`:38`）。

回歸測試 `test_qwen4_commit_probe.py:35-71,85-89`、`test_qwen4_state_reference.py:62-74` 逐一對應上述路徑；我手工追蹤 fixture，皆如預期通過或拒絕。

**已確認、非阻塞**

1. **測試缺口** `test_qwen4_commit_probe.py:35-45`：只測 helper 本身，沒有任何測試呼叫 `compare_next_logits`。
   - 觸發：把 `qwen4_state_reference.py:314` 改回 `get_mamba_indices(...)`，跑 CPU 套件。
   - 預期：有測試失敗。實際：全綠，只在 GPU 非恆等映射時於 `:316-318` fail-closed。
   - 修正：把 import 提到模組層，以 `patch("qwen4_commit_probe.live_gdn_slots")` 斷言呼叫。
2. **報表欄位** `qwen4_state_reference.py:109`：`observed_commit_lengths` 仍讀未重算的 `expected_commit_len`。
   - 觸發：直接呼叫 `summarize_reference()`，並竄改該欄位。
   - 預期：重算或拒絕。實際：回報舊值。
   - 影響：CLI 路徑安全（`:423` 先跑 `summarize()`），僅獨立呼叫受影響。
   - 修正：傳入已驗證的長度並補測試。
3. **範圍外殘留**：`qwen4_state_reference.py:135-141` 未約束 `native_first_divergence` 與 `native_repeat.unequal` 一致（bug hunt 已列，不在本六項）。`fc1_fused.py:279` 的 `AX_DBG` 除錯列印仍用未轉譯的 `get_mamba_indices`，我未評估其影響。

**僅限 GPU 的假設（本機 `.venv` 無 SGLang，無法驗證）**

- **H1**：`draft_kv[].layer` 記錄的是 `route.view_layer_id`（`qwen4_commit_probe.py:293`），`kv_reference[].layer` 則是 `enumerate` 索引（`qwen4_state_reference.py:264,278`）。若草稿 router 的 view ID 有位移，修正 3 會在 `:33-35` 誤拒合法 receipt（fail-closed）。
  - 修正：擷取時斷言 `key[1] == enumerate` 索引。
- **H2**：`qwen4_state_reference.py:314` 傳入未切片、未 `.long()` 的 `fb.req_pool_indices`。我判斷無害：`:296` 的 `torch.equal` 與 eager-only 閘門使其 fail-closed，且 eager 下兩者形狀相同。
