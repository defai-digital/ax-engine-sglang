**APPROVE**：這次修改沒有發現具體的回歸。

我只做了靜態審查。在既有 receipts 上執行 Python 驗證的權限請求被拒，所以「舊的實機 receipts 在新版 `summarize()` 下會通過」這件事沒有實際跑過。我用 grep 查了 `results/qwen4_rtx5090_commit/raw/run-*` 和 `results/qwen4_rtx5090_state_reference/raw/run-*`：五份 receipt 的每一行都有 `draft` 和 `predicted`，抽查的 `run-full` 中 `draft_kv.layer` 都是 0..4。所以就欄位格式來看，新的檢查應該能接受這些舊資料。

## 五個 bug 是否已修正：都已修正

1. **槽位轉譯**：已修正。`qwen4_commit_probe.py:17-18` 的寫法和 `ax_gdn_chain_replay.py:63`、`fc1_fused.py:218` 一致，`compare_next_logits` 現在也改用它（`qwen4_state_reference.py:314`）。
   - `capture_layer` 的 `meta.mamba_cache_indices` 會經 `compare_committed:236` 比對 scatter 的 `live`。
   - `saved` 裡存的是轉譯後的槽位，所以 `:317` 的比對和 `:352` 寫入的槽位，跟 commit 用的是同一組。
2. **重算 commit**：已修正（`:36-38`、`:72-80`）。
   - `plan_greedy_commit` 會檢查 `len(predicted) == len(draft)+1`。
   - `expected_tokens`、`expected_commit_len`、`worker_tokens`、`commit_len`、`visible` 都改成和重算結果比對。
   - eos 傳 `()` 沒問題，因為 `ignore_eos` 已經被要求是 `True`。
   - `summarize_reference:109` 雖然還在讀 `expected_commit_len`，但它在 `summarize()` 之後才執行，那時這個欄位已經驗證過。
3. **層 ID**：已修正（`:33-35`）。和 `summarize_reference:113` 的嚴格程度一致，位移到 1 的情況會被拒絕。
4. **`sum_abs` 一致性**：已修正（`:89`）。
   - 數學上說得通：`metrics()` 用 `a != b` 計數，有限浮點數不相等時差值一定不為零（-0/+0 視為相等）。
   - `max_abs` 是 float32、`sum_abs` 是 float64 加總，所以 `max_abs <= sum_abs` 一定成立。
   - 有 `unequal>0` 但 `sum_abs==0` 的情況，原本就會被 `max_abs<=sum_abs` 擋下。新規則真正補上的是「精確相等的 tensor 卻有非零 `sum_abs`」這個方向，測試也只覆蓋這個方向，這樣足夠。
5. **布林與元素數型別**：已修正（`:30-31`、`:44`、`:51`、`:57-59`、`:74`、`:77`）。
   - `type(x) is not int` 也會拒絕 `elements: true`。
   - 缺欄位會丟出 KeyError，`main()` 有接住。

## 非阻擋項（不是回歸）

1. **確認，原有的漏洞**：`qwen4_commit_probe.py:36` 沒有把 `len(row["draft"])` 綁定為 `width-1`。
   - 觸發方式：把某一列改成 `draft=[]`、`predicted=[4]`，其他欄位維持 commit 長度 1。這樣會通過，但真正的 verify 有 4 個位置，原本可能有被接受的 draft 就被藏起來了。
   - 這屬於第 2 項「被竄改的 receipt」同一類問題。
   - 建議修法：在 `:36` 之前加上 `if any(len(r["draft"]) != width - 1 for r in rows): raise ValueError(...)`，並補一個「截短 `draft`/`predicted` 應被拒絕」的測試。
2. **確認，測試缺口**：`test_live_slots_use_the_same_translation_as_commit` 只測了這個 helper 本身。如果 `qwen4_state_reference.py:314` 被改回 `get_mamba_indices`，CPU 測試套件抓不到。可以考慮對 `compare_next_logits` 補一個 mock 或原始碼斷言。
3. **需 GPU 驗證的假設**：`qwen4_commit_probe.py:11-12` 改成在模組載入時就執行 `sys.path.insert(0, <repo>/ax-engine-sglang)`。
   - 原本這個 import 在 `register()` 裡面。如果 server 載入 probe 時還沒 import 過 `ax_engine_sglang`，現在會優先載入 repo 的原始碼，而不是 pod 上安裝的版本。
   - 兩者版本相同就沒有影響。建議在 pod 上確認 `ax_engine_sglang.__file__` 指向哪裡，或改用 `sys.path.append`。
   - `compare_next_logits:284` 在函式內 import `qwen4_commit_probe`，依賴 `benchmarks/sglang` 已經在 `sys.path` 上。`register():126` 已經用同樣方式 import `qwen4_state_reference`，所以這點成立。
