我先只讀未提交的 diff 與相關測試，對照 SGLang 的 `cuda_graph_config` 實際形狀，逐題檢查這輪穩定性修正。

Diff 的範圍已對上。接下來對照 `defaults.py`、doctor 的 decode 規則，以及 SGLang 0.5.23 的 `cuda_graph_config` 實際形狀。

控制流程已對上。我再對 v0.5.23 的解析順序核對 decode 優先權，並跑這次改到的測試。

這輪 diff 可以提交。一般啟動不會拿到錯誤的寬度或 admission 預設，32 GB 上的 prefill bucket 保護也還在。唯一要記下來的行為差，是 decode graph 同時給了平面旗標和 `cuda_graph_config` 時，節點表跟 doctor、以及 SGLang 0.5.23 的優先順序相反；只給其中一種的情況是對的，這不該擋住這次提交。

我對過工作區 diff，並對過 SGLang v0.5.23 的 `cuda_graph_config.py`、`cuda_graph_hook.py`、`memory_hook.py`、`pipeline.py`、`overrides.py`。這台機器重跑了這次新增與更新的測試：7 個通過。`test_sm120_tree_server_defaults_to_16_nodes_from_four_requests` 在 import `policy.py` 時因 `int | None` 失敗，是這台 Python 版本的問題，與這次 diff 無關。沒有跑 GPU。

## A. `_plan_qwen4_width`

回傳值與 admission 的契約維持原樣。`defaults.py` 183–194 行先記住 4 或 8，只有在兩個寬度旗標都沒給、drafter 寬度是 8、而且 slot 是 4 或 8 時，才寫入寬度 4 並回傳 4。其他未明示寬度的情況把回傳改回 `None`。明示寬度 4 或 8 時不進這個分支，回傳該寬度。`plan()` 807–808 行因此仍只對量過的 4 與 8 呼叫 `_plan_dflash_admission`。既有的 admission 測試（明示 4、明示 8、slot 16、寬度 6、原生 block 4、SM 12.1）仍然對得上。

Bucket `32/64/128/256` 改成在同一道 SM120、單 GPU、NVFP4 MoE、DFlash2 檢查之後一律補上，除非 prefill graph 已經明示。明示 `--speculative-dflash-block-size 8`、`speculative_num_draft_tokens=4`、slot 16、slot 未設，都會拿到 bucket，而且不會覆寫寬度。使用者自己的 prefill backend、bucket、上限，或 `cuda_graph_config.prefill`，仍會整組跳過。多 GPU、非 `(12, 0)`、非 DFlash2 在 179 行就返回，不會多拿到這組 bucket。

## B. `_verify_qwen4_prefill`

對 v0.5.23 的正式紀錄，這個讀法是對的。折疊後的 `cuda_graph_config` 是 `CudaGraphConfig`，`prefill` 是 `PhaseConfig`，`bs` 是 `list[int] | None`。兩者都不是 `Mapping`，1188–1189 行的 `getattr` 分支會讀到 `prefill.bs`。測試裡的 dict 假物件走另一支，兩種形狀都蓋到了。

`declare_resolution` 只把決定寫進 `_resolved_overrides`，不改 raw 欄位。`resolving_view` 回傳的是最後一次宣告。管線順序是 `handle_cuda_graph_config`，接著 `handle_gpu_memory_settings`，然後才是 `handle_moe_kernel_config`。記憶體步驟只在 `prefill.bs is None` 時呼叫 `generate_prefill_cuda_graph_batch_sizes`（`memory_hook.py` 265–268 行）；明示的 `[32, 64, 128, 256]` 會原樣留下。折疊失敗時，MoE hook 看到的是那份 4 到 4096 的預設清單，比較會失敗並印出 WARNING。這正是 `0db4f6a` 那類靜默失敗。

WARNING、而且只在第一個晚期 hook 做一次，是對的嚴重度。函式契約是探針不得讓啟動失敗；讀不到的紀錄會吞掉例外。若在 `graph_hook` 結尾就查，折疊失敗時 `bs` 仍是 `None`，1189 行會直接跳過，警告發不出來。MoE 在記憶體步驟之後，是第一個看得到「預設清單已經填上」的 plugin hook。speculative hook 再進來時標記已清掉。

會誤報的情況很窄。DeepEP 會把不對齊的 bucket 取整並排序，但這組數字已是 8 的倍數且已排序，`apply_deepep_adjustments` 不會改寫。Parity 與 `AX_GDN_CHAIN_REPLAY` 不設 `_ax_qwen4_prefill_check`。比較分順序，stock 0.5.23 不會重排明示清單。標記在 `try` 之前就清掉，第一次讀取若丟例外，speculative hook 不會再試一次。

## C. `resolve()` 的標記

成功路徑不會解析兩次。`graph_hook` 在規劃成功後才設 `_ax_defaults_resolved`（1136 行）。之後的 MoE 與 speculative `resolve()` 在 1092 行回傳空的 `Plan`，不會再寫環境變數、不會再 `declare`、也不會再 `describe()`。Qwen4 這條 plan 不寫 `result.env`，所以 `graph_hook` 新傳的 `on_env_change=get_config.cache_clear` 目前不會被呼叫；晚期 hook 仍會無條件清一次快取。

失敗路徑才會再跑。`plan()` 或 `declare()` 丟出時標記保持未設，下一次 `resolve()` 會再規劃並再拋錯。環境變數寫入與 `describe()` 都在成功規劃之後；`plan()` 自己丟錯時還沒有副作用。若 `declare()` 在寫入環境變數之後才丟錯，重試會再宣告一次，SGLang 以最後一筆 override 為準，同值再宣告結果不變。`describe()` 在設標記之前，設標記那一行本身不丟錯，所以不會印兩次。

`AX_AUTO_DEFAULTS=0` 且不是 replay、humming 或 verified 時，仍在返回前設標記（1094–1098 行）。

## D. 結構化 decode guard

只給一種寫法時，與 doctor 一致，也與「沒有 `first-1` 就不要上表」的規則一致。SM120 的 `first` 是 4：`{"decode": {"bs": [1, 2, 3, 4, 8]}}` 上表，`[1, 2, 4, 8]` 不上；`max_bs` 4 上表，3 不上。只有 prefill 的設定不影響 decode。平面旗標已有值時不讀結構化欄位。缺鍵、空清單、非整數都落到原有的 `padded` 判斷：空清單與型別錯誤視為會 padding，不上表。

兩邊同時給且互相矛盾時，這個實作與 doctor、以及 SGLang 相反。doctor 的 `_decode_graph_bounds`（`config.py` 454–455 行）在 dict 裡有 `bs` 或 `max_bs` 時採用結構化值。SGLang `parse_cuda_graph_config` 的優先順序是 explicit JSON 高於 convenience flags。`defaults.py` 634–635 行與 `test_defaults.py` 831–834 行改成平面旗標獲勝。只給 JSON、省略 size 3 的洞已經補上。平面清單含 3、JSON 是 `[1, 2, 8]` 時，節點表仍會打開，而 SGLang 實際捕捉的是 JSON 那份；這與改動前只看平面旗標的結果相同，不是新的回歸。doctor 另外會 `json.loads` 字串，也會讀 dataclass；plugin 的 `plan()` 只讀 `Mapping`。CLI 進到 `plan()` 時已經是 dict，這條路徑夠用。

## E. QSA 判決日誌

有打出來的判決是對的。`row_width=0` 或屬性不存在（`getattr` 預設 0）會走 native，並印一次 `row_width=0`。`0 < row_width <= token_topk` 才印 `active`。超過 `token_topk` 印 `stays on the native path`。

`unsupported` 為真時不印判決，直接走 native。這裡面包含 batch-invariant、非 SM120、radix cache 開著、HIP。行為與拆開之前相同。README 寫「第一次 forward 會記下有沒有接上」；2048 超過預算的情況確實會記，unsupported 這支則沒有 forward 級日誌。

符合條件的路徑沒有新增的 CUDA 工作或同步。每次 forward 仍算同一組條件並讀一次 `row_width`。第一次之後多一次 `announced["active"]` 字典讀取。`print` 只發生一次。

## F. 是否擋提交

沒有要擋提交的項目。寬度回傳、bucket 與明示 prefill 的互斥、MoE 時機的 WARNING、標記只在成功後設上、QSA 只加日誌、launcher 改為 opt-in，都與這輪要修的事情一致。

提交後可以另改的是 `defaults.py` 634–635 行：兩邊都給時應讓 `cuda_graph_config.decode` 覆蓋平面旗標，與 `config.py` 454–455 行及 SGLang 的 JSON 優先順序一致，並改掉 `test_defaults.py` 831–834 行那個「flat wins」斷言。只給 JSON 的保護已經在這次 diff 裡。
