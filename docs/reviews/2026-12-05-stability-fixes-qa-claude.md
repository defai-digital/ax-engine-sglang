# QA 回覆：第二輪穩定性修正（未提交的 diff）

我讀完了 `git diff HEAD`，並對照 `defaults.py`、`config.py`、`doctor.py`、`ax_qsa.py` 和相關測試。這次是唯讀審查，沒有改任何檔案。CPU 測試套件我沒重跑，執行時被權限擋下，所以「510 pass」是 brief 的說法，我沒有驗證。這台機器上也找不到 SGLang 0.5.23 原始碼，因此 B 題關於 SGLang 真實資料結構的部分只能推論，沒有確認。

## A. `_plan_qwen4_width` 控制流程：正確

逐一對照舊版和新版的回傳值：

| 啟動形態 | 舊版回傳 | 新版回傳 | 預設分桶 |
|---|---|---|---|
| 明確 width 旗標，width 為 4 或 8 | width | width | 舊版沒有 → 新版有 |
| 明確 width 旗標，其他寬度 | None | None | 舊版沒有 → 新版有 |
| 未指定 width，drafter 為 8，slots 為 4 或 8 | 4（改寫為 4） | 4 | 兩版都有 |
| 未指定 width，drafter 為 8，slots 不是 4 或 8 | None | None | 舊版沒有 → 新版有 |
| 未指定 width，drafter 本身為 4 | None | None（`:193-194`） | 舊版沒有 → 新版有 |

- 回傳值和 `_plan_dflash_admission` 的觸發條件（`defaults.py:807`）與舊版完全一致，沒有任何形態拿到錯誤的寬度或 admission 預設。
- 唯一的行為變化是分桶範圍變大，這是刻意的。要留意一點：96 GB 的 PRO 6000 在 16 或 32 slots、或 `max_running_requests=None` 時，現在也會把 prefill 分桶限制在 256 以內。這些形態沒有量測過，但不會 OOM，也不會錯。建議在 commit message 寫明這是「未量測形態的保守預設」。
- 沒有發現會擋下提交的問題。

## B. `_verify_qwen4_prefill`：方向對，但可能在最該報警的情況下保持沉默

1. **讀不到值時直接放行（`defaults.py:1188-1190`）**。0db4f6a 的失敗型態是宣告的值沒有傳到 record，SGLang 改用自動分桶。如果 SGLang 0.5.23 在 fold 階段把「自動」存成 `bs=None`，到 capture 時才展開，這個 probe 讀到 `None` 就不會出聲，正好漏掉它要抓的那一類錯誤。測試的假物件直接放了 `[4, 4096]`，等於預設 SGLang 會把自動清單實體化，這一點沒有驗證過。
   - 另外，`declare` 用的是 `with_phase(config, Phase.PREFILL, ...)`。如果真實 record 是以 `Phase` enum 為 key 的 Mapping（而且 `Phase` 不是 str enum），`config.get("prefill")` 也會回傳 None，同樣不出聲。
   - 建議：`expected` 已設定、但讀出來是 None 或形狀不認得時，至少印一行「could not verify prefill buckets」。並在 pod 上用 `python -c` 印一次真實 `cuda_graph_config` 的型別和欄位，確認讀取路徑對得上。
2. **可能誤報**。`list(sizes) != list(expected)` 會受順序影響。如果 SGLang 反轉排序、去重、補上 `max_bs` 或依 chunked prefill 截斷，合法的啟動也會印出 WARNING，久了大家就不看了。建議改成兩段：
   - `max(sizes) > max(expected)` 才印大聲的 WARNING，這正是 OOM 的條件；
   - 其他集合差異用較低調的訊息。
3. **檢查時機**。現在是在 MoE hook 的 `previous()` 之前檢查，只確認了 graph flag 有沒有 fold 進去。之後 `handle_speculative_decoding` 若再改 prefill config，就看不到。建議移到 speculative hook 的 `previous(server_args)` 之後，那時才是最終 record。
4. **嚴重度**：只發警告是對的。OOM 發生在 capture 階段，這個警告會在它之前出現，作為前兆夠用了。parity/replay 分支和使用者自訂分桶都不會啟動這個 probe，這部分沒問題。

## C. `resolve()` 的 marker 移動：正常流程沒有重複執行

- 兩條成功路徑（`:1097` 的 AX_AUTO_DEFAULTS=0 提前返回、`:1136` 正常結束）都會設 marker。graph_hook → MoE → speculative 的順序下，`resolve` 和舊版一樣只執行一次。
- 只有「有呼叫方攔截例外後重用同一個 record」時才會重跑。例外可能發生在 env 已寫入（`:1125-1126`）之後、`declare` 或 `describe()` 之中。第二次執行時，第一次寫入的 env 會被 `plan()` 當成使用者自己設的值，可能改變 guard 的判斷和 `describe()` 的標示。
- SGLang 的 pipeline 遇到例外就會中止，所以目前只是理論風險，不擋提交。比較乾淨的做法是在 `plan()` 成功、還沒有任何副作用時就設 marker，也就是移到 `:1116` 和 `:1117` 之間。這樣仍然滿足「plan 失敗可以重試」，又不會重做副作用。

## D. 結構化 decode guard：和 doctor 的優先序相反（建議提交前修）

- 外掛（`defaults.py:634-635`）是**扁平旗標優先**，新測試 `flat_wins`（test_defaults.py 約 831-834 行）也把這個行為寫死了。
- doctor（`config.py:454-455`）用的是 `decode.get("bs", getattr(server_args, "cuda_graph_bs_decode"))`，也就是**結構化設定優先**。`test_decode_graph_rules_match_the_plugin`（test_quality_profile.py:451-452）也明確以結構化的 backend 壓過扁平的 `cuda_graph_backend_decode`。
- 所以 brief 說的「flat flags win, matching doctor's rules」不成立。兩種寫法同時出現時，外掛和 doctor 會得出相反結論：外掛可能套用 16 節點的表，而實際 capture 的清單裡沒有 `first-1`。
- 修法：查證 SGLang 0.5.23 的 fold 優先序，再讓兩邊一致。最好直接重用 `config._decode_graph_bounds`。
- 次要差異（都在保守方向）：
  - 外掛只認 Mapping，doctor 還會處理 JSON 字串和已解析的物件。
  - 有明確清單時 doctor 會忽略 `max_bs`，外掛仍會因 `max_bs < first` 判定為 padded。

## E. `qsa_short_context` 的 verdict log：不支援的分支完全沒有 log

- **不完整**：`unsupported` 為真時（radix cache 開著、TP>1、batch-invariant 模式、非 SM120、HIP、CP）**什麼都不印**（`qsa_short_context.py:32`）。但安裝時 `ax_qsa.py:277` 只看 env 就印「enabled」。例如有人忘了加 `--disable-radix-cache`，receipt 會顯示「enabled」，之後一片沉默，正是這次 REPORT 更正要防的情況。建議 unsupported 也印一次「stays on the native path (unsupported: …)」。
- **row_width=0**：pool 沒有這個屬性時 `getattr` 預設為 0，log 會寫 `row_width=0`。結論（走 native）是對的，但看起來像「表大小為 0」，可以補一句「not reported」。
- **熱路徑成本**：可支援的路徑上只多了一次 dict 查詢，可以忽略。不支援的路徑上，`get_req_to_token_pool()` 現在每次 forward 都會被呼叫，原本會被短路跳過，成本很小。若這一層曾在 torch.compile 範圍內被追蹤，`print` 和閉包 dict 的變動會造成 graph break；不過原本的 guard 也有 Python 呼叫，風險低。

## F. 提交前建議處理

1. **應修**：D 的優先序和 doctor 相反（`defaults.py:634-635` 對 `config.py:454-455`），而且 brief 和 commit 說明裡「matching doctor」的描述不正確。
2. **應修或在說明中註記**：B-1，`sizes is None` 時 probe 不出聲，對 0db4f6a 那類錯誤可能無效；在 GPU 上確認真實 record 結構之前，不要宣稱它能抓到這類錯誤。
3. **建議**：B-2 改成集合／最大值比較；B-3 移到 speculative hook 的 `previous()` 之後；E 在 unsupported 分支也印 verdict；C 把 marker 提前到 `plan()` 成功之後、副作用之前。
4. **沒問題**：A 的回傳語意、`run_qwen4_5090.sh` 改為預設 0、REPORT 更正和 README 的敘述。REPORT 說 5090 在 1,792 context 下確實走了 short-QSA，這和 README 的「1,863-slot table」以及 `--disable-radix-cache` 一致，合理。
