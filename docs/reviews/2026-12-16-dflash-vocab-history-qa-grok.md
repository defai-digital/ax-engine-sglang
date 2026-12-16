我先讀審查技能與指定的兩份原始碼、測試，再對照未提交 diff，只做唯讀正確性檢查。

這是唯讀審查，我只讀指定檔案與 diff，不會改任何東西。

邏輯邊界我先用純計算對一下：滑動視窗、截斷後回填，以及原地改寫是否仍與完整重掃一致。

PASS

No actionable findings.

`History.eligible` 每次都把 `last_excluded` 重設為 prompt 端快取，再掃描目前輸出視窗 `output_ids[max(count - HISTORY, 0):count]`，並以 `last_excluded < len(prompt) + count - HISTORY` 判定。這個比較和 `history_in_subset` 的視窗一致：輸出已滿 64 時 prompt 排除位置必然落在視窗外；輸出不足 64 時，prompt 排除索引剛好落在 `total - HISTORY` 上會判為不合格，再往前一格則合格。空歷史仍是 `total == 0`，回傳 `False`。`use_subset` 的抽樣與 batch 閘門沒有改動。

截斷後長度回升、同長度回填、淨增長、slice 改寫、清空再填、以及 prompt 或 output 物件重新綁定，都不會留下舊的輸出排除位置。Prompt 物件身份不變時才沿用 `prompt_excluded`；內容被原地改寫仍會吃到舊快取，這是既有的 prompt 快取契約，不在這次要等價的輸出變更範圍內。

回歸測試 `test_large_truncation_refilled_between_checks_matches_full_rescan` 對得上原本的缺陷。64 個合格輸出先通過檢查後，刪掉尾端 20 個、在索引 44 寫入 `LEADING_ROWS`、再補 19 個合格 token，長度回到 64，因此不會觸發 `count < scanned` 的重建。舊的 `RECHECK = 8` 只看索引 56..63，會漏掉索引 44 並回傳 `True`；現在這條路徑回傳 `False`，並與 `history_in_subset` 相同。

另外用 4,000 組隨機序列、每組 8 次介於兩次檢查之間的截斷、前綴刪除、slice 改寫、淨增長與重新綁定做了比對，與完整重掃沒有分歧。Prompt 排除 token 從視窗內滑出的邊界也一致。

驗證缺口：沒有跑真實 GPU serving，也沒有重放 draft CUDA graph。這次 diff 只動到 host 端的歷史資格判斷。
