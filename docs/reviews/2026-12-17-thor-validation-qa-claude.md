## 結論：沒有阻擋發布的問題

我只讀了程式碼，沒有修改、執行或連線任何裝置。

**1. 決定性啟動：證據足以結案，沒有阻擋項**
- `graph_hook` 在第 219 行就呼叫 `resolve()`，之後 `_plan_qwen4_thor` 才宣告 `flashinfer` 和 CUTLASS，並寫入 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`。這些都早於第 272 行的 `resolving_view`，順序正確。
- 有實測支持：之前沒有這些預設時，啟動先因 FA3 失敗，加上 FlashInfer 後又在 DeepGEMM K=8192 失敗。這次六次啟動都成功，表示環境變數在 scheduler 子行程確實生效，agy 提出的重啟問題已經回答。`determinism.json` 我逐項核對過：432 筆回應雜湊一致，所有 tok/s 平均值都和表格相符。
- 屬於假設、尚未證明：紀錄沒有存 server log 摘錄，所以沒有直接記錄實際選中的後端。這不擋發布。

**2. 啟動器：參數正確，但有一個可證明的環境變數漏洞**
- 參數和報告第 615–626 行的等價指令一致，測試也驗證了「只多一個 `--enable-deterministic-inference`」。
- **問題（已確認存在的程式路徑）：** 位置是 `run_qwen4_5090.sh` 的 `thor-deterministic` 分支。
  - 觸發條件：在報告第 577 行那個已經 export `AX_QWEN4_STABLE_HC=1 AX_QSA_SHORT_CONTEXT=1` 的 shell 裡直接執行。
  - 結果：`AX_QSA_SHORT_CONTEXT` 會照 `:-0` 原樣沿用 1，`STABLE_HC` 也完全不重設。`plan()` 不會拒絕 stable HC 加上決定性模式的組合，所以會靜默跑出非原子 HC 的輸出，和實測配置不同。
  - 現在只靠文件裡的「fresh shell」提醒擋住。
  - 修法：在這個分支強制 `AX_QWEN4_STABLE_HC=0`、`AX_QSA_SHORT_CONTEXT=0`，遇到 `AX_DFLASH_DRAFT_VOCAB=1` 直接報錯。測試改用一個會印出這些環境變數的假 python。
- 附帶一點：這個分支接受寬度 2–8，但決定性只量過 4、6、8。

**3. 取消測試：通過**
- `cancel_live_stream` 在第一個非空 chunk 才送出取消，要求 token IDs 是累積的、結束原因是 abort、最後有 `[DONE]`。`ignore_eos` 加 512 的設定讓請求不可能先自然結束，只要不是 abort 就計為錯誤。
- `checks.json` 的 `qstrict` 是 178/178，`tstrict2` 是 167/167，0 錯誤、重複結果 12/12，`tck8` 是 37/36，都和報告相符。
- 小問題：同時用 `--abort 0` 和 `--abort-after-first-chunk` 時，這個檢查等於沒做卻會通過。live 模式下送 abort 失敗的情況也沒有單元測試。

**4. 指定段落中的說法**
- **措辭不精確：** 第 224 行寫「89 graph-switching cases」。這 89 筆其實是請求組紀錄，真正的 full → subset → full 三段組只有 16 組（4 次啟動各 4 組），其餘像 sampled、schema 這些都沒有切到 subset。建議改成「89 組請求，含 16 次完整切換」。
- **紀錄無法佐證：** 第 160 行的「72 responses differed from non-atomic HC」、第 551 行的「64 tokens per reference」，以及取消表中 Qwen4 和 Tendem 的配置描述，在列出的 JSON 裡都沒有對應欄位。這些不算錯，但建議補進紀錄。
- **已核對、正確：** 2,079（852 / 1,227）、2,163,365,120、232,720、29 種 shape、1,148 / 0 都正確。Tree temperature 段落的 1,608 / 162 / 1,446、+2.03% / −0.05%、0.63% / 1.46% / 1.12%，以及 +1.79% / +1.18% / +1.68% 和 50/432 也都正確。
