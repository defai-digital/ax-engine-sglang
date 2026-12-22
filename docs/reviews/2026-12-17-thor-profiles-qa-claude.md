**建議：先寫成文件化配方，暫不加 `thor-throughput`。等 holdout 完成後，再加一個薄捷徑。**

**理由（證據）**
- 四槽用寬度六，目前只有 screen 支持。
- 新提示的測試（REPORT「Width on new prompts」）結果相反：寬度四在 C2/C4 比較快，100.31/136.54 對 90.87/135.66。
- 用已安裝 wheel 時，寬度六在 C4 同一次啟動的重複率只有 13/24。
- 八槽用寬度四有證據：Triton 下 C8 為 214.38/217.55。但 C8 重複率只有 6/24。
- 把還沒定案的寬度寫進捷徑，會讓操作員以為它已經驗證過。

**holdout 若支持，最小設計如下**
- 在 `run_qwen4_5090.sh` 加 `thor-throughput [4|8]`，比照 `thor-deterministic` 分支，轉成 `ax-tune`。
- 環境優先序：命令列位置參數 > 捷徑固定值 > 繼承的環境變數。
- 那七項設定一律明確 export，包括 `AX_QSA_SHORT_CONTEXT=1`。原因是第 186 行的 `${…:-0}` 會讓繼承值勝出。
- 不接受寬度覆寫，C1 調寬度留給 `ax-tune`。
- 自動插件與 `thor-deterministic` 都不改。

**回歸檢查**
- 在 `test_qwen4_optuna.py`：`thor-throughput 4/8` 產生的 argv，必須等於手動設好七項後 `ax-tune` 的 argv。
- 用相反值的殘留環境呼叫（SLOTS=8、WIDTH=8、flashinfer、HC/QSA/VOCAB=0），stdout 和環境回顯都不能變。
- 輸出不可含 `--enable-deterministic-inference`。
- 硬體上：在乾淨環境比較捷徑與手動啟動，`/server_info` 和 C1/C4/C8 的 output-ID hash 必須相同。

**會改變決定的結果**
- 在 Triton 加子集的 holdout 中，寬度六在 C2/C4 沒贏寬度四：兩種槽數都改用寬度四。
- cancellation 或準確率測試失敗：把子集移出捷徑，或維持只寫文件。

**GEMM 新預設審查**
1. **證據：** 非 deterministic 路徑不受影響。`test_thor_tree_deterministic_matmul_is_independent_of_attention` 的排除清單有涵蓋。
2. **假設，需優先確認：** tree 路徑只在 MoE hook 的 `resolve()` 才寫入 `os.environ`。`install().graph_hook` 遇到 TREE 加 deterministic 時只呼叫 `resolve_attention`，而它丟掉了 `plan()` 算出的 env。Qwen4 則在 graph hook 就寫入。
   - 若有程式在 deterministic 步驟讀這個變數，自動路徑仍會失敗。
   - 硬體上那次通過，可能是 `run_tendem_thor.sh:34` 已經 export 了它。
   - 測試沒有涵蓋 tree hook 的寫入時機。乾淨環境的硬體確認，必須不經這個啟動器。
3. **缺口：** `Plan.default_env` 會默默保留使用者明確設的 `1`，而 `describe()` 只列 `AX_`/`FC1_` 開頭的變數，啟動摘要看不到它。`thor-deterministic` 既不清除也不拒絕這個值；Tendem 啟動器則會拒絕。建議在 `plan()` 加一則 note，並讓 `thor-deterministic` 拒絕它。
4. **假設：** M=256、N=96、K=5120 是 BF16 矩陣乘，可能是 GDN 的 `in_proj_ba`。BF16 27B、原生 DFLASH 和 `AX_TREE=0` 都被 `_thor_tree_pair` 或 route 條件排除，可能一樣會失敗卻沒有提示。建議只加 note，不改預設。
