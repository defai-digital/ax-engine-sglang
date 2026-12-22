**判決：條件式通過。** 靜態閱讀未見到已證實、會單獨讓 greedy 列在 mixed 呼叫上用錯 tie rule 或吃掉 sampled 列的阻擋型實作缺陷。Homogeneous 快路徑、先跑原 selector、cutoff 轉交、`torch.argmax`、以及熱路徑不加 `synchronize`，都與 Thor 診斷一致。剩餘是缺測、連線控制證據不足，以及進行中的冷 HTTP／wheel 驗證。

## 發現

**1. 缺測（高）** `gpu_dflash_mixed.py:120–133`
觸發：mixed 合成列。`native_greedy_differences` 只寫入摘要。
後果：第一份合成夾具在 native 上已對齊（`mixed-selector.json` 的 `native_greedy_mismatch: 0`）。多出來的高平手列若仍對齊，裝置測試會綠、卻沒有 Thor 那種負對照。
最小測試：`mode=="mixed"` 且 `seeds>=100` 時要求該計數 `>0`，否則失敗。Holdout 仍是真實負對照。

**2. 缺測（中）** `check_stream_reuse.py:133–137, 177–179`
觸發：`drop`／`short` 波次。`at_barrier` 有記錄，`ok` 只用 `before_survivor_ended == slots-1`。
後果：未呼叫 abort 時，替換請求只要在 512-token 結束前拿到 token 就算過；無法證明 disconnect 已讓出 slot。`test_stream_reuse.py` 把 `load` 做成 `{}`。
最小測試：peer 在 barrier 時 `num_running_reqs==slots`；drop 後替換的 waiting／running 與 survivor 一致。這是連線控制缺口。

**3. 缺測（中）** `check_qwen4_mixed.py:112–115`
觸發：對已啟動伺服器跑 holdout。只檢查 slots、radix、deterministic、`DFLASH`。
後果：錯誤寬度、未開 block verification、或未設 `AX_DFLASH_MIXED_GREEDY` 仍會開跑；失敗要等 token 對不上。冷 HTTP 仍在進行。
最小測試：拒絕 width∉{4,8} 或 `speculative_use_block_verification` 非真；在 receipt 寫入 flag。

**4. 量測範圍（低）** `gpu_dflash_mixed.py:65–84`
觸發：CUDA graph 25 次 replay。
後果：38–332µs 是額外 GPU kernel，不含 wrap 的 Python。eager 路徑會更貴。功能正確性不受影響。

**5. 不確定（低）** `ax_dflash_mixed.py:42–45`
觸發：`AcceptGreedy.execute(..., target_predict=torch.argmax(...))` 為長度 `bs*width` 的 1D；day-0 全 greedy 會 `.view(bs, block)`。CPU 測鎖定 1D（`test_dflash_mixed.py:129`）。
後果：若 kernel 內部 `view` 則等價；否則裝置測試應直接炸。此次未跑 GPU。

## 已對齊的行為

Cutoff：`kwargs.get("cutoff_verify_lens")` 進 `AcceptGreedy`；CPU 有 tensor，裝置有 `None` 與 tensor。啟動：`plan()` 要 day-0、SM110、DFLASH、deterministic、block verify、寬度 4/8；`config.validate` 擋子集／stable HC／短 QSA；`compat`／`doctor` 釘版本。Homogeneous：`is_all_greedy` 或非 `is_any_greedy` 時原樣返回。RNG：先 `original(...)`。熱路徑無額外同步。

**阻擋 vs 可選：** 無已證實的阻擋型實作缺陷。合併前應補 native 負對照與 barrier 佔用斷言。Holdout HTTP 與 installed wheel 在完成前，不能宣稱 Thor mixed greedy 已在服務路徑上關閉。
