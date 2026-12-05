**建議先不提交。** 啟動路徑已修正上一輪的主要問題，但 `doctor` 的 replay 資格判斷仍和啟動規劃不一致。

**阻擋項目** — `doctor.diagnose()` 的 tree 驗證已合併 `settings.args`，但後面的 replay 資格探測仍傳入原始 `args`。我在 SM110 tree 和原生 DFLASH 都重現了同一矛盾。只靠紀錄提供寬度 16 時，報告沒有錯誤，且宣告 `enable_linear_replayssm_spec=True`，卻回報 `gdn_chain_replay.eligible=False`。改傳 `--speculative-num-draft-tokens 16` 就回報 `True`。建議讓 replay 探測也合併 `settings.args`，但不要套用 tree 驗證專用的 config 寬度回退，並加上紀錄與旗標的報告等價測試。[doctor.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py)

**已核實的修正**

- 別名 8 優先於紀錄 16，別名 0 會被 tree 環境驗證拒絕。紀錄寬度在 replay、tree block 和 SM110 attention 規劃前寫入區域淺拷貝，不會改到原始 `ServerArgs` 或 `resolve()` 的 `launched.attention_backend`。Qwen4 在套用紀錄前返回，verified、parity 和 `AX_AUTO_DEFAULTS=0` 都不採用紀錄寬度。原生 DFLASH 也會輸出 config 寬度差異提示。[defaults.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py)
- 上一輪會崩潰的畸形紀錄已能回退，字串 `requires` 不會逐字輸出，布林與非整數浮點寬度會被拒絕，同 repo 未指定 revision 會提示未核對。`doctor` 不再回報未知 schema。README 已補上別名、紀錄優先序和靜默回退。小地方是 `AX_AUTO_DEFAULTS=0` 只停用寬度推導，`doctor` 仍可顯示紀錄提示。[tendem.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py) · [README.md](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md)

另有一個非阻擋的 SM110 邊界情況。兩個 hook 讀到同一份紀錄時結果一致，但若只有晚期讀取成功，啟動會採用寬度 16，attention 則保留早期選定的 FlashInfer。這是既有的「不在晚期換 backend」規則，不是淺拷貝洩漏。[defaults.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py)

唯讀重跑了 118 個相關 CPU 測試，全數通過。未重跑完整 529 個測試，也未啟動 GPU 服務。
