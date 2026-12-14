# Thor 的樹狀卷積及狀態視窗

請用繁體中文獨立審查。僅可閱讀及搜尋以下檔案，勿執行 shell、測試、
連網、寫檔、閱讀其他評審或委派工作。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/fc1_conv.py` 的單筆及批次 dispatch，
   以及同目錄 `ax_btree_kernels.py` 的 `_conv`、`tree_conv` 和 `_snapshots`。
2. 同目錄 `fc1_fused.py` 的 `track_checkpoint`、`fused_commit` 及
   `ax_btree.py` 的 `tree_arrays`。
3. `ax-engine-sglang/tests/gpu_btree_kernels.py` 的卷積與負值案例，
   `ax-engine-sglang/README.md` 的 GDN 設定。

## 要決定的事

單筆和批次卷積使用四個位置，寫回三個歷史值。請審查來源與目的 slot
各自為負、補齊列、非連續記憶體和 in-place 提交的契約。明確區分
「核心遇到這筆輸入的行為」及「服務是否真的會產生這筆輸入」。
針對 SM110 的 16 或 32 節點、10240 個通道和 1 至 8 筆請求，考慮共用
核心、調整 launch 或減少全域記憶體流量。希望維持現有 BF16 的每個輸出
和視窗位元、歷史索引及其餘架構的相容性。尚未決定要調整哪些項目。

## 回覆格式

限 800 字。依嚴重程度列出具體的程式位置、可重現的最小測例及修正建議，
再選擇一個最值得測量的效能改動。說明何種結果會讓你放棄這個改動。
