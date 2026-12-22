- **結論：有條件支持隔離試點，暫不預設出貨。** 當有效長度不超過 `row_width≤2048`、完整壓縮區塊不超過 512，且原生 deterministic kernel 保證遞增相對索引與 `-1` padding 時，Top-K 必然保留全部有效區塊，省略 score logits 在代數上等價。任一 same-forward 原生／捷徑索引或 KV 狀態不一致，即可推翻此建議；目前尚未證明所有 metadata、tail 與 capture 路徑滿足前提。

- **嚴重：prefill 的位置與尾區塊語義仍是主要風險。** `qsa_short_context.py:53-87` 將 decode、target-verify、draft-extend-v2 以外模式全部視為 prefill；`qsa_prefill.py:38-43` 自行處理完整區塊、partial tail 及超出 length 的 padded position。**觸發：** packed/chunked prefill、未分類 forward mode、圖形 padding。**最小測試：** 在 deterministic eager/capture 中，以 length `{1,3,4,5,1792}`、padded position `2047`、列數 `{32,256,257}`，逐列比較實際原生 `top_k_ragged_transform`＋expansion 與捷徑的完整輸出、shape、dtype。

- **嚴重：paged counts、推測窗口與持久 KV 內容尚未形成閉環。** `qsa_short_context.py:60-97` 在 deferred 路徑信任 compressed counts，其他路徑則使用 positions/lengths；圖形 metadata 來自 `ax_qsa.py:93-108`。**觸發：** width 4/8 跨壓縮群邊界、B1/B4/B8 graph replay、padded rows。**最小測試：** 對每種 mode 重放 `length mod 4={0,1,2,3}`，比較原生索引，並在 commit 後比較 compressed keys、RoPE/positions 與整個相關 KV pool。注意 `ax_qsa.py:274` 會在 `AX_QSA_CHECK=1` 時停用捷徑，需另設診斷插樁。

- **高：現有證據沒有覆蓋 deterministic 捷徑。** 測試固定 batch-invariant 為 false（`test_qsa_short_context.py:29`），CUDA reference 也重用相同構造公式（`:190-193`）；報告中的 deterministic launches 明確關閉捷徑（`REPORT.md:248-252`）。**最小測試：** 同一 deterministic forward 同時執行原生 shadow 與候選路徑，而非比較不同伺服器或沿用非 deterministic 結果。

- **高：mixed-greedy 是獨立故障域。** sampled companions 會改變 greedy tie 接受長度與 bonus token（`REPORT.md:407-449`）；QSA 等價不能修復它。**最小測試：** 固定 selector 設定做 QSA A/B，再執行 `check_qwen4_mixed.py:69-91` 的全部 companion、正反向；selector 開／關不得與 QSA 旗標連動。

**部署決策與拒絕條件**

新旗標須同時要求明確 opt-in、`AX_QSA_SHORT_CONTEXT=1`、batch-invariant、SM110 及完整版本指紋；任何不符合即 native。`run_qwen4_5090.sh:36` 的預設清零保持不變，僅以獨立明確參數啟用試點。

出貨前要求：上述裝置矩陣零差異；width 4/8、slots 4/8 的固定批次 C1/C4/C8、重啟及正反序皆與原生 token-for-token 相同；`row_width>2048`、非 pinned stack 確實 fallback；配對 ABBA 有超越噪聲的端對端收益。任何原生基線沒有的索引/KV/token 差異、capture 失敗、fallback 失效或無可測收益，均拒絕出貨。一般 deterministic 宣稱另須 mixed-greedy 全過，否則僅限 all-greedy。
