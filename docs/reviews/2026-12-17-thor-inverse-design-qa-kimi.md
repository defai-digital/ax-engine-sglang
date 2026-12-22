**建議繼續，但僅做預設關閉、Thor 專用的最小改動。**

- 在 `fc1_block_inverse.py` 新增 direct-row 對角反函式及 16/32 節點包裝；保留現有 `invert16/32/64` 作參照。只把第 16 行的遮罩列擷取換成原始矩陣列載入，維持列遮罩、後續 reduction、遞迴順序、TF32x3 merge、四 warps、一 stage。
- 新增獨立 `AX_GDN_TREE_INVERSE=1`，並以類似 `tree_finish_launch` 的 selector 限制為 SM110、16/32 節點、B1–8、16 key heads、48 value heads、128 維及現有 dtype/state 形狀。由 `fc1_fused.py:198`、`:227` 傳入兩個呼叫端；未符合條件、64 節點及其他裝置一律走舊 kernel。

**安全與數值**

`X` 是原地更新；目前兩端都在 inverse 前寫入、inverse 後讀取，且所有對角及 off-diagonal 計算完成後才 store（`tree_kernels.py:205-213`、`ax_btree_kernels.py:162-170`）。新實作必須保持這個次序，所有 direct row 都讀原始 `P`，不可提前寫回任一對角塊。

非零值的捨入相同目前只是合理推論；masked sum 與直接載入對 `-0/+0` 可能不同。須加入全零、混合 `±0` 列及後續傳播的位元測試；若不同，應重現舊零號語意或放棄，而非放寬比較。改 warp 數會產生差異是已確認事實。

**放行門檻**

1. 擴充 `bench_tree_finish.py`：固定 finish，只切換 inverse；graph 內保留相同 input copy，覆蓋 B1–8、16/32 節點、單／批次兩路、random/chain/star、變動輸入與負 slot。逐位比較 `X`、輸出、keys/values/gains，並在兩台 Thor、服務所用 CUDA 13.0 assembler 下通過。
2. 用真實 48 層管線逐位比較所有中間及 accepted state；現有基準只有八層且只改 finish，CPU 測試僅涵蓋 launch selection。
3. 安裝 wheel 後做固定 prompt 的 C1/C2/C4、混合批次、state reuse 與多次 fresh-start A/B/A：所有 greedy 輸出 hash 相同，未 profile 的 HTTP throughput 有重現性增益，TTFT 無回歸。

**已確認：** inverse 總和約佔 116 ms 的 1.4%。**仍是假設：** synthetic 增益能轉成完整管線或 HTTP 增益；若完整 profile 無穩定收益即停止。
