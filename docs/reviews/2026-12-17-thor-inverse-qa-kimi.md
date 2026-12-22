**結論：未發現已確認的阻斷性正確性、穩定性或 hot-path 問題。** 建議 inverse 與八槽模式都維持 opt-in，直到兩台 Thor 完成裝置驗證。

- **Aliasing／bounds：** 每個 program 獨佔一個 head；32 節點版本在首次 store 前完成 `d0`、`d1` 及 off-diagonal 讀取，未見新增原地覆寫風險（`fc1_block_inverse.py:87-114`）。直接列載入固定 16 lanes，位於 16/32 節點矩陣範圍內。舊 kernels 保留，launch 維持四 warps、一 stage（`fc1_block_inverse.py:117-121`）。
- **Gating／rollback：** `AX_GDN_TREE_INVERSE` 預設關閉（`config.py:77,228`）；selector 限定 SM110、16/32 節點、B1–8 及既定 dtype/形狀，其他情況回退舊路徑（`ax_gdn_verify_tiles.py:50-70`）。兩個呼叫端均正確傳遞選項（`fc1_fused.py:195-200,226-229`）。
- **驗證有效性：** 基準以位元比較原地反矩陣、輸出及 keys/values/gains，涵蓋動態 graph 輸入、負 slot、負零與次正规數，能抓出錯誤結果（`bench_tree_finish.py:87-121,151-171`）。CPU 測試覆蓋獨立旗標及 fallback（`test_gdn_verify_tiles.py:40-75`）。
- **八槽：** 僅明確選擇八槽時加入 `--min-free-slots-delay 1`（`run_qwen4_5090.sh:36-46,108-113`）；A/B 指令核對 server 實際設定（`ab_dflash_draft_vocab.py:43-54`）。deterministic 路由固定四槽，因此此 throughput 選項不會混入該模式。

**仍是假設：** `+0.0` 可能被編譯器折疊，以及跨 warp 可見性問題；目前沒有證據構成缺陷。任何位元差異都應直接回退舊 kernel，不能放寬比較。

最重要的剩餘檢查：兩台 Thor 用服務版 ptxas 跑完整 16-shape 對抗性及重複 graph replay；48 層中間值、accepted/checkpoint state 與 state reuse；C1/C2/C4/C8 fresh-start A/B/A。八槽另需驗證滿載即時 admission、批次升降、KV/graph 邊界及記憶體穩定性。未執行測試，以上為靜態審查結論。
