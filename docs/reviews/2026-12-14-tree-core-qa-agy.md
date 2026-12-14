**索引與樹區分**：SGLang 快取索引（`UnifiedTreeCore`/`RustUnifiedTreeCore`）管跨請求前綴與 KV/GDN/Mamba 狀態（`extra_buffer`、間隔 256）；AX 候選樹僅於單輪 decode 展開驗證樹並寫入接受狀態，不跨請求索引。

**三大風險與控制**
1. **降槽、快取污染與節點漂移**：開 radix cache 可能觸及 Mamba 上限而降槽；未清 page cache 會縮池；重複預熱污染無前綴組；預設 `AX_BTREE_NODES_BY_BATCH` 於 C8 會降為 16 節點。控制：清 page cache；查 log 確認 8 槽、池大小與 `Tree Core`；設 `AX_BTREE_NODES_BY_BATCH=0`；無前綴組用唯一前綴。
2. **清變數與冷啟動**：`bench_27b_nvfp4.py` 會清 `SGLANG_*`，`compare_27b_runs.py` 因 `flags` 相異拒比。控制：顯式保留 `SGLANG_RUST_BUILD_MODE=never` 與後端變數；AB/BA 獨立重啟並完成圖捕獲後計時。
3. **NVFP4 分歧與短輸出**：Thor NVFP4 約 3% 分歧；8-token 若首包送完，`stream_request` 的 `tpot_s` 為 `None`。控制：設 `ignore_eos=True` 並核對 `tokens_per_verify`；8-token 比 TTFT，128-token 比 TPOT。

**命中驗證**：核對 `cached_tokens` 或 server 命中統計：冷首輪與無共用組為 0，共用組重複請求應升至前綴長（256 倍數）。

**最小矩陣與判準**
- 矩陣：2 台 Thor 獨立 AB/BA；固定 27B NVFP4、8 槽、Triton、`extra_buffer`、間隔 256、開 radix cache、`AX_BTREE_NODES_BY_BATCH=0`；測 `{8,128}` token × `{無共用,共用長前綴}` × `{C1,C8}`，各 3 輪。
- 判準：確認 `RustUnifiedTreeCore` 且無降槽；共用前綴 C8 的 TTFT(P95) 或吞吐在兩台同向改善 >3–5%；無共用組與 C1/128 token 無退步(±2% 內)且 `tokens_per_verify` 一致，始換預設。
