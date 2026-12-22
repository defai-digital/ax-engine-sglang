**結論：** 只有一個阻擋項，就是 SM110 決定性推論的「自動」解析時機。其他路由沒有發現會出錯的結果，也沒看到穩態 replay 裡有同步。以下全部是唯讀檢查，沒有跑測試，也沒有連線。

**1. 已確認（依本 repo 程式碼）：注意力後端宣告得太晚**
- **函式：** `_plan_qwen4_thor` 由 `graph_hook` 呼叫，掛在 `handle_cuda_graph_config` 上（`defaults.py:1395`）。
- **觸發：** SM110 上的 Qwen4 NVFP4、`DFLASH`，加上 `--enable-deterministic-inference`，而且沒有指定任何注意力旗標。
- **原因：** 程式碼自己的註解寫明注意力步驟在管線最前面（`defaults.py:1396`）。早期 hook `resolve_attention` 只放行 `TREE_ATTENTION_SM110`，而且 `tree_attention_candidate` 要求 `FC1_DFLASH_TREE`，所以 `DFLASH` 永遠不會提早宣告。等到 `graph_hook` 執行時，SGLang 多半已經填好後端（例如 FA3），`all(... is None)` 不成立，就不會改成 `flashinfer`。這與硬體上「先試 FA3」的觀察一致。
- **測試缺口：** 現有測試只直接呼叫 `plan()`，沒有涵蓋 hook 的執行順序。
- **修正：** 讓 `resolve_attention` 接受 Qwen4 SM110 決定性推論的選擇。
- **最小測試：** 擴充 `test_the_attention_default_is_declared_before_sglang_resolves_the_backend`，斷言 `flashinfer` 的宣告出現在 `"built-in"` 之前。
- DeepGEMM 環境變數由 `resolve()` 寫入 `os.environ`，應該會被子行程繼承；SGLang 何時讀取它是假設，未驗證。

**2. 假設：1,024 列尾段的掃描沒有涵蓋所有寬度**
- **函式：** `subset_topk` 和 `dense_views`。
- **觸發：** Thor 上用 `QWEN4_TUNE_WIDTH=2/3/5/7` 啟動。`run_qwen4_5090.sh` 允許 2–8，但報告只掃了寬度 4、6、8，B1–8 共 21 種列數，執行時也沒有防護。
- **後果：** 不會產生錯誤輸出，因為目標模型仍用完整詞表驗證。但 BF16 捨入若改變，候選提案會跟著變，Thor NVFP4 的 greedy 回覆可能和完整詞表的結果不同。
- **修正：** 二選一：擷取時只啟用已掃描的 `(bs, width)` 組合，或把掃描補上 2、3、5、7。

**3. 假設：融合樹搜尋遇到 NaN 時與 PyTorch 結果不同**
- **函式：** `ax_btree_search.build_trees` 和 `_expand`。
- **原因：** 融合路徑用 `torch.where(scores > -inf, …)` 和 `score > -inf`，會把 NaN 當成 −inf；PyTorch 的 `topk` 則把 NaN 排在最前面。`warmup_search` 只用第一次的實際輸入比對一次。
- **觸發：** warmup 之後，lattice 出現 NaN。
- **後果：** 樹的形狀會靜默地和 PyTorch 不同。影響只在草稿端，不會讓輸出出錯。
- **最小測試：** 在 `c0` 或 `logc` 裡放入 NaN，比對融合路徑與參考路徑的輸出。或者在說明文件裡寫明只保證有限輸入。

**檢查過、未發現缺陷的部分**
- **graph-key：** 原生到子集的對照表只在 `projected` 時寫入；明確指定的 variant、沒擷取的尺寸和目標 runner 都維持原生 key。
- **擷取失敗：** 例外發生時，記憶池與 contextvar 都會還原。
- **儲存位置：** 每輪的佈局檢查只讀 `data_ptr`、shape 和 stride，不會造成同步。
- **`LatticeBuffers.check()`：** 同樣不同步。
- **`ax_dflash_activity`：** 現在 `qwen4_stable_hc` 也會安裝它，但沒有 `AX_DFLASH_BENCH_ACTIVITY=1` 時不做任何事，既有 profile 的行為不變。
- **`paged_blocks`：** 在 `row_width ≤ 2048` 的條件下，`counts ≤ 512`，結果與原本的 `torch.where` 路徑相同。

**各路由出貨建議**

| 路由 | 建議 |
|---|---|
| Qwen4 SM110 CUTLASS MoE 預設 | 可出貨 |
| 決定性推論自動解析 | 修好 #1 之前不出貨；可先寫明要手動加 `--attention-backend flashinfer` 和 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` |
| Qwen4 草稿詞表（views） | 維持選用，不設為預設 |
| SM110 短上下文 QSA | 維持選用 |
| Tendem Thor 啟動器 | 可出貨 |
| 融合 btree 搜尋 | 維持選用 |
| lattice 直接讀取 sampler 緩衝區 | 可出貨 |

`run_qwen4_5090.sh` 在 Thor 上現在對寬度 4 和 8 也會加上 `--cuda-graph-backend-prefill breakable`。舊的 Thor `ax-tune` 數據可能需要註明這點才能互相比較。
