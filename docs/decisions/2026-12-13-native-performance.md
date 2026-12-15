# AX Engine for SGLang 是否值得引入更多 Rust 或組合語言？

2026-12-13，評審基準 `194721900035`，一般路徑固定使用 SGLang 1.0.0。

**建議維持 Python 外掛與現有 GPU 核心。** 先處理 B200 的預填相容性，量測批次樹的同步和草稿模型啟動前的工作。Rust 值得留給已確認耗時、能整批處理的 CPU 工作。目前沒有足夠證據支持大規模移植、手寫 CPU 組合語言或 GPU SASS。

## 語言選擇能影響哪些工作？

| 選項 | 判斷與依據 |
|---|---|
| Rust 主機端擴充 | 暫緩。[SGLang 負責排程與模型執行](../../README.md#components-and-workflow)。AX 在啟動時[產生 worker](../../ax-engine-sglang/ax_engine_sglang/worker_gen.py#L73)。[單筆建樹](../../ax-engine-sglang/ax_engine_sglang/ax_lattice.py#L210)及[批次建樹](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L200)在暖機後重播 CUDA Graph，圖內工作[不必逐一經過 Python 分派](https://docs.pytorch.org/docs/2.14/notes/cuda.html#why-cuda-graphs)。圖外仍有輸入準備、規則判斷與同步。 |
| CPU 組合語言 | 未找到佔用大量關鍵路徑時間的 CPU 數值迴圈。需分別維護 x86-64 與 Arm64 實作。若有新證據，先測編譯器產生的向量指令。 |
| GPU inline PTX | 保留給特定指令。[現有 Triton 核心](../../ax-engine-sglang/ax_engine_sglang/ax_norm_fp4.py#L31)已用近似倒數與 FP4 轉換。舊版 B200 實驗中，整個融合選項在單用戶快約 4–5%，但 24 筆貪婪輸出有 18 筆改變，八用戶程式題的平均請求時間從 264 增至 271 ms。[該實驗](../../results/b200_gdn_prefill_break/REPORT.md#results)沒有單獨隔離 PTX 的作用，輸出不同也不能直接判為品質下降。 |
| 手寫 GPU SASS | 暫不投入。先檢視編譯器輸出及實測瓶頸。[PTX 會轉成特定 GPU 的機器碼](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)，手工維護多代架構的成本高。優先測試減少資料搬移、融合及既有 GEMM 後端。[Thor 上的 MiniMax 測試](../../results/minimax_thor_speed/REPORT.md#where-target-verification-spends-its-gpu-time)用四列配對輸入時，兩層各自最快的設定僅省下 0.6% 和 0.4% 的核心耗時。這是同一類核心的調參結果，無法推定 SASS 的加速上限。 |

本次從評審版本建出的 AX wheel 為 `py3-none-any`。[發佈流程](../../.github/workflows/pypi.yml#L40)用同一份 wheel 驗證 Linux x86-64、Arm64 和 Python 3.11、3.12。內含 Rust 動態庫會增加[各平台建置和測試](https://packaging.python.org/en/latest/guides/packaging-binary-extensions/#building-binary-extensions)。Apple Silicon 的 Rust/MLX 引擎與本外掛[共享契約與測例](2026-11-17-maintenance-boundaries.md#contracts)，各自保有執行路徑。

## 實驗告訴我們什麼？

- **同步有直接的對照證據。** B200、Qwen3.5-9B、SGLang 0.5.22、單用戶的[配對實驗](../../results/track_l_l0/REPORT.md#l0d-follow-up-per-round-overhead-removed-paired-measurement-2026-11-15)中，減少回讀與啟動開銷後，三類工作負載吞吐提高 11.3–12.3%。僅加回每輪一次 GPU 同步，對相同基準的提升就縮至 1.4–2.0%。三組逐筆輸出一致。這能說明同步的代價，無法預測新版批次樹能省多少。
- **Rust 在局部確實可以更快。** 在 M2 Ultra 上，用一批四筆請求測試固定規則，選路與節點數計算約 1.39 µs。預先查表後，Python 約 0.057 µs，Rust／PyO3 約 0.054 µs。GDN 預填建表原本用 NumPy 花費 9.6–9.8 µs。直接寫入預先配置的緩衝區後，Python 用了 3.1–3.3 µs，Rust 用了 0.17–0.25 µs。這張表在[更新預填資料時](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L223)建立，不能按網路層數或生成 token 數放大。這些是獨立 CPU 微基準。[實驗程式、條件與限制](data/2026-12-13-native-performance/README.md)
- **輪間空檔只涵蓋部分時間。** 重算 [RTX 5090 上 Qwen4 原生 DFlash2 的 Nsight 資料](../../results/qwen4_rtx5090_restart_variation/REPORT.md#separate-nsight-systems-capture)，單一和四個並行用戶端（C1／C4）的目標驗證區間中位數為 6.13／8.05 ms，草稿推論為 2.11／2.15 ms。相鄰解碼輪間的空檔中位數為 0.201／0.207 ms。草稿推論區間內，呼叫 `cudaGraphLaunch` 之前就有 0.899／0.903 ms 沒有 kernel 或複製、填值紀錄。[另一個 C4 對照](data/2026-12-13-native-performance/README.md#rtx-5090-草稿執行區間)為 0.929 ms。這些區間有包含關係，各項中位數不能相加。這是舊版 `cd1dc284` 的線索，可能包含後端規劃、排程和追蹤成本，無法直接當成 Python 耗時或可回收時間。

## 建議的實驗順序

1. **先處理 B200 預填相容性。** 在符合條件的 GDN 模型上，[預設設定](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L772)仍會開啟 AX 預填圖。[快取存取](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L142)呼叫了 `HybridReqToTokenPool` 沒有的方法。[1.0.0 的 replay8 與 tree32](../../results/b200_sglang_v1_speed/REPORT.md#ax-startup-compatibility)在 Qwen3.8-27B NVFP4 上都靠 `AX_GDN_PREFILL_GRAPH=0` 才能啟動，SGLang 自己的預填圖仍然保留。已核對 [1.0.0 wheel](https://pypi.org/project/sglang/1.0.0/#files) 與[上游狀態路由](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py#L169-L177)。應評估使用 `backend.state_layer_cache(layer.layer_id)` 並對照[原生擷取條件](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/linear/gdn_backend.py#L750-L790)，檢查狀態佈局、填充列及回退路徑。以同版本且關閉 AX 預填圖的服務作控制組，重測首個 token 延遲（TTFT）與吞吐量。

   舊版 0.5.23 的[主機端預填耗時曾從 23.2 降至 2.8 ms](../../results/b200_gdn_prefill_graph/REPORT.md#where-the-eight-client-prefill-step-went)。[後續改成分段擷取](../../results/b200_gdn_prefill_break/REPORT.md#changes)以減少 GPU 處理填充列的成本，主機耗時回升到 4.8 ms，八用戶平均請求時間卻縮短 5.2–5.9%。應以端到端表現判斷，這些數值也需在 1.0.0 重測。

2. **量測批次樹的精確前綴回讀。** [`_verify_batched`](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L30-L60) 在建樹與快取位置計算之後，每輪把 GPU 前綴長度複製到 CPU。舊版 Thor 在[自適應節點統計](../../results/thor_batched_trees/REPORT.md#tree-size-from-measurements-ax_btree_nodes_by_batchadaptive)中每輪回讀一次，曾使 32 節點的每輪耗時增加 3.6–4.2%。那次量的是統計回讀，目前這行前綴回讀的成本未知。先在符合條件的 SM110／SM120 貪婪批次上量等待時間，再試提前非同步複製至鎖頁記憶體，在規劃前用 CUDA event 確認資料就緒。FlashInfer 需要精確偏移，排程器的鏡像可能落後一輪。只有確認 KV 規劃、遮罩打包與驗證都能正確處理長度上界時，才測試沿用[單筆快速路徑](../../ax-engine-sglang/ax_engine_sglang/ax_fast.py#L63)的做法。核對遮罩、重排後的請求、已接受 token、KV 與循環狀態。

3. **分開追蹤草稿準備、graph 啟動與目標驗證。** 使用 `AXPROF_SYNC=0 AXPROF_NVTX=1`，確認生成的 worker 已安裝追蹤點。[現有 tree_build 標記](../../benchmarks/sglang/axprof.py#L169-L175)只包裝 `fc1_builder.Builder`，需另外標示兩個 lattice builder 和前綴回讀。檢查草稿 metadata 準備是否可批次化或擷取。若瓶頸落在驗證核心，用實際列數量測記憶體流量、等待及指令，再決定是否改 Triton 或 PTX。

## 什麼結果會改變建議？

先找出無法與 GPU 重疊的純 CPU 計算，再估算收益。舉例而言，若它佔端到端時間 2%，即使該段快 10 倍，其他工作和輸出不變，理想加速也只有 `1 / (0.98 + 0.02 / 10) ≈ 1.018×`。這是示例，並非本專案的實測比例。

若找到足夠大的區段，先做每批一次呼叫的選用式 Rust 實驗，含資料轉換及 Python 邊界成本，並保留 Python 對照。用同 GPU、模型修訂、輸入 token、輸出長度、精度、快取與 seed 42，暖機後交錯多次獨立啟動。分別測單一及 2、4、8 個並行用戶端。關閉 profiler 後，以總輸出 token 數除以整批實際耗時來計算吞吐量，另比較 TTFT、p95 請求延遲和每次驗證接受的 token 數。效果需超過同設定重跑的波動，且通過固定輸入狀態、貪婪輸出及適用的抽樣分布檢查。

## 評審與驗證範圍

依照[評審簡報](../reviews/2026-12-13-native-performance-qa-brief.md)完成的六份唯讀評審，都建議暫緩全面更換語言。
[Codex](../reviews/2026-12-13-native-performance-qa-codex.md)、[MiniMax](../reviews/2026-12-13-native-performance-qa-MiniMax-M4.md) 和 [GLM](../reviews/2026-12-13-native-performance-qa-glm-5.4.md) 都列出預填相容性和批次回讀。
[Claude](../reviews/2026-12-13-native-performance-qa-claude.md) 提出 Triton 上界路徑，[AGY](../reviews/2026-12-13-native-performance-qa-agy.md) 著重樹節點數，[Grok](../reviews/2026-12-13-native-performance-qa-grok.md) 建議分離快照核心。B200 已有啟動失敗紀錄，而批次樹有明確的同步點，因此建議先處理這兩處。節點數會改變接受率，需與語言實驗分開。

12 月 13 日僅評審與隔離實驗。執行 `python -m unittest discover -s ax-engine-sglang/tests`，671 項通過、9 項跳過，wheel 建置成功。當日未改動服務程式、預設值或依賴，未在 NVIDIA GPU 上執行新的端到端測試。

## 12 月 14 日在兩台 Jetson AGX Thor 上的驗證

**維持原建議。** 這次直接比較 SGLang 1.0.0 隨附的 Rust 前綴快取索引和
Python 實作。AX 的候選樹仍由 GPU 建立及驗證。另以相同模型、精度和樹大小
比較 AX 原始碼 `194721900035` 和 `7b4cc9d625d6`。

- [Rust 索引](../../results/sglang_v1_radix_core_thor_2026-12-14/REPORT.md)在八人共享前綴時，
  將查找的 CPU 時間中位數從約 26 降到 10 微秒。所有受測索引方法省下的
  CPU 時間相當於用戶端耗時的約 0.04%。冷快取下的 128 token 串流快了
  1.62%，每次驗證的產出也增加 1.94%。固定每批八筆後，同一情境只快
  0.02%，四種情境共 768 筆輸出及驗證次數全數一致。保留現行後端選擇。
  若日後有更大索引或大量淘汰，應在該負載重新量測。
- [GPU 追蹤與指令比較](../../results/sglang_v1_tree_gpu_thor_2026-12-14/REPORT.md)中，
  驗證遮罩建立前的主機同步從 69 輪全部發生降至零輪。針對暫存器溢出的
  28 種變體中，4 種結果有差異，另外 24 種沒有速度優勢。此次保留 Triton
  及既有矩陣乘法後端。尚無值得手寫 CPU 組合語言或 GPU SASS 的量測依據。
- [端到端服務](../../results/sglang_v1_tree_thor_2026-12-14/REPORT.md)在八人並行、
  固定 32 節點下提高 7.77%，自動選擇樹大小提高 4.31%。固定 32 節點的
  單人增幅只有 0.75%。另以固定批次重測，所有並行度共 1,120 筆輸出和驗證次數
  全數一致，八人吞吐量提高 6.17%。隨後每版 4,800 筆獨立短串流的首 token
  延遲中位數從 366 增至 383 毫秒，p95 從 1,095 降至 1,073 毫秒。動態排程下的
  [完整答案測試](../../results/sglang_v1_tree_quality_thor_2026-12-14/REPORT.md)
  沒有觀察到穩定的正確率退步，仍無法保證逐 token 一致。

這些數據只適用於受測的 Thor、Qwen3.8-27B NVFP4 和 DFlash2。B200 的
AX 預填圖已改為需明確啟用。Thor 驗證了狀態路由及重播流程，最後一道
FlashInfer 運算使用替代測試，仍需在 SM100 上實測。
