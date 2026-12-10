以下依據 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md)、[probe_minimax_nvfp4_moe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_minimax_nvfp4_moe.py) 與 [probe_thor_allreduce.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_thor_allreduce.py) 的內容，將**實測數據**、**估算**與**假設**分開整理，並回答探針量測缺陷與後續引擎改動建議。

---

### 一、實測數據（Measurements）

1. **PP2 端到端吞吐與延遲（雙 Thor 120 W、NVFP4、BF16 KV、10GbE socket）**：
   - **Stock SGLang 1.0.0**（decode CUDA graphs 1/2/4、FlashInfer CUTLASS、native PP overlap flags）：
     - Boot 1：C1 `17.46` tok/s（median TTFT `420 ms`）、C4 `42.72` tok/s（`675 ms`）。
     - Boot 2：C1 `17.32` tok/s（`427 ms`）、C4 `39.98` tok/s（`650 ms`；兩次 C4 pass 分別為 `42.57` 與 `37.68` tok/s，pooled C4 較 Boot 1 低 `6.4%`）。
     - C2：`27.14` tok/s（`525 ms`）。
   - **AX PP2 EAGLE3（1-step、32K draft vocab）**：
     - 基礎 1-step：C1 `18.92` tok/s（`445 ms`）[Boot 2: `18.82` tok/s]；C2 `24.14` tok/s（`494 ms`）；C4 `27.92` tok/s（`714 ms`）[Boot 2: `27.97` tok/s]。報告僅記錄整體典型每次 verify 前進 `1.5–1.8` tokens，**未分開記錄 C1 與 C4 的 accepted/proposed 比率**。
     - 加上 `--pp-async-batch-depth 1`：C1 `18.69` tok/s、C4 `32.77` tok/s；Rank 0 host output wait 從 `99.5 ms` 降至 `11.2 ms`，且 24 個 verify step 的 batch 分佈從「24 次 size-2」變為「8 次 size-2 + 16 次 size-1」。
     - 最佳 C4 變體（1-step + extra PP slot + `34/28` 層切分）：C1 `18.53` tok/s、C4 `33.45` tok/s（仍落後 Boot 1 Stock C4 `21.7%`）。
2. **C4 Trace GPU Kernel 數據**：
   - Stock C4（24 decode steps）：grouped CUTLASS MoE kernels 佔 rank 0 summed GPU kernel durations 約 `375 ms / 726 ms`、rank 1 約 `383 ms / 862 ms`（皆為 GPU event 加總，非 wall time，且 kernel 可能重疊）。
   - Scheduler batch size 2 的 rank-0 grouped MoE GEMM GPU-event sum：EAGLE3 verify（較大輸入）為 `26.68 ms`，對比 native decode 同形狀為 `15.13 ms`。
3. **單層 MoE 探針與品質**：
   - [probe_minimax_nvfp4_moe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_minimax_nvfp4_moe.py) 載入完整 256-expert NVFP4 權重（`hidden=3072`、`intermediate=1536`、`top_k=8`）並進行 CUDA graph replay；初步看似有效的 tactic 在持續 GPU warm-up 後消失。
   - 品質方面，各配置皆通過客觀題 `8/8`（C1 與 C4）；在 C4 抽樣盲測（seed 42、temp `1.0`、top-p `0.95`、top-k `40`、2,048-token cap）中，Stock 完成 `3/6`、1-step AX EAGLE3 完成 `4/6`，三位審查者在可比較回答中未發現重大事實錯誤。

---

### 二、估算（Estimates）

1. **TP2 10GbE 集體通訊總開銷估算**：
   - 依 [probe_thor_allreduce.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_thor_allreduce.py#L35-L37)，MiniMax 每層包含 1 次 `qk_stats` all-reduce（`2` FP32 = `8 bytes/row`）與 2 次 `hidden` all-reduce（attention 與 MoE 輸出各 1 次，`3,072` BF16 = `6,144 bytes = 6 KiB/row`）。
   - 以 62 層計算，每個 decode step 需執行 **186 次 NCCL all-reduce**（62 次 8 B/token + 124 次 6 KiB/token）。若實際單次 socket all-reduce 的關鍵路徑延遲為 $L_{\text{ar}}$，單步純通訊時間估算為 $186 \times L_{\text{ar}}$（例如每 `100 µs` 即對應約 `18.6 ms/step`）。TP2 能否勝過 PP2，取決於這筆通訊延遲是否明顯小於「每卡計算量減半 + 消除 PP bubble」所省下的時間。
2. **C4 EAGLE3 MoE 淨成本估算**：
   - 在 batch size 2 時，1-step EAGLE3 將 rank-0 grouped MoE GEMM event sum 從 `15.13 ms` 推升至 `26.68 ms`（`+11.55 ms`，約 `1.76×`），而整體典型推進僅 `1.5–1.8` tokens/step（低於 verify 寬度 2），導致單位輸出 token 的 MoE 成本與步延遲在 C2/C4 皆高於 native decode。

---

### 三、假設（Hypotheses）

1. **MoE 頻寬瓶頸假設**：256-expert（`top_k=8`）NVFP4 MoE 在小 batch（`1–4`）下受限於權重讀取頻寬與多專家零散 GEMM 排程；EAGLE3 將 verify token 數倍增後幾乎線性放大活躍專家數與權重讀取量，是 C4 吞吐量落後的主因。
2. **TP2 拓撲可行性假設**：若 10GbE QSFP 上小封包（8 B 與 6 KiB/token）的 NCCL socket 延遲夠低，TP2 可將單卡 MoE 權重讀取減半並消除 PP2 bubble；反之若 186 次/步的 socket 往返成為瓶頸，則 PP2 仍為較佳拓撲。
3. **C1/C4 接受率未知假設**：目前尚未量測 C4 相對 C1 的實際 `accepted / proposed` 比率，C4 落後究竟是「純粹來自 MoE verify 成本放大」，還是「同時伴隨多併發下接受率下降」，仍屬待驗證假設。

---

### 四、探針中的量測缺陷（Measurement Flaws）

1. **主要缺陷 — [probe_thor_allreduce.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_thor_allreduce.py#L46-L67) 的背對背 CUDA Graph 攤銷與缺乏步間隔離**：
   - 該探針在同一個 CUDA graph 內對**同一張量 `value`** 連續執行 `graph_ops=16` 次 `dist.all_reduce(value)`，再將總時間除以 `16` 作為 `gpu_us_per_call`。
   - 這種作法將 CUDA graph launch 開銷與 NCCL proxy/socket 的啟動與管線成本攤銷在 16 次連續通訊上，且 60 次 `samples` 之間沒有穿插 compute kernel 或 `dist.barrier()`（barrier 僅在每個 size 測完後的第 74 行）。在真實 62 層推論中，每次 all-reduce 之間夾雜 attention/MoE 計算與同步，無法獲得 16 次背對背通訊的管線攤銷，因此探針測得的 `gpu_us_per_call` **可能低估真實推論中每次 all-reduce 的關鍵路徑延遲**。
2. **補充觀察 — [probe_minimax_nvfp4_moe.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_minimax_nvfp4_moe.py#L184-L213) 的單層 L2 Cache 駐留偏差與合成路由**：
   - 探針在一個 CUDA graph 內連續重播單一層（`layer_id=1`）的 `bank=16` 個 batch 共 `replays=16` 次（256 次連續呼叫同一層）。在小 batch（`rows=1–4`）下，活躍專家的權重容易駐留在 L2 cache 中；但在真實 62 層推論中，兩次執行同一層之間會流過其餘 61 層權重而驅逐 L2。此外，`bench_inputs()` 使用 `torch.randn` 合成激活（且 `rows=1` 時 `paired` 因 `rows // 2 == 0` 實際退化為 `independent`），無法反映真實模型的路由熱點偏態。

---

### 五、依賴集體通訊結果的引擎改動建議

在決定任何路由切換之前，應先補齊兩項基準觀測：
- **取得 TP2 10GbE 預檢實測**（解讀時需對上述 16-op 攤銷保留單次往返餘裕）。
- **在現有 PP2 EAGLE3 上分別量測 C1 與 C4 的 `accepted / proposed` tokens**，確認各併發度的真實接受率與收益邊界。

後續最具資訊量的引擎改動應依 TP2 預檢結果分流（**PP2 與 TP2 分開比較，維持 BF16 KV 與 native target 確認，不刻意弱化現有基線**）：

1. **情境 A：若 TP2 10GbE 集體通訊延遲夠低（具拓撲可行性）**
   - **先跑未修改的 Stock SGLang TP2 control**（啟用相同 decode CUDA graphs 1/2/4 與 10GbE socket 設定），完整記錄吞吐量、TTFT、exact socket path、trace/graph 證據與客觀/盲測品質。
   - **最具資訊量的 AX 改動**：在確立 Stock TP2 基線後，將 **AX 的非權重擾動融合/邊界優化（如已驗證位元等價的 `AX_MINIMAX_QKNORM`）導入 TP2 對照**。在 TP2 下每卡 MoE 計算減半且無 PP bubble，attention/norm 與通訊邊界佔比上升，這能直接驗證 AX 融合在 TP2 下的實際淨增益；這比繼續在 PP2 上微調 EAGLE3 更具資訊量。

2. **情境 B：若 TP2 10GbE 集體通訊延遲過高（TP2 不可行，維持 PP2 為主）**
   - 不再重複微調 PP socket 參數、draft 寬度或層數切分（已測證無法解決 C4 的 MoE verify 成本）。
   - **最具資訊量的 AX 改動（無權重擾動）**：
     1. 依據實測的 **C1 vs C4 `accepted / proposed` 數據**，實作**以排程 batch size / 併發為條件的自適應 EAGLE3 切換**（例如僅在 `batch=1` 啟用 1-step EAGLE3 保留 C1 的 `+8.4%` 優勢，在 `batch>=2` 退回 native 1-token decode 以避免 `26.68 ms` vs `15.13 ms` 的 MoE verify 膨脹）。
     2. 針對小 batch grouped NVFP4 MoE 的**無權重擾動頻寬優化**：檢查並優化執行期 token-to-expert 分派與記憶體合併存取/排程，降低 HBM 讀寫開銷，而非改變權重數值。
   - **若後續評估變更權重格式以降低頻寬**：必須明確將其視為**非等價改動**，公開揭露權重格式變更，並重新執行完整的客觀題與盲測開放式品質驗證，不可直接套用原 NVFP4 品質結論。
