以下根據 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md)、[ax_minimax_pp_eagle3.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py) 與 [2026-12-10-minimax-pp-eagle3-qa-brief.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/reviews/2026-12-10-minimax-pp-eagle3-qa-brief.md) 進行唯讀分析，並明確區分**實測證據**與**假說**。

---

### 1. 觀察到的效能損失解讀

#### 實測證據
- **吞吐與延遲對比**（[REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L47-L54)）：
  - **Stock SGLang（decode graphs + CUTLASS + 原生 PP overlap）**：第一次啟動 C1 為 `17.46` tok/s（TTFT `420 ms`）、C4 為 `42.72` tok/s（TTFT `675 ms`）；第二次啟動 C1 為 `17.32` tok/s、C4 為 `39.98` tok/s（單次 C4 pass 介於 `37.68–42.57` tok/s）。
  - **AX PP2 EAGLE3（3 步草稿、width 4、200K 字表）**：C1 為 `17.42` tok/s（TTFT `447 ms`，與 stock 基本打平）、C4 為 `25.66` tok/s（TTFT `793 ms`，較 stock 第一次低 `39.9%`，較第二次低 `35.8%`）。
- **驗證推進與執行狀態**（[REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L137-L176)）：
  - 雙 rank 皆成功擷取 batch size `1, 2, 4` 的 target verify CUDA graph，tail 亦擷取了 draft-decode 與 draft-extend graph，且線上 decode 確實執行 graph replay。
  - 在 `4`-token target verify 寬度下，原生驗證器平均每次前進 **`2.0–2.6` tokens**；C1 與 C4 皆完成 `8/8` 正確解答。
  - 200K 草稿模型包含 BF16 `3,072×9,216` 輸入投影與 **`200,064×3,072` LM head**。

#### 損失解讀（推論與假說）
C1 取得 `2.0–2.6` tokens/step 的推進卻僅與 stock 打平，代表 **「1 次 4-token verify + 3 步 200K 草稿」的單輪週期耗時約為 stock 單 token decode 的 `2.0–2.6` 倍**。到了 C4（`B=4`）週期加速比未能跟上，可能來自三個尚未拆分的來源（**假說**）：
1. **Draft 端隨 batch 放大的固定開銷（假說 A）**：3 步序列式草稿 forward、3 次 `200,064×3,072` BF16 LM head 投影／採樣與 draft-extend，在 `B=1` 時尚可被隱藏或佔比較小，但在 `B=4` 時線性放大並拉長 tail 停等時間。
2. **Target verify 計算量飽和（假說 B）**：`B=4, width=4` 單次驗證需通過 62 層 NVFP4 MoE 處理 `16` 個 tokens（stock 僅 `4` 個）。Thor 在 `B=1`（`4` vs `1` tokens）可能處於記憶體頻寬受限或計算未飽和區間，但在 `B=4`（`16` vs `4` tokens）時進入計算／MoE 路由飽和區，使 verify 成本增幅接近 `4×`，超過 `2.0–2.6×` 的接受收益。
3. **PP2 氣泡與 10GbE 傳輸（假說 C）**：每次 verify 需經 10GbE QSFP 傳輸 `4×` tokens 的 `hidden_states`、`residual` 與 `dspark_hidden_states`（來自 rank 0 的早期層特徵，見 [ax_minimax_pp_eagle3.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L60-L104)），且當 tail 執行 3 步草稿時 rank 0 處於等待狀態，可能破壞原本在 stock C4 帶來 `+8.2%` 收益的 `SGLANG_PP_COMM_OVERLAP` 效益。

> 已排程的 **1-step 32K 草稿**（`speculative_num_steps=1`、`speculative_num_draft_tokens=2`、`draft_vocab_size=32000`）已直接對應並消除 **假說 A**（無序列內層 draft forward、LM head 縮小 `6.25×`），同時將 verify 寬度降至最小非平凡寬度（**width 2**）。

---

### 2. 最具資訊量的下一個對照實驗與原因

#### 改寫程式碼前：先用現有日誌／剖析工具定位瓶頸
在考慮微批次打包（microbatch packing）或精確 decode PP 傳輸（exact decode PP transport）等改碼前，應先對已排程的 1-step 32K 執行進行以下無需改碼的量測：
1. **現有 SGLang 日誌**：
   - 記錄 C1 與 C4 各自的**平均接受長度（verified advance / step）**（確認從 width 4 降至 width 2 後是否仍維持接近 `1.5–1.9`）。
   - 確認雙 rank 的 target-verify 與 draft-decode/extend 皆無 eager fallback。
2. **單次短 C4 pass 的 Nsight Systems（`nsys profile`）或 PyTorch profiler 追蹤**（對比 Stock C4 與 1-step 32K C4）：
   - 拆解單一驗證週期內三個區塊的時間佔比：**Target verify（rank 0 + rank 1）**、**Tail draft forward/extend（rank 0 閒置氣泡）**、以及 **NCCL `send/recv` 等待時間**（含 `dspark_hidden_states`）。

#### 條件式推薦：下一個小型硬體對照實驗
依「1-step 32K 的 C1 與 C4 是否跨過 Stock 控制組（C1 > `17.46`、C4 > `42.72` tok/s）」決定下一步（兩者皆無需修改程式碼，[ax_minimax_pp_eagle3.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L38-L53) 已原生支援 `steps in (1, 2, 3)` 與 `32000` 字表，且雙 rank 已擷取 `B=1, 2, 4` 的 CUDA graph）：

- **情況一：若 1-step 32K 在 C1 與 C4 皆跨過 Stock（證明瓶頸確實在 200K 字表與 3 步草稿）**
  - **推薦實驗**：在相同硬體與 workload 下執行 **2-step 32K（width 3）** 對照。
  - **原因**：1-step 32K 已測完 width 2 的極限；用零改碼的 width 3 驗證「多 1 步 32K 草稿 + width 3 verify」的額外接受長度是否能進一步拉高 C4 淨吞吐。

- **情況二：若 1-step 32K 在 C1 打平／跨過 Stock，但 C4 仍輸給 Stock（或雙雙落後）**
  - **推薦實驗**：在相同 Thor 雙機上執行 **C2（`CONCURRENCY=2`）配對對照（Stock vs 1-step 32K）並同步擷取 `nsys` 時間軸**，必要時搭配關閉／開啟 `SGLANG_PP_COMM_OVERLAP` 觀察差異。
  - **原因**：
    - `width 2` 已是最小投機寬度，無須再測更窄寬度；且 [ax_minimax_pp_eagle3.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L36) 目前明確禁止 `enable_two_batch_overlap` / `enable_single_batch_overlap`，不應在未見證據前就動手改寫 microbatch packing 或 PP 傳輸。
    - 加入 **C2（`B=2`）** 可精準找出 EAGLE3 跨過損益平衡點的 batch 轉折處：
      - 若 C2 就已落後 Stock，代表即使在 `4` tokens verify 下，`B=2` 的 verify 成本或 PP 氣泡已超過 width 2 的接受收益。
      - 若 C2 打平／贏過 Stock、僅 C4 崩跌，則證實是 **`B=4, width=2`（`8` tokens）的計算飽和或 C4 PP overlap 失效**，屆時才依 `nsys` 證據決定要改 microbatch packing（若氣泡／排程主導）或精確 decode PP 傳輸（僅當 NCCL `dspark_hidden_states`／proxy 傳輸延遲主導）。

---

### 3. 該實驗的成功／失敗判據

- **基本門檻（兩情況共通）**：
  - 雙 rank 維持 `B=1, 2, 4` graph replay（無 eager fallback）、無跨機驗證錯誤，且客觀題維持 `8/8` 正確完整回答（不放寬驗證或近似 target）。
- **情況一（2-step 32K, width 3）的判據**：
  - **成功**：C1 與 C4 雙雙高於 Stock 基準（`> 17.46` 與 `> 42.72` tok/s）**且**優於 1-step 32K 的實測吞吐，代表 32K 草稿的 2 步投機具正淨收益。
  - **失敗**：C4 較 1-step 32K 退步或跌破 Stock 控制組（`< 39.98–42.72` tok/s），代表在 Thor PP2 上應鎖定 **1-step 32K（width 2）** 為上限，不再增加草稿步數。
- **情況二（C2 配對對照 + `nsys` 剖析）的判據**：
  - **指向「無解於現有單步架構／應停在 C1」的失敗訊號**：C1/C2/C4 在 1-step 32K 的平均接受長度過低（實測接近 `1.0–1.3`），或 `nsys` 顯示 target verify（`8` tokens vs `4` tokens）本身時間增幅即超過接受長度比例（與 PP／草稿無關），此時微批次打包與 PP 傳輸最佳化皆無法扭轉 C4。
  - **指向「值得進入特定改碼」的成功定位訊號**：
    - 若 `nsys` 顯示 C4 的主要損耗來自 **rank 0 等待 tail draft 或 PP 管線氣泡**（且 C2 尚可跟上 Stock），則證據指向 **microbatch packing**。
    - 若 `nsys` 顯示 **NCCL proxy 傳輸／序列化延遲**（含 `dspark_hidden_states`）在 C4 佔據顯著比例，則證據指向 **exact decode PP transport**。
