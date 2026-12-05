# 熱路徑 QA：剩餘瓶頸與不穩定點（2026-12-05）

## 發現（依預期端到端收益排序）

1. **Qwen4 DFlash2 的預設值留下約 +21% 的 C8 收益沒拿到**　CONFIRMED
   - 位置：`defaults.py:733-740`。
   - 問題：預設寬度跟著 drafter 走，也就是 8。admission 預設只在寬度剛好等於 8 時套用。這條路徑在 cute-dsl 與 prefill-graph 提示之前就 return 了。
   - 數據：RTX PRO 6000 上，同樣是 Marlin、立即 admission、prefill graph，寬度 8 是 241.5 / 825.3，寬度 4 是 242.4 / 1,001.4（C1 / C8）。C1 沒有損失。5090 launcher 已經手動帶上這三個旗標。
   - 實驗：在 SM120 NVFP4 MoE 上預設寬度 4、`--min-free-slots-delay 1` 與 breakable prefill graph。
   - 量測：兩種啟動順序的 C1/C8 平均請求時間與 TTFT p95，寬度 4 對寬度 8。

2. **27B replay 只能用寬度 8 或 16**　限制 CONFIRMED，收益 SUSPECTED
   - 位置：`defaults.py:246`（REPLAY_WIDTHS）、`config.py:357-367`。
   - 問題：replay 現在是 SM100/110/120 的預設路線，但 chat 每輪只接受約 3.1 個 token，C16 一輪要驗證 128 列。寬度依批次調整（AX_CHAIN_WIDTH_BY_BATCH）不能用在 replay 上，MTP 路線也沒有寬度表。
   - 旁證：Qwen4 換寬度 4 在 C8 +21%；vLLM 五個提案的 lane 在 C8 +1.77%。
   - 實驗：先放寬 replay 寬度到 4 或 6（ring 容量夠），再跑 `1:8,6:6` 一類的表。
   - 量測：C8/C16 chat 的平均請求時間、每次驗證的 token 數、各 live batch 的 graph 覆蓋率。

3. **SM120 沒有吃到已實作的 batched-tree 節點表**　CONFIRMED
   - 位置：`defaults.py:939-942` 只在 SM110 Triton 路線呼叫 `_plan_btree_nodes`；`:571` 要求至少 5 個 slot。
   - 問題：功能已實作，但 4-slot 的 5090 永遠拿不到。
   - 數據：RTX PRO 6000 在 C4，16 節點是 +37.1 / 16.4 / 9.8%，32 節點是 +19.8 / 14.9 / 3.2%。C2 則是 32 節點較好。
   - 實驗：PRO 6000（8 slot）與 5090（4 slot）上跑 `AX_BTREE_NODES_BY_BATCH=2:32,4:16` 與 `adaptive`。
   - 量測：C2/C4/C8 平均請求時間，每格至少 200 個 prompt。

4. **GDN commit 與 drafting 序列執行**　CONFIRMED
   - 位置：`ax_gdn_chain_replay.py:71`，fold 在 commit hook 裡同步執行。
   - 數據：RTX replay trace 中 commit 佔 1.73 ms（C8）/ 2.82 ms（C16），draft 為 4.07 ms，round 間 GPU 閒置只有 0.15 ms。藏起來的理論上限約 6% / 9%。這比 vLLM 的 1.29% 更值得做。
   - 實驗：fold 放到第二條 stream，用 event 擋在下一次 target verify 前；要有獨立 graph pool 和 drain 路徑。
   - 量測：Nsight 看重疊情況，加兩種順序的 C8/C16 tok/s 與 p95。

5. **FP8 驗證 tactic 在 RTX PRO 6000 上值得預設開啟**　CONFIRMED
   - 數據：PRO 6000 兩種啟動順序 +2.61% / +1.95%，QKVZ projection −4.55%。
   - 注意：5090 的 +2.1–2.7% 幾乎等於每次驗證 token 數的變化（3.09→3.17），應該是輸出不同造成的，不是 kernel 變快。
   - 實驗：只在 PRO 6000 依 GPU、checkpoint、shape 鍵值預設開啟。
   - 量測：兩種順序的 tok/s，並確認每次驗證 token 數不變。

6. **admission 修正只套用在剛好 8 個 slot**　程式碼 CONFIRMED，收益 SUSPECTED
   - 位置：`defaults.py:357`。
   - 問題：16 個以上 slot 時，SGLang 仍要等 3–4 個 slot 空出來才收新 prefill。RTX C16 與 B200 32/64-client 的測試都走這條路。
   - 實驗：C16 / C64 跑 `--min-free-slots-delay 1` 對預設。
   - 量測：TTFT p90 與平均請求時間（8 slot 時的增益是 +5–11%）。

7. **Qwen4 SGLang AR 結果不可重現**　SUSPECTED 是 QSA top-k
   - 數據：vLLM MTP3 在 C1 重現 24/24，SGLang 連 fresh prefill 都會換 token。deterministic 模式剛好卡在 FlashInfer 的 graph-safe top-k 512。
   - 實驗：
     - 最便宜：AR probe 開 `AX_QSA_STABLE_TOPK=1`。
     - 其次：同一個 prefill 跑兩次，逐層 dump hidden state，找第一層出現 bit 差異的位置。
   - 量測：24 個 prompt 中 16-token 完全相同的數目。這也決定 Qwen4 的 A/B 噪音（C4 跨啟動漂移 2–4%，跟兩個引擎的差距一樣大）。

8. **量測不穩**　CONFIRMED（plugin 裡沒有 ready 前的暖機）
   - 問題：cute-dsl 第一次遇到 shape 會編譯，prefill graph 也在第一輪才建。C8 的 tok/s 取決於最後一個請求。
   - 實驗：/health 回應前，把每個 decode batch size × 寬度與每個 prefill bucket 都實際跑一遍；報表改以平均請求時間為主。
   - 量測：第一輪與第二輪 sweep 的差距、第一個 token 的最大值。

9. **verified profile 的 verify attention 開銷**　CONFIRMED（只影響 verified）
   - 位置：`ax_verify_attention.py:14-30,77`。
   - 問題：每個請求走一次 Python 迴圈，每輪 `bounds.tolist()` 同步，KV page 被複製 width 倍。
   - 實驗：換成 device kernel 產生 indptr 與 pages。
   - 量測：verified C8 tok/s（目前 489），且輸出位元相同。

## 已查核：完成或關閉

- **主機端規劃**：GPU 閒置 0.15 ms，約佔 0.5%；plan reuse、KV direct/graph 已完成。
- **draft vocab**：省下的時間不到一輪的 1%，還會降低接受率，關閉。
- **batched-tree 節點數依批次**：已實作，`docs/performance.md:640` 的「未實作」是過期描述。
- **H200 GEMM**：Marlin 調校已到頭，Humming 已是預設。
- **B200**：C8 已領先 vLLM；C1 由 tree 32 領先。
- **其他同步點**：`ax_dflash_activity`、adaptive policy 的 `tolist`、`ax_fast` CHECK 都是 opt-in，不在預設路徑上。
