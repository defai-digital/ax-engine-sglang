# Rust 與組合語言用於 AX Engine for SGLang 的評審

**結論：** 四個選項目前都不該列為主要投資。已量測到的收益來自四類做法：移除阻塞讀回、把工作擷取進 CUDA graph、做 kernel 融合、減少權重位元組。這些都能在現有的 Python、Triton 或 CUDA C++ 架構內完成。

## 逐項判斷

| 選項 | 價值 | 依據 |
|---|---|---|
| Rust 主機端擴充 | 低 | 外掛是純 Python 掛鉤，打包成 py3-none-any wheel，且固定依賴 `sglang==1.0.0`（`pyproject.toml:13,28-29`）。已量測的每輪 CPU 計算很小：Thor 每輪 token 計數約 0.4 ms，一輪 115 ms（`ax_chain.py:217-218`）。主機成本主要來自 torch 的 kernel 啟動與同步，Rust 減少不了這兩項。此外，邊界決策規定 Rust 核心留在 AX Engine，兩個儲存庫互不匯入（`maintenance-boundaries.md:5-8,33-35`）。 |
| CPU 組合語言 | 無 | 沒有 CPU 數值熱點。numpy 建表每個 prefill 只做一次（`ax_gdn_prefill_graph.py:72-88`）。 |
| GPU inline PTX | 已在使用，增量低 | `ax_norm_fp4.py:31-49` 已透過 Triton 的 `inline_asm` 使用 `cvt.e2m1x2` 和 `rcp.approx`。收益來自融合而非 PTX 本身。它改變了 24 個輸出中的 18 個；八用戶時 code 的請求時間從 0.264 s 增至 0.271 s，因此維持選用（`b200_gdn_prefill_break`「AX_NORM_FP4 stays opt-in」段落）。 |
| 手寫 SASS | 無 | 無法在 SM100、SM110、SM120 之間攜帶。Thor MoE 估算約 218–245 GB/s，峰值 273 GB/s；調整 tactic 最多只快 0.4–0.6%。反之，減少位元組的 W8A16 讓 C1/C2/C4 分別提升 +25.7/+17.0/+23.2%（`minimax_thor_speed`）。RTX 的 fold 使用原生 32 欄 tile 已是最快。 |

## 最有說服力的反例

B200（SGLang 0.5.23）的 prefill 確實受主機限制：eager breaks 佔 22.1 ms 主機時間，GPU 工作約 10 ms（`b200_gdn_prefill_graph`「Where the eight-client prefill step went」段落）。

但它是靠 CUDA graph 解決的，主機時間降到 2.2 ms。之後刻意把 FlashInfer 移出 graph，主機時間從 2.8 ms 增到 4.8 ms，請求時間反而縮短 5–6%。另外 RTX 的 plan reuse 減少了主機端規劃，C8 吞吐量卻下降 1.45%。這兩點顯示 GPU 端的工作比主機時間更關鍵。

## 優先處理的位置

1. **`fc1_branch64.py:41-47`**：每個 btree 輪都執行阻塞的 `prefix.to('cpu')`，而 SM110 與 SM120 預設開啟 AX_BTREE。
   - Thor 上類似的每輪讀取曾使一輪拉長 3.6–4.2%（已量測，但不是這一行）。這一行本身的成本仍是假設。
   - Triton 路徑透過 GPU 端的 indptr 讀取遮罩（`ax_fast.py:13-15`），而 `ax_btree.tree_mask` 已接受主機端上界（`ax_btree.py:168-190`）。因此可以試改用 `nxt_kv_lens_cpu` 上界。FlashInfer 路徑仍需要精確的主機端偏移。
2. **`ax_gdn_prefill_graph.py:142`**：仍呼叫 SGLang 1.0.0 已移除的 `mamba2_layer_cache`，而 `defaults.py:780` 在 SM100 仍預設開啟這個功能。
   - v1 B200 報告記錄兩條 AX 路線都因此啟動失敗，量測時是手動關閉此功能。
   - 應先移植這段擷取。至於 GDN verify+fold 每個 token 98 µs、vLLM 82 µs（0.5.23 的排他時間），適合用 CUDA C++ 或 CuTe 融合處理，而不是手寫 SASS。

## 可改變判斷的實驗與正確性檢查

- **上界實驗：** 在 HEAD 搭配 SGLang 1.0.0，於 C1、C4、C8 下用 Nsight 統計每輪的 D2H 與同步次數，以及 graph 重播之間的 GPU 排他空檔。再比較固定寬度／節點表與 adaptive 兩種設定。
  - 若差距小於 1%，Rust 的收益上限也就低於 1%。
  - 只有在空檔超過 5%，而且確實來自 Python 計算而非同步時，才值得重新評估 Rust。
- **btree 去同步 A/B：** Thor、Triton attention、`AX_BTREE=8`，測 C2/C4/C8。每臂至少 2 個 server，每個 workload 72 個 prompt，以平均請求時間判斷。
- **正確性：**
  - 驗證模式下每輪比對 GPU 遮罩與 `tree_mask_reference`，並斷言上界不小於前綴長度。
  - 一用戶 greedy 輸出 24/24 一致，另做 teacher-forced 檢查。
  - 融合後的 kernel 狀態與 SGLang 參考實作逐位元比對。
  - 若之後仍做 Rust 政策模組，以 `contracts/` 語料和 Python 版本做差分 fuzz。

**版本差異：** B200 的 GDN 數據屬於 0.5.23 與 FlashInfer 0.7.2；v1 的數據是在 prefill graph 關閉下量的；Thor 的數據多屬 0.6.x。這些比例都不能直接當成新版可加速的比例。

我沒有權限執行 `git log`，因此無法確認 HEAD 之後是否另有修正 `mamba2_layer_cache` 的提交。
