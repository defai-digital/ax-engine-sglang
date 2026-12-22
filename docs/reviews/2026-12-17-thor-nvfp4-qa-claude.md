# Thor Qwen4／Tendem 熱路徑唯讀 QA（基於 ccc5db3 的工作副本）

我只讀了檔案和 diff，沒有執行任何測試，所以下面沒有任何一項可以算作「測試通過」。

## 發現（依嚴重度排序）

**1. 中：SM110 的 CUTLASS 預設條件太窄，沒命中時會退回已知會崩潰的路徑**
- **位置**：`defaults.py`，`plan()` 的 Qwen4 早期分支，約 L864–871。
- **觸發**：在 SM110 上跑 Qwen4 DFLASH，但 drafter 的 `config.json` 讀不到（例如沒有快取在本機的 hub id，這時 `drafter=None`），或用的是非 dflash2 的 DFlash drafter。
- **預期失敗**：這個分支最後會 `return result`，所以 L913 那條通用的 SM11x CUTLASS 規則不會執行。MoE 會回到 `auto`，也就是 TRT-LLM。根據 `results/qwen4_thor_stable_hc/REPORT.md`，這條路徑會在 graph warmup 時因為缺少 `g1_scale_c` 而失敗。這個缺陷在 target 端，跟 drafter 是哪一種無關，但新增的 `test_defaults` 反而把「drafter=None 時不覆寫」寫成了預期行為。
- **修正**：拿掉 `drafter_kind(drafter) == "dflash2"` 這個條件，或至少讓 `None` 也套用 CUTLASS；測試對應改成「drafter=None 在 (11,0) 上選 CUTLASS」。
- **這是最高風險的 fallback**：只要條件沒命中，結果就是啟動崩潰，而不是退回較慢但可用的路徑。

**2. 中：refresh 基準量的不是出貨預設**
- **位置**：`bench_thor_v1_refresh.py` 的 `lane_command`，`AX_BTREE_NODES_BY_BATCH="2:16"`。
- **問題**：這會讓 2–4 個請求的回合強制用 16 個節點，但 SM110 預設在 4 slots 用 32 節點。因此 AX lane 量到的不是實際出貨的設定。
- **為什麼要分開看**：兩種節點數的輸出只有 1/24 相同，可見 175.6 對 154.6 是兩種策略的比較，不是保留輸出不變的優化。
- **修正**：把這個 lane 標成「policy」，或移除覆寫；並把 runtime stats 的 `btree_nodes` 計數寫進 receipt，用來證明各 lane 實際跑的節點數。

**3. 低（假設）：B1 不再有自動恢復，`retrieve_index` 改為快取**
- **位置**：`ax_lattice.py` 的 `LatticeBuilder.__call__` 和 `ax_btree.LatticeBuffers.check`。
- **行為改變**：B1 以前每輪從 sampler 第 0 列複製資料；現在 sampler 的 buffer 一旦被換掉，就直接丟 RuntimeError 讓 server 中止。
- **我追查過、認為安全的部分**：
  - `_store_lattice` 只有在 `shape[1:]` 改變，或 bs 大於 `candidate_out` 的列數時才會重新配置，我沒找到可以觸發的路徑；而且在 capture 期間它本來就拒絕配置。
  - draft 寫入和 tree graph replay 在同一條 current stream 上，順序正確。
  - tree 的輸出是 builder 自己擁有的 buffer，下一輪 draft 覆寫輸入不會影響它。
  - 單請求的 `round_nodes` 一定回傳 `config.tree_nodes`，所以 builder 的 n 和 verify 用的 n 一致。
  - `check_sampler` 還補上了一個舊漏洞：以前 sampler 被換掉時，會靜默讀到舊的 lattice。
- **剩下的假設**：如果 SGLang 在 verify 時原地修改 `retrieve_index`，快取的那份就會被汙染。B2–B4 已經依賴同一個前提（`ax_btree.py:265`）。
- **最小測試**：在 GPU 上跑一輪 verify，前後比對 `builder.retrieve_index.clone()` 是否相等。

**4. 低（假設）：SM110 開了整條 QSA shortcut，但沒有 SM110 的 oracle**
- **位置**：`qsa_short_context.forward_cuda`。
- **已確認沒問題的部分**：
  - `paged_blocks` 在定義上等同原本的 `torch.where`；CUDA 測試涵蓋 counts −1..544、strided 輸入、int32/int64 和 graph replay。
  - C4 × 寬度 4 是 16 個 verify 列，在 ≤32 的範圍內。
- **風險**：放寬的是整個 capability 檢查，所以 prefill 的 `prefill_indices`，以及沒有 defer 的 paged expand，也一起在 SM110 啟用了。現有的同 forward oracle 只在 SM120 上做過（row_width 1,863）。
- **另一個盲點**：如果 graph padding 讓 `counts.shape != (row_count,)`，程式會靜默改走 `torch.where`。結果仍然正確，但 kernel 的加速可能根本沒用上。
- **修正**：記錄一次實際走了哪條路徑；在 SM110 補上 same-forward oracle 和接近邊界的測試。

## 如何推翻「32 節點較快」的說法

在同一台機器上用 ABBA 順序跑至少 200 個 prompt，streaming 和 grouped 兩種模式都要跑。比較時看平均請求時間、每輪接受長度，以及各 bs 的單輪 verify 時間，同時核對 `btree_nodes` 計數。

grouped 模式（每輪都是 bs=4）已經是 134.2 對 134.5，幾乎沒差。如果 streaming 的差距在交換順序或換主機後消失，或者完全能用各 bs 回合數的分布不同來解釋，這個說法就不成立。

## 出貨建議

| 變更 | 建議 |
|---|---|
| SM110 MoE 預設 | **Hold**：先修正第 1 點的條件和測試，再出貨 |
| 有界 QSA port | 只以 opt-in 出貨（`AX_QSA_SHORT_CONTEXT` 預設關閉）；在 SM110 oracle 完成前，**不要改成預設開啟** |
| DFlash2 tree 的 graph buffer 重用（B1/B2–B4） | **Ship**，前提是 CPU 和 GPU 測試在目標機器上實際跑過並通過 |
