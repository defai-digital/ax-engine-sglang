我先依閱讀順序讀取檔案。這是唯讀設計評審，我不會編輯、執行測試或呼叫其他評審。
## 結論

**1. Rust 主機端擴充：目前不值得。** 外掛是純 Python＋Triton，無編譯擴充（`ax-engine-sglang/pyproject.toml:1-13`）；維護邊界明文禁止兩 repo 互相匯入，Rust 只在另一專案承擔 accepted-prefix／token-cut 純規則（`docs/decisions/2026-11-17-maintenance-boundaries.md:5-8,21-23,34-35`）。已量測的主機成本：自適應節點策略每輪約 0.4 ms／115 ms（`ax_chain.py:217-220`）；B200 在 SGLang 0.5.23 的 22.1 ms→2.2 ms prefill 主機時間是 graph capture 消除 break，不是 CPU 變快（`results/b200_gdn_prefill_graph/REPORT.md:22-26`）；MiniMax Thor 的 99.5 ms 是 rank0 等另一 rank，加一個 PP slot 即降到 11.2 ms（`results/minimax_thor_speed/REPORT.md:274,285-287`）。

**2. CPU 組合語言：不值得。** 無 CPU 計算熱路徑；`ax_gdn_prefill_graph.py:72-88` 只是小整數陣列的 numpy。

**3. GPU inline PTX：保留為局部工具，不擴大。** 已有 `ax_norm_fp4.py:31-49`，但該 kernel 改變 18/24 單客戶端輸出、C8 code 請求時間 0.264→0.271 s，故維持 opt-in（`results/b200_gdn_prefill_break/REPORT.md:112-117`）。

**4. 手寫 SASS：不值得。** fold tile 8/16/32 欄同為 0.179/1.661 ms（`results/rtx_pro_6000_plan_reuse/REPORT.md:91-97`）；Thor MoE 探針最佳僅 0.6%/0.4%，報告自述應減 bytes 而非搜 tile（`minimax_thor_speed/REPORT.md:435-451`）；且需同時涵蓋 SM100/110/120（`defaults.py:524,724-788`）。

## 最有說服力的反例

純 Triton 的 `AX_GDN_VERIFY_CONV` 把單次 launch 11.9→5.0 µs 且 bitwise 相同（`ax_gdn_verify_conv.py:12-21`），端到端只有 C8 1.0/0.1/2.7%，C1 反而慢 0.4–0.6%（`b200_gdn_prefill_break/REPORT.md:98-103`）。反向反例：W8A16 減少權重 bytes 得 +17~+26%，但容量受控重測 C4 只剩 +4.6%（`minimax_thor_speed/REPORT.md:646-650,735-744`）。

## 優先兩處

1. `fc1_branch64.py:41-48`：批次樹（2..K 請求）每輪一次阻塞 readback；單請求路徑已用 `ax_fast.py:45-60` 的 GPU mask 避免。輪內讀取的代價實測為 Thor 上 3.6–4.2%，但那是 `ax_chain.record_nodes` 的 token sums（`thor_batched_trees/REPORT.md:496-498`），**這一處的代價本身尚未量測**。
2. `ax_gdn_prefill_graph.py`：在 SGLang 1.0.0 已失效，最新 B200 數據是在 `AX_GDN_PREFILL_GRAPH=0` 下量的（`b200_sglang_v1_speed/REPORT.md:10-14`）。

## 可改變判斷的實驗

- **A**：移植後在 1.0.0 B200 配對交替啟動、每臂 n≥4，量 TTFT 與平均請求時間（單機不足以定預設，見 `b200_gdn_prefill_graph/REPORT.md:101-102`）。
- **B**：關 sampling 的單請求輪次剖析（該 profiler 自身約吃 10% 吞吐，:30-31），分離 Python dispatch 與 GPU 等待；純 dispatch >5% 才重估 Rust。
- **C 正確性**：`ax_fast.py:105-113` 的 `AX_CHECK=1`；批次路徑需對照 `ax_btree.tree_mask_reference`；commit corpus 對等檢查（`maintenance-boundaries:30-42`）；24/24 單客戶端 greedy 輸出。

## 已量測 vs 假設

已量測：以上所有數字。假設：1.0.0 上的 prefill 主機時間、整輪 Python 開銷、批次樹 readback 的實際代價。per-kernel 時間是加總而非 wall time（`b200_gdn_prefill_break:17-21`、`minimax_thor_speed:386-403`），不可當成可加速比例。

（唯讀完成：未編輯、未執行測試、未呼叫 panel 或子代理。）
