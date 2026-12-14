• 我先依指定順序核對啟動、量測與快取追蹤實作，再整理三項主要風險。

• 1. **實際未切換後端**：腳本預設 `--disable-radix-cache`（`bench_27b_nvfp4.py:80`），且清除外部 `SGLANG_*`（`:312`）。移除停用項；兩組同設 `SGLANG_RUST_BUILD_MODE=never`，只改 `python/rust`，逐次以日誌確認實際 TreeCore 類別。比較器要求 flags 全同（`compare_27b_runs.py:142`），只能白名單此前端差異。

  2. **冷熱快取與批次混淆**：暖機、`prompts * repeat` 會先填快取，串流探針又在計時後，「無共享」也會變熱。冷熱分測；無共享全用等長唯一輸入，共享組用 2048-token 共同前綴加唯一尾。固定樹節點，避免 Thor 隨 C8 改變節點；確認 extra_buffer、256 間隔及實際八槽，因 Mamba 狀態快取可能降低槽數（`README.md:832`）。

  3. **把候選樹或 TTFT 誤當命中**：首個 SSE 可含多 token，8-token TPOT 可能無法計算；fixed pass 也只記整批時間。現有欄位未保存命中量，須逐請求記錄 cached/matched-prefix tokens、實算 prefill tokens 與伺服器命中計數：冷無共享應近零，熱共享應符合 256 對齊預期；另以非計時診斷驗證 GDN checkpoint 還原。`spec_verify_ct`、`AX_LATTICE_TRACE` 屬 AX 候選樹，不是 SGLang radix 索引命中。

  **最小矩陣**：兩機各測 2 後端 × 8/128 token × 無/有共享 × C1/C8，共 16 格；獨立啟動 AB/BA，至少三輪配對，冷熱分列並報信賴區間。只有 Rust 在兩機共享前綴格一致改善 TTFT／完整延遲且超越重啟噪聲，其餘格吞吐、延遲、記憶體與錯誤率不退步，八槽不縮減，輸出差不高於 Python 自身重跑差，才建議改預設；僅命中增加不足以支持。
