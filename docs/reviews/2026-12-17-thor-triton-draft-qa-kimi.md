**結論：暫緩啟用 Triton＋詞表子集。** Guard 限定精確 runtime/backend、寬度、單一 `{"full": 2047}` window、共享 buffer 與不支援配置退回完整詞表，設計方向正確，但有兩個已證實的程式缺陷。FlashInfer plan identity、獨立 graph pool、失敗還原及舊 GDN replay 分支在靜態上維持原路徑。Launcher 將 draft attention 與 vocabulary subset 分開控制，A/B 雙頭固定同一 backend、清除繼承環境且不改 target attention，控制設計合理。

1. **缺少 `_verify_mask` 會永久停用子集。**
   觸發：實際 draft worker 沒有此屬性；`getattr(..., True) is not None` 因而成立。後果：`_triton_buffers` 回傳 `None`，只保留完整詞表圖，得不到子集收益。位置：`ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py:138`。測試：`test_dflash_draft_vocab.py:197` 人工設定 `_verify_mask = None`，掩蓋問題；應省略屬性並驗證子集圖仍被捕獲。

2. **Buffer identity 檢查拒絕正常的共享-storage views。**
   觸發：runtime 每次 capture 建立新 ForwardMetadata，並為 main/window indices 與 window offsets 建立 views；`ax_dflash_draft_vocab.py:153-157` 卻要求 `view is owner`。後果：即使 storage 完全相同，也會退回完整詞表，或在 subset capture 後報 buffer 改變。測試：`test_dflash_draft_vocab.py:209-218` 應讓三個欄位使用不同 Python view 物件、共享同一 storage，覆蓋跨尺寸 capture 與 replay key；guard 應比較位址、形狀、stride、dtype、device，而非物件 identity。

**開放硬體條件與發佈門：** 修正後仍須實機覆蓋各尺寸、寬度及 full↔subset 切換、排除 ID、sampling/grammar fallback。以同 backend ABBA 重啟量測 C1/C2/C4 throughput，要求穩定收益且無 C4 退化；token-ID、接受率差異單獨列審，FlashInfer↔Triton 差異不得混入子集收益。目前 C4 差異與重複性漂移不足以主張 output parity。
