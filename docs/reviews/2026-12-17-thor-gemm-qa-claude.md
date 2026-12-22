**結論：** 兩台主機都可以跑「只看吞吐量」的 autotune 測試，但只能作為和 parity、deterministic 分開的獨立 lane。Thor-02 先做；Thor-01 要先確認兩件事才做。以下依據原始碼與報告，沒有實際執行任何東西。

**建議**
- **Thor-02（Tendem，SGLang 1.0.0）：贊成先做。** 這台的主要 GPU 開銷是 dense CUTLASS FP4。目前的啟動器會各自重現自己的輸出，跨重啟 216/216 相同（REPORT:1090），所以可以拿來當乾淨的基準。
- **Thor-01（Qwen4，0.5.24.dev1）：有條件贊成。** 先確認這個版本確實有 autotuner，也認得 `SGLANG_FLASHINFER_AUTOTUNE_CACHE`，否則不做。只能用保留內建 warmup 的 `ax-tune` 路徑（`run_qwen4_5090.sh:113`）。加上 `--skip-server-warmup` 時，107 次啟動中有 29 次漏掉 `/freeze_gc`（REPORT:74-79），這類結果無效。

**三個 lane 要固定的條件**

三個 lane 是：A＝現行停用 autotune、B＝空快取冷啟動、C＝沿用 B 的快取。順序排成 A B C C B A，每次都冷啟動，全部在同一台主機上比較。

除了 `--disable-flashinfer-autotune` 以外，以下全部固定：映像檔、plugin commit、FlashInfer 0.7.4、120 W 功耗上限、slot 數、`--cuda-graph-max-bs-decode`、chunk 512、16 個 draft 位置／32 個驗證節點、`AX_*` 環境變數，以及 72 個新 prompt 的 C1/C2/C4/C8 兩種順序。調參耗時另外記錄，不算進吞吐量。

**三個風險與最小檢查**
1. **Dummy forward 越界或卡住。** autotune 的 `_dummy_run` 會用 max_running_requests 列、完整 draft 數做驗證，目前只靠 `ax_state_cap.py:65-83` 的 -1 遮罩擋住越界。以前也發生過 draft 在 autotune 時卡住（`docs/reviews/2026-11-14-baseline-qa-brief.md:23`）。
   - 檢查：在有上限的時間內到達 `/ready`；log 裡沒有 "exceeds the capped SSM cache"，也沒有 illegal address。
2. **戰術選擇隨列數改變。** 依 `defaults.py:65-67`，開 autotune 時 C8 只有 8/10 與 C1 相同。
   - 檢查：B 與 C 都要跨重啟重現自己 100% 的 token；88 題 1,536-token 測試的分數不能低於 84/84，限長命中數也不能變多。
3. **設定靜默無效或快取失配。** 1.0.0 開 deterministic 時會略過 tuning。另外 `bench_thor_v1_refresh.py:79-83` 的 `expected` 沒有核對 autotune 旗標，回執抓不到這種漂移。
   - 檢查：`/server_info` 裡的旗標值、log 確實有 tuning 紀錄、快取檔的 hash，以及快取涵蓋的 shape 是否與本次 slot、寬度相符。

**什麼結果值得新增明確選項**

兩組啟動順序中，C4 與 C8 的增益都要大於 A 對 A 的重啟差異的兩倍（同機約 1%），而且 C 與 B 的差在雜訊範圍內、p95 TTFT 沒有變差。符合的話，就在啟動器新增一個 opt-in 的 `throughput-tuned` profile。`PARITY_DISABLED` 和 deterministic profile 都維持停用，不受影響。

**無效的量測**
- 開 deterministic 又開 autotune（實際上沒有 tuning）。
- 快取來自不同的 slot 數、節點政策、FlashInfer 版本或主機。
- 吞吐量計入調參時間。
- 跨主機比較。
- 少於 72 個 prompt。

**停止條件**
- 任何一次啟動逾時、卡住或越界。
- 任一 lane 無法跨重啟重現自己的輸出。
- 跑完兩組啟動順序後，所有 client 數的增益都在雜訊範圍內。
- 數值分數下降。

出現任一情況就停止，維持現有的停用設定。
