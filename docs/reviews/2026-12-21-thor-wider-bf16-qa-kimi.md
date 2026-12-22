**結論：Go，但僅限受控試驗。** 寬輸出確認掃掠 25/25 加速，中位 8.09%；但僅抽測 4/8/16/32/64 列、使用合成輸入與 CUDA events，最差僅 0.84%。例如 32×8192×2048 的確認中位數為 149.152→141.664 µs，約 5%，不能直接換算 HTTP 收益。Tendem 已證明 stream overlap 可吞掉 kernel 收益（`results/thor_nvfp4_hotpath/REPORT.md:3626`、`docs/reports/data/2026-12-17-thor-nvfp4/thor-matmul.json:1377`）。

**風險**
- BM/BN 改用 `mma.sync`，相同 K 累積順序仍不保證位元等價；新增五形狀沒有既有 seed-43/live 覆蓋，且 N=12352 有 64-column tail。
- 兩版共用旗標，而 `_choose_config()` 日誌只印 `qwen4_tiles`，有 A/B 裝錯版風險（`ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py:39`）。
- 16×128／32×128 分別使用 78／96 registers、38,912／43,008 B shared memory，會限制並存 CTA；N=2560 僅 20 個 N-blocks，20-SM wave tail、高並發及跨 stream 工作可能使大 tile 得不償失。超過 32 列若繼續用 BM=32，還會增加 M-tiles 與權重讀取。

**最小測試與推廣門**
- `qwen4_tiles()` 僅對五個指定 N、K=2048、1–32 列回傳新規則；M≥33 整個 launch 回退原核，不得裁批。保留 `_choose_config()` 的 bias、dtype、layout、alignment 防線及既有 33–64 列規則（`ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py:22`）。以 wheel/commit 加規則雜湊區分版本。
- 擴充 `check_shape()`、`check_transitions()`：五形狀逐列 1–33，涵蓋 16/17/32/33、live prefixes、padding、non-finite/cancellation、eager/capture/replay 與所有 fallback；更新 `TileTests` 邊界負例（`ax-engine-sglang/tests/gpu_thor_bf16.py:82`、`ax-engine-sglang/tests/test_thor_bf16.py:175`）。
- 同機比較目前 opt-in 與候選版，沿用每 width/slot 四個平衡配對啟動，覆盖 fixed/refill/streaming 及橫跨 32/33 的混合請求，並量 graph exposed time/start intervals。僅在回覆與 verification counts 全等、零 retraction、每個宣稱負載 4/4 配對吞吐勝出且 p95 TTFT 無超出控制組變異的回退時推廣；公開預設仍關閉。
