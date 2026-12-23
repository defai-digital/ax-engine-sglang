先讀評審技能與指定檔案，全程唯讀、不跑測試、不讀其他評審。

技能要求評審前後核對工作樹狀態。接著讀外掛與上游對照檔，並看未提交的 `git diff`。

接著對照上游 1.0.1 的記憶體池、configurator、GDN backend，以及外掛的 commit 與掛鉤。

我接著核對 1.0.1 的 GDN 重播、預算與預填原始碼，並完成唯讀評審。

離線副本的 `v101/layers/` 只有 `sampler.py`，沒有 `gdn_backend.py` 與 fold 核心，第 1 題的 verify 寫入無法對上 1.0.1 原始碼。

## 問題

**1. B200 預設啟動不會打開 FlashInfer GDN 預填（會變慢）**  
`ax-engine-sglang/ax_engine_sglang/defaults.py:515-525`、`:1547`；`v101/arg_groups/memory_hook.py:147-154`；`v101/arg_groups/pipeline.py:273,308`。  
觸發：SM100、DFlash 或樹、未給 `--chunked-prefill-size`。記憶體步驟先把 B200 的 chunk 定成 16384，外掛只接受 1–8192；`declare_resolution` 也不改 raw 欄位，`plan()` 若仍讀到 `None` 同樣放棄。  
現象：預填留在 Triton，啟動不報錯。測試把 16384 列為不啟用。  
修正：用已解析的 chunk 判斷，或在預設 chunk 超過 8192 時改宣告較小的 chunk。  
驗證：B200 預設啟動日誌應出現 `linear_attn_prefill_backend=flashinfer`。  
已在原始碼證實（閘門與 B200 預設）；掛鉤當下 raw 欄位是否已是 16384，沒有把握。

**2. 重播 verify 寫入與 fold 核心不在離線副本**  
`ax_gdn_chain_replay.py:140-183` 把 GDN 環改成每槽 `size+1`、`record_len` 為 fold 寬度；預算 `request_scoped` 為假，按槽計價；commit 讀 `state_slots.working`（`:64-81`）。`v101/speculative/spec_utils.py:1157-1175` 的 fold commit 也用 working slot。  
但 verify 是否用同一持久槽、fold 是否一併提交 conv，要看缺失的 backend 與核心。commit 傳 `src_indices_raw=None`，上游 fold 路徑會傳入計算後的列。  
現象若不一致：接受後狀態錯，或 radix checkpoint 錯，不一定立刻報錯。  
修正：對上 1.0.1 verify 的環索引後再決定 commit 參數。  
驗證：同一請求連續兩輪，比對 fold 後的 temporal／conv 與非重播路徑。  
沒有把握。

## 查過且目前沒有看到的問題

**第 2 題。** 上限改寫後，`_spec_intermediate_bytes` 用實際 conv＋截斷後 SSM（`ax_state_cap.py:33-37,91-113`）。radix 關、指定快取、radix 開的聯合求解都改吃同一列寬。conv 去重視窗實體長度是 `D+K-2`（`memory_pool.py:761`），與 `spec_intermediate_bytes_per_req` 一致。重播路徑不走這組上限。列數仍是請求數加 padding；PD 預分配在此路線為 0。預算與配置在這三條分支上對得上。已在原始碼證實。

**第 3 題。** 只傳 `state_indices` 不會關掉 CP；`output_state_indices` 會把 `use_cp` 設成 False（`gdn_prefill.py:2237-2240`）。正式請求不傳它，理由成立。無此參數時 `-1` 不合法，clamp 到 0 是必要的。`MambaSlotAllocator` 從 1 起配，槽 0 是保留寫入槽（`allocator/mamba.py:94-97`）。之後的請求不會拿到槽 0。多個負索引只會在槽 0 上互相覆蓋。已在原始碼證實。正式請求會不會帶 `-1`，backend 不在副本裡，沒有把握。

**第 4 題。** `intermediate_ssm is None` 時走直接寫入（`fc1_fused.py:283,310`）。checkpoint 在覆寫持久狀態前寫入 track slot，conv 視窗仍按完整 draft 配置並 scatter。樹 verify 的 conv 會寫 `intermediate_conv_window`（`fc1_conv.py:38-41`）。重播仍配置這些視窗（`memory_pool.py:1107-1108`）。外掛這一段是對的。SGLang verify 在重播下是否仍把視窗傳進 fused conv，backend 缺失，沒有把握。

**第 5 題。** 掛鉤改到 `handle_linear_attn_backend` 後，重播旗標會在線性注意力檢查前宣告。之後的 speculative 只在 `max_running_requests is None` 時改成 48；樹在更早把未指定值定成 1。使用者已給的 prefill backend、ssm dtype 不會被預設蓋掉。除了上面第 1 項，沒有看到設定被後續步驟改回去。已在原始碼證實。

我會依閱讀順序對照外掛與 1.0.1 離線原始碼，只做唯讀評審。

**問題**

1. **重播預算修補對不上 1.0.1，啟動即失敗。** `ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py:166-182`。`AX_GDN_CHAIN_REPLAY=1` 時，`rebuild_function` 要求錨點剛好出現一次。離線 `v101/mem_cache/kv_cache_configurator.py` 的 `_handle_max_mamba_cache` 經 `dedent` 後，`record_len=record_len` 是 20 格、收尾 `)` 是 16 格；`request_scoped` 內層是 12 格。外掛寫的是 16/12 與 8/4。觸發後 `RuntimeError`（matches 0）。最小修正：把這兩段錨點改成上述縮排。驗證：對該方法原始碼做同樣 `dedent`，確認兩段 `count==1`，再開重播伺服器。已在原始碼證實。

2. **B200 預設啟動不會打開 FlashInfer GDN 預填。** `defaults.py:515-525` 讀 raw `chunked_prefill_size`，要求 1..8192。`resolve()` 在 `defaults.py:1358` 傳入的是 raw `ServerArgs`；`declare_resolution` 不改 raw 欄位（`v101/arg_groups/overrides.py:112-116`）。未指定時 raw 為 `None`，規劃直接跳過。B200 預設 chunk 是 16384（`memory_hook.py:147-153`），即使讀到宣告值也超過 8192。可觀察結果是預填留在 Triton，啟動日誌沒有 FlashInfer 預填那一行。最小修正：用 resolving view 讀已宣告的 chunk，並在預設 16384 時改宣告 8192，或拿掉這道上限。驗證：B200 不帶 `--chunked-prefill-size` 啟動，確認 `linear_attn_prefill_backend=flashinfer`。已在原始碼證實。`tests/test_defaults.py:566-567` 目前把未指定與 16384 當成不選。

**各題**

1. 配置側錨點對得上：fold 改為真、環改為 `size+1` 槽位索引、`record_len` 用鏈寬。verify 用 `cache_indices` 寫環（`gdn_backend.py:2071-2092`）。commit 讀 `state_slots.working`（`ax_gdn_chain_replay.py:76`），與 `spec_utils.py:1167-1174` 相同。靜態池的 `src_indices_raw` 為 `None`（`linear/utils.py:167-169`）。預算側因問題 1 裝不上，四邊無法同時生效。fold 核心不在離線副本，commit 是否一併回寫 conv 視窗，沒有把握。

2. 查過，沒有問題。`ax_state_cap.py:87-113` 的錨點對得上；SSM 按 `AX_SSM_POSITIONS`、conv 維持完整 draft 數，含去重視窗。radix 開、關與指定快取大小都走改寫後的 `_spec_intermediate_bytes`，列數仍是請求數加填充列加 1。重播跳過這條上限。

3. 理由成立。`output_state_indices` 會讓 `use_cp=False`（`flashinfer/gdn_prefill.py:2237-2240`）；只傳 `state_indices` 仍可走 CP，且 CP 啟動會轉交該參數（`:2815-2840`）。無此參數時 `-1` 不合法（`:2690-2695`），所以要夾到 0。槽位 0 保留（`allocator/mamba.py:93-97`），填充列本來就對到槽位 0（`hybrid_linear_attn_backend.py:279-280`）。之後的請求不會拿到槽位 0。已在原始碼證實。

4. 查過，沒有問題。`intermediate_ssm is None` 時走直接寫入（`fc1_fused.py:283`、`:310`）。checkpoint 在覆寫持久狀態之前寫入（`:232-262`），conv 視窗仍由 `fc1_conv.py:38-41` 寫入，再 scatter 回槽位。重播仍配置 conv 中間視窗（`memory_pool.py:1135-1240`）。

5. 沒有看到後續覆蓋，也沒有看到使用者明示值被改掉。掛鉤在 `handle_linear_attn_backend` 原檢查之前宣告；樹狀 `max_running_requests=1` 早於 DFlash 的 48，後者讀 resolving view。問題 2 是預設沒選上，不是被覆蓋。

背景搜尋已結束，結論不變。評審依據仍是離線副本 `results/sglang_1_0_1_port/raw/upstream/v101/layers/attention/linear/gdn_backend.py`。本機 uv 快取裡的 `gdn_backend.py` 不是這次要對的 1.0.1 來源，沒有拿來當證據。
