唯讀審查（相對 `ccc5db3` 工作副本）。未改檔、未跑測試、未連網；下列測試皆未執行。

## 發現

**1. 高：SM110 Qwen4 錯過 CUTLASS 時會走已知崩潰路徑**
`defaults.py` `plan()`（約 L858–879）。Qwen4 `DFLASH` 在設完 target MoE 後直接 `return`，略過 L913 通用 SM11x 規則。CUTLASS 只在 `capability==(11,0)`、單卡、NVFP4 MoE、backend 為 `None`/`auto` 時寫入。`drafter=None` 仍會設 CUTLASS（與 `test_defaults.test_thor_qwen4_dflash2_selects_cutlass_for_the_target_only` 的斷言一致）。
**觸發：** `AX_AUTO_DEFAULTS=0`、launcher 的 `device_capability()` 為 `None`、或 capability 不是恰好 `(11,0)`。
**預期失敗：** AUTO 選 FlashInfer TRT-LLM，graph warmup 缺 `g1_scale_c`（`results/qwen4_thor_stable_hc/REPORT.md`）。這是最高風險 fallback：失敗是啟動崩潰，不是變慢。
**緩解：** 把 SM110 Qwen4 CUTLASS 從 capability 探測失敗改成硬拒絕；用無旗標 `ax-engine-sglang serve` 對 `/server_info.moe_runner_backend` 做一次啟動檢查。`bench_thor_v1_refresh.py` 仍顯式傳 `--moe-runner-backend flashinfer_cutlass`，測不到自動解析。

**2. 中：refresh 把 16-node 策略寫進 Tendem lane，不是出貨預設**
`bench_thor_v1_refresh.py` `launch_config`：`AX_BTREE_NODES_BY_BATCH="2:16"`。四槽 SM110 的 `_plan_btree_nodes(..., first=5)` 因 `AX_BTREE=4<5` 不寫入表，全程 `FC1_TREE_N=32`。
**觸發：** 用 refresh 比較「32 vs 16」卻當成 graph 重用或預設。
**預期失敗：** streaming 175.6 vs 154.6 tok/s 是策略差；同畫面 1/24 序列相符，grouped 已是 134.2 vs 134.5。
**緩解：** 拿掉覆寫，或把該 lane 標成 policy；receipt 寫入 `btree_nodes`。

**3. 中（假設）：SM110 QSA fused 路徑沒有同 forward oracle**
`qsa_short_context.forward_cuda` + `qsa_prefill.{paged_blocks,prefill_indices}`。SM110 在 `defer_block_expansion` 且 `row_count<=32` 走 Triton paged；prefill `<=256` 走 fused expand。Index oracle 在 SM120、實體寬 1,863（`results/qwen4_short_context/REPORT.md`）。README 仍寫 SM120-only。
**觸發：** `AX_QSA_SHORT_CONTEXT=1`、context 1,792、四槽寬度四（verify 16 列）。`counts.shape!=row_count` 會靜默改走 `torch.where`。
**假設失敗：** 邊界／padding 上 fused 與 native 索引不一致，或加速根本沒命中。
**緩解：** 維持 opt-in；做 Thor same-forward 裝置斷言，並記錄實際 kernel。refresh 的 Qwen4 lane 設了 `AX_QSA_SHORT_CONTEXT=0`。

**4. 低（假設）：B1 快取 `retrieve_index` 且 warmup 讀 live buffer**
`ax_lattice.LatticeBuilder` 直接綁 `sampler.fc1_*[0]`，capture 後 `LatticeBuffers.check()` 失敗即中止。`ax_btree.BatchedLatticeBuilder` 先用 `zeros_like` warmup 再 `_bind()`。B1/B2–B4 builder 在第一次 live round、target graph 之外建立；draft 與 tree graph 同 stream 則順序成立。
**假設失敗：** verify 原地改 `retrieve_index`，或 builder 在外層 CUDA graph capture 內建構。
**緩解：** 一輪 verify 前後比對 `retrieve_index`；確認 `LatticeBuilder.__init__` 不在 `is_current_stream_capturing()` 時發生。

## 最高風險 fallback
Qwen4 SM110 AUTO MoE → TRT-LLM warmup 崩潰。

## 推翻吞吐宣稱
固定 32-node、相同 greedy 輸出，ABBA 跑 streaming 與 grouped，對 receipt 的 `btree_nodes` 與接受長度。grouped 已持平則 streaming 差距若隨順序／主機消失，即為策略或 round mix，不是 buffer reuse。QSA 必須先有 token-matched 對照（SM120 捷徑已改變續寫）。

## 出貨建議
| 變更 | 建議 |
|---|---|
| SM110 MoE 預設 | **Ship** 作為防崩潰預設；refresh 改成無旗標再確認一次 |
| 有界 QSA port | **Hold 預設開啟**；oracle 完成前只允許 opt-in |
| DFlash2 graph buffer 重用 | **Ship**，但須在目標機跑過 `test_btree`／GPU replay；本次未跑測試 |
