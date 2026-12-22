窄化防護可以留在 opt-in，但現在還不能把它當成已通過的 Triton 詞表路徑。FlashInfer 與舊的 GDN replay 沒有改道。啟動器預設仍是 FlashInfer，Triton 只在 Thor 的 `ax-tune` 另開。

`_triton_buffers` 只在 Qwen4 day-0、類別恰好是 `TritonAttnBackend`、target-verify、單一 `{"full": 2047}`、沒有 custom mask、`_verify_mask`、aligned 陣列與 write pool 時才發布子集圖。indptr 接受 `bs + 1` 的前綴 view，並用完整 storage 比對各 batch size。不認得的 layout 只留 native graph。`qwen4=False` 不載入 Triton；FlashInfer 仍比對同一組 prefill wrapper。`config.py` 要求 `AX_DFLASH_DRAFT_VOCAB` 搭配 `AX_GDN_CHAIN_REPLAY` 或 `AX_QWEN4_STABLE_HC` 其中一條，並拒絕 tree、MTP3、parity 與兩條同時開啟。`defaults.py` 再把 stable HC 詞表限在 SM110 的 Qwen4 NVFP4 DFlash2，且拒絕 deterministic。

`run_qwen4_5090.sh` 的 `auto` 不傳 draft attention；`flashinfer` 與 `triton` 只加上 `--speculative-draft-attention-backend`，不改 target attention。`thor-deterministic` 會把 stable HC 與 short QSA 設為 0，並拒絕詞表子集。

**已能從程式證明**

1. 環境留下 `QWEN4_TUNE_DRAFT_ATTENTION=triton` 時，`thor-deterministic` 仍會帶入 Triton draft attention。已驗證的 deterministic 配方因此換了後端。檔案是 `benchmarks/sglang/run_qwen4_5090.sh`。`test_thor_deterministic_launch_keeps_matched_tuning_flags` 沒有設定這個變數。
2. 主索引、window 索引與 offsets 只要求物件相同，沒有鎖住 29,808、32,752 與 4 個元素。測試用 64 與 8 個元素仍發布子集 key。另一種同樣是 `full: 2047` 的 pool 也會進入子集 replay。檔案是 `ax_dflash_draft_vocab.py`。測試是 `test_triton_recaptures_views_of_shared_replay_storage`。

**尚未在裝置上證實。** `_graph_window_rails` 與 `_build_cuda_graph_forward_metadata` 建立 view。若索引或 offsets 是同一 storage 的 view，`is` 比較會失敗，子集 key 不會發布，選項會停在 native graph。診斷只量到 width 4 的長度，沒有比對物件身份，也沒有證明四個 batch size 都通過最終 guard。缺屬性與顯式 `None` 或 `()` 的差別同樣未證實。這不是輸出一致性的結論。

**放行條件。** 維持 FlashInfer 預設。在 df-thor-01 的 `0.5.24.dev1+gcd1dc28` 上，先確認 bs 1–4 真的發布子集圖且 replay 走到 `draft_vocab`。速度與輸出只跟同一 Triton、同一寬度的完整詞表比，C1 與 C4 各做兩次啟動。C4 的跨後端差異要分開記；現有畫面裡 FlashInfer width 6 自比是 13/24，Triton width 8 自比是 17/24。子集必須勝過 Triton 完整詞表，且落在這個同後端重測的波動裡，才考慮維持 opt-in。
