我先依指定順序讀效能紀錄、熱路徑決策與最新實驗報告，再對照外掛原始碼，確認哪些瓶頸仍未關閉。

文件已對上已知缺口。接著在外掛原始碼裡核對哪些熱路徑仍在執行期發生，哪些已經做完。

剩下仍值得做的，是 SM120 上依批次縮小樹、以及 verify GEMM 的形狀成本。Host 端規劃與 draft KV 寫入已經量過，增益在 1% 以內或為負。

1. **SM120 批次樹節點數仍固定 32。CONFIRMED。** `defaults.py:938-942` 只在 SM110 Triton 路徑呼叫 `_plan_btree_nodes`；`policy.py:30-35` 的表在 SM120 預設是空的。`docs/performance.md`「RTX PRO 6000 batched trees with replay」：16 節點從 4 個 client 起比 32 節點快（相對 chain round，C4 code 請求時間 +37.1% 對 +19.8%，約再快 14%；C8 code 約再快 5%），C1/C2 則較慢。下一步在同一張 RTX PRO 6000 上比 `AX_BTREE_NODES_BY_BATCH=2:32,4:16` 與固定 32，雙向啟動、C2/C4/C8、固定 128 token。證明條件：平均請求時間在 C4/C8 高於固定 32，C1 輸出與 32 節點相同，tokens/verify 的下降小於輪次時間的下降。

2. **Verify GEMM 仍占一輪的大部分。CONFIRMED（下一刀的幅度 SUSPECTED）。** `results/rtx_pro_6000_hotpath_validation/REPORT.md` Nsight：C8 replay 的 target verify 中位 20.98 ms，draft 4.07 ms，commit 1.73 ms，KV append 0.35 ms，輪間 GPU 閒置 0.15 ms。C16 replay 的 block-scaled 與 FP8 GEMM 占剩餘 verify kernel 時間的 65%。`docs/decisions/2026-11-21-dflash-hotpath.md:338-343`：寬度 8 在 C8/C16 可到 64/128 列，SM120 FP8 特化只覆蓋到約 9 列。已測的 64 列 cuDNN tactic 端到端只有 +1.95–2.61%，且 7/64 輸出不同（`docs/performance.md` FP8 tactic 表），應維持關閉。下一步：在真實 48/64/96/128 列上掃 CUTLASS/cuBLAS，要求 eager 與 CUDA graph 的 BF16 位元相同，再做雙向 C8/C16。證明條件：配對 graph 時間下降，且 tok/s 與 p95 在兩種啟動順序都改善，序列化 AR 1,024 token 通過。

3. **GDN commit 與下一輪 draft 串行。CONFIRMED。** `ax_gdn_chain_replay.py:44-82` 的 fold 在呼叫者的 stream 上跑完才返回，沒有第二條 stream 或 event。同一份 Nsight 裡 C8 commit 為 1.73 ms，約占一輪 GPU 的 6%。vLLM 重疊後 C8 只多 1.29%（`docs/decisions/2026-11-21-dflash-hotpath.md:384-389`）。下一步：獨立 graph pool，commit 與 draft 用不相交的 state buffer，下一輪 target verify 前 event wait，並處理跳過 draft 與 teardown。證明條件：Nsight 上 commit 落在 draft 區間內，C8 512-token chat 雙向 tok/s 高於串行 replay，tokens/verify 不變。

4. **八 client 的 tok/s 被最後一個請求支配。CONFIRMED。** `docs/performance.md:156-159`：B200 code 掃尾在約 2,700 與 3,100–3,400 tok/s 之間跳，因為最後一個請求單獨跑 28–35 或 55–60 輪；請求時間不受影響。C16 replay 約 830 輪裡只有 84–93 輪是滿批。下一步：同一組凍結 prompt 以固定 128 token 收尾，主指標改為平均請求時間，並附 live-batch 直方圖；tok/s 另報去掉最後一個請求的數字。證明條件：雙向重複時，請求時間排序穩定，code tok/s 的來回差距降到約 5% 以內。

5. **Qwen4 stock AR 在 SM120 不可重現。CONFIRMED。** `results/qwen4_dflash2_followup/REPORT.md`「Stock SGLang AR repeat」：解碼圖、無關圖、CUTLASS MoE、`--bf16-gemm-backend torch` 都從第 2 個 token 分叉；同一前綴的 top-2 邊際 0.125–0.5 nats，fresh prefill 與 decode 還會對調排名。`--enable-deterministic-inference` 在 graph capture 失敗（QSA top-k 512）。`AX_QSA_STABLE_TOPK` 只在 CPU 上對過索引順序，GPU 服務尚未跑。這會讓寬度 4 的 1,001 tok/s（已高於 vLLM MTP3）無法做精確輸出門檻。下一步：在 eager 與 decode graph 上，對同一前綴各做一次 prefill 與一次 decode，記錄 top-4 logprob；先隔離 MoE GEMM，再隔離 QSA。證明條件：同一行程內 24/24 個 16-token 序列一致，且跨兩次啟動的首個分歧消失。

6. **MTP 沒有依批次改寬度。CONFIRMED 缺口，預期增益 SUSPECTED 偏低。** `ax_chain.py:387-389` 讓 EAGLE/MTP 維持 SGLang 自己的 batch；`AX_CHAIN_WIDTH_BY_BATCH` 只進 DFlash chain。RTX Flash Next 在 C8 是 MTP7 贏 code、MTP3 贏 math/chat。DFlash 的 `1:16,4:8` 在混合波上已輸給固定寬度 8（445.6 對 434.0 tok/s）。下一步若要做，用同一混合波比固定 MTP3、固定 MTP7 與 `1:7,4:3`。證明條件：混合波 tok/s 與 p95 同時勝過兩個固定寬度。

**已查、已完成或已關閉**

- Replay commit 改走 live Mamba index 與 int32（`ax_gdn_chain_replay.py`）；較窄 draft 寬度有 `draft_width_override`（`ax_chain.py:738-790`）。
- Draft KV graph +0.8%、direct writer +0.25%、plan reuse −1.45%（`results/rtx_pro_6000_kv_graph`、`kv_direct`、`plan_reuse`）。SM120 輪間閒置 0.15 ms，host plan 不是熱點。
- `AX_DFLASH_DRAFT_VOCAB`：不到一輪的 1%，端到端持平或更慢，預設關。
- H200 dense NVFP4 在裝了 humming-kernels 0.1.20 時預設 Humming（`defaults.py:297-328`）；Marlin MLP 占 44–50% 是未裝 Humming 的舊路徑。SM100/SM120 的 C1 領先來自 tree server，不是 replay-8。
- cute-dsl（SM12x）、prefill graph、DFlash 一次進一個 prefill、Qwen4 `--min-free-slots-delay 1` 與寬度 4 已進測量或預設。第一輪編譯仍會扭曲數字，既有流程丟掉每個 server 的第一輪即可。
