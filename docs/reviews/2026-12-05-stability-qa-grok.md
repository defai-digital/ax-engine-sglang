這是唯讀審查。我先讀測量報告、上一輪 QA，以及這四個 commit 改到的 hook 與啟動腳本。

`graph_hook` 的接線與這次量到的寬度 4、prefill bucket 一致，可以留。跨重啟的逐 token 相等不能當門檻。`AX_QSA_SHORT_CONTEXT` 不該再由 `ax` / `ax-defaults` 預設打開。

## A. `graph_hook`：順序是對的，有三個殘留風險

`install()` 把 `graph_hook` 掛在 `handle_cuda_graph_config`，並在呼叫 SGLang 內建步驟之前跑完（`defaults.py:1209-1229`）。Qwen4 DFlash、且不是 parity、也不是 `AX_GDN_CHAIN_REPLAY=1` 時，它呼叫完整的 `resolve()`。`resolve()` 一進來就設 `_ax_defaults_resolved`（`defaults.py:1077-1079`），後面的 MoE / speculative hook 再呼叫 `resolve()` 會直接回空的 `Plan`。內建的 `previous()` 仍會執行，所以 SGLang 自己的 MoE 與 speculative 步驟不會被跳過。

這條早退路徑是安全的，因為 `plan()` 對 Qwen4 DFlash 在 `defaults.py:791-798` 就 return，只寫 draft KV、寬度、prefill bucket、以及 8 slot 的 `min_free_slots_delay`。它不寫 MoE backend，也不寫 tree 環境變數。`graph_hook` 用的是 `declare_resolution`，不是後面那個會改已建好的 `cuda_graph_config` 的 `declare`（`defaults.py:1179-1193`）。bucket 必須在內建步驟把 flag 折進去之前寫進 args。`results/sm120_qwen4_launch_defaults/REPORT.md` 的修正列就是這個結果：寬度 4，bucket `32, 64, 128, 256`。測試 `test_quality_profile.py:247-255` 也鎖了「先 declare、再呼叫 built-in」這個順序。

Parity 或 `AX_GDN_CHAIN_REPLAY=1` 只先跑 `_plan_qwen4_dflash`（`defaults.py:1224-1228`），不設 marker。後面的 `resolve()` 仍會跑完整的 `plan()`。`plan()` 在這兩個開關下不會再進 Qwen4 早退，所以 draft KV 不會被宣告第二次。寬度與 bucket 也不會在這兩條路徑上被補上。這是故意的，和 `plan()` 的條件相同。

沒有看到雙重套用。環境變數的讀取點也一致：`graph_hook` 與 `resolve()` 都讀行程的 `os.environ`，使用者顯式 flag 仍由 `_plan_qwen4_width` 放行（`defaults.py:179-194`）。

三個殘留風險：

1. 寬度與 bucket 共用同一個「欄位已經有值」判斷（`defaults.py:179-181`）。若以後的 SGLang 在 `handle_cuda_graph_config` 之前就把 drafter 的 `block_size` 8 寫進 `speculative_dflash_block_size`，寬度 4 和 bucket 會一起被當成使用者覆寫而跳過。這次 pinned runtime 上欄位仍是空的，所以量到寬度 4。
2. `device_capability()` 若在這一步還是 `None`，`_plan_qwen4_width` 直接 return（`defaults.py:175-177`），marker 已經設上，後面的 hook 不會再試。這次兩張卡都拿到 `(12, 0)`，所以沒有發生。
3. Qwen4 早退繞過 SM120 NVFP4 MoE 的 CUTLASS 覆寫（`defaults.py:830-837`）。這次 `cd1dc284` 的 auto 能把服務跑起來。換一個仍把 auto 指到 SM100 TRT-LLM 的 Qwen4 build 時，AX 不會再補這個 backend。

`graph_hook` 的 `resolve()` 沒有傳 `on_env_change`。這條早退不寫環境變數，後面的 MoE hook 仍會 `get_config.cache_clear()`。Parity / replay 分支沒有對應測試，只有 happy path 被鎖住。

## B. 有意義的輸出門檻

跨重啟的自由生成逐 token 相等，在這條堆疊上會把 stock AR 也判失敗。RTX 5090 stock AR 是 0/72，PRO 6000 是 0/96（`REPORT.md:87-95`）。72 條裡含 concurrency 1，所以這不是「批次裡請求互相干擾」才出現的。先前的 follow-up 已記過：stock AR 從第 2 個 token 分叉，同一前綴的 top-2 邊際是 0.125–0.5 nats。

同一行程裡也不穩。`results/qwen4_short_context/REPORT.md:29-36`：stock AR 兩輪之間只有 6/24 完全相同；`--enable-deterministic-inference` 加上 `AX_QSA_STABLE_TOPK=1` 才是 24/24，而且跨兩次啟動仍 24/24。同一個確定性開關下，寬度 4 的 DFlash2 同一行程只有 7/24（同檔 45-52 行）。投機解碼的輸出差是另一件事，調 slot 或關掉 overlap 都沒有補上。

建議改量這些：

- 正確性：同一行程、teacher-forced，凍結 token 序列上的 top-1 一致率與 logprob 絕對誤差。AR 參考只用「確定性推論 + stable selector」那條已經能跨啟動重現的設定。
- 樹形狀沒變的批次：這次 C2 的 144/144 就是對的門檻。C4 樹從 32 節點變成 16 節點，接受的延續本來就會變，31/144 不相等不代表驗證器算錯。
- 效能回歸：凍結 prompt 上的中位請求時間，加上每輪接受長度。自由生成的 token 字串會改 MoE route 與接受長度，不能拿來解釋幾個百分點的 tok/s。

`AX_QSA_STABLE_TOPK=1` 已經有 GPU 服務數據，不只是 CPU 單測。它把 AR 收斂了，沒有把 DFlash2 收斂，而且 AR 吞吐從約 87 降到約 58 tok/s。它適合當診斷開關，不適合當啟動預設。

## C. 協定夠不夠支撐目前的預設

寬度 4 夠。節點表只能算「方向對、這次 5090 數字不能單獨當成績」。

PRO C8、bucket 仍是舊的大集合時，寬度 8 是 732.9 / 724.4 tok/s，只改寬度 4 是 929.5 / 905.5（`REPORT.md:152-153`）。兩次啟動都是約 +25%，同臂重啟差只有 1–3%。這大於這份報告裡看到的 ±5–10% 擺動。5090 C4 的較弱那一次只有約 +9%，和該格自己的重啟擺動同一量級，不能單獨當證據。低 concurrency 的差距落在雜訊裡，和報告的結論相同。

節點表 `2:32,4:16` 在 5090 上，C2 請求時間 −0.4% 到 −1.0%，輸出 144/144。C4 請求時間 −0.1% 到 −5.4%，但只有 31/144 輸出相同，時間裡混了不同的延續。真正比較乾淨的舊數字在 PRO：32 節點 C4 code 平均請求 528.2 ms，16 節點 461.6 ms（`results/sm120_batched_trees/REPORT.md:60-64`），那是單次對照，不是這次的雙啟動。預設可以留，因為 C2 形狀不變時輸出相同，而且 PRO 的請求時間方向一致。不要把這次 5090 C4 的百分比寫成已證實的加速。

目前協定有兩個會把處理效應和雜訊疊在一起的設計：每個引擎只有兩次啟動，而且第二次把 concurrency 順序倒過來。C4 在第一次是熱機尾端，在第二次是第一個量測點。主指標若繼續用整段 wall tok/s，最後一個請求與 prefill 都會進數字。

最低成本的收斂方式：

- 主指標改為該 concurrency 的中位請求時間。這次平均請求時間和 tok/s 一起擺（5090 C4 short QSA：693.3 / 771.5 ms），所以換平均還不夠，要中位數，並把同臂重啟差一起報。
- Go/no-go 只跑決定格：寬度看 PRO C8，節點表看 PRO C4 的請求時間，外加 C2 的輸出相等。其餘格子留作報告。
- 四次交錯啟動（A B A B），concurrency 順序保持相同。鎖 GPU clock。warmup 加到這一格的請求時間 CV 低於約 3%，上限大約 16 條，再量 12 條。四組配對差同號，或平均配對差大於同臂重啟標準差的兩倍，才翻預設。
- 寬度 4 已經過這個門檻，不必為了它再跑。節點表若要升級成「已測速」，補一輪 PRO 交錯即可。

## D. `AX_QSA_SHORT_CONTEXT` 改回 opt-in

從 launcher 拿掉預設開啟。插件本身本來就是 opt-in（`config.py:196`）。不要依 GPU 或 concurrency 做閘：旗標是整個行程的，而且變慢的是 PRO C4，不是 5090。

`run_qwen4_5090.sh:73` 對 `ax` 和 `ax-defaults` 都設 `AX_QSA_SHORT_CONTEXT="${AX_QSA_SHORT_CONTEXT:-1}"`。名為 defaults 的路線必須另外傳 `0` 才是插件預設。PRO C4 兩次都慢過 stock，p95 TTFT 135.1 / 114.4 ms，stock 是 81.5 / 92.1 ms。5090 C4 一次 716.4、一次 634.4，符號不穩。

舊的 PRO 加速是 C1 / C8、context cap 1,792（`results/qwen4_short_context/REPORT.md:72-90`，約 +2.5–5%）。那份資料沒有 C4。這次 PRO profile 是 context 2,048、八 slot。C4 的 TTFT 變差指向 prefill：`qsa_short_context.py:55-58` 在 query 列數 ≤ 256 時改走 `prefill_indices`。在量到 C4 之前，launcher 不該再替使用者打開它。

## E. 剩下的熱路徑，按預期價值

1. 先改量測門檻（中位請求時間、鎖時脈、交錯啟動）。寬度 4 之後，下一個真實增益多半是幾個百分點。以現在 ±5–10% 的兩次啟動，看不出來。
2. 只在短上下文旗標還開著時，profile PRO C4 的 `prefill_indices`。TTFT 從約 85 ms 到約 125 ms，是這次 Qwen4 路線上唯一方向穩定、而且比 stock 差的格子。旗標改回 opt-in 之後，這項降成「重新啟用前再量」。
3. AX defaults（短上下文關閉）在 PRO 的 p95 TTFT 仍多半高於 stock：C4 是 86.8 / 121.9 對 81.5 / 92.1，C8 是 112.8 / 124.5 對 98.5 / 95.8。八 slot 會自動設 `min_free_slots_delay=1`（`defaults.py:401-405`）。先用上面的協定確認這不是啟動順序，再決定要不要動 admission。
4. GDN commit 與下一輪 draft 仍在呼叫者的 stream 上同步 fold（`ax_gdn_chain_replay.py:71-80`）。這條是 Qwen3.8 replay，Qwen4 原生驗證走不到。Commit 約占一輪 GPU 的 6%，但先前 vLLM 重疊後 C8 端到端只多 1.29%。預期端到端是 1–3%，不是 6–9%。27B replay 產品仍值得做，優先級低於 Qwen4 這次已量到的格子。
5. 在已經能重現的 AR 設定上，把 DFlash2 的 7/24 分歧拆開（draft 採樣、verify、目標 MoE）。這是正確性，不是吞吐預設。

寬度 4 已經把 verify 列數減半，先前的寬列 GEMM 掃瞄預期價值跟著下降。FP8 tactic、host plan、KV direct、draft vocab、MTP 批次寬度表維持關閉。

## 這四個 commit 裡值得盯的回歸

- `20e8c60` 的 hook 位置與早退條件，和量到的配置一致。上面三個殘留風險還在，目前的 runtime 沒有踩中。
- `1ec18f2` 的 `ax-defaults` 仍預設打開短上下文，和插件預設、也和這次「AX defaults」對照組不一致。`ax` 在四 slot 的 5090 上會強制 `--min-free-slots-delay 1`，插件只在八 slot 這樣做（`test_defaults.py:193-196`）。兩條路線不是同一套設定。
- 預設 bucket 上限 256 修好了 5090 在 4,096 token capture 時的 VRAM 耗盡。PRO 96 GB 先前能 capture 到 8,192。這次負載是短 prompt，所以看不出長 prefill 掉出 bucket 後改走 eager 的成本。長於 256 token 的 Qwen4 prefill 是尚未量測的行為變更。
