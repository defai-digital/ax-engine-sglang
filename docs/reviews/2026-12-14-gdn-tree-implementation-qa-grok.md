我只讀指定檔案，先核對單筆與批次路徑的 KV 規劃、位置與遮罩，再看 GDN 預填圖與固定分組比較。

`fc1_branch64.py` 的行號和我先讀到的內容不一致，我重新核對 KV 規劃與遮罩這一段。

批次樹在沒有 CPU 鏡像時，以 `nxt_kv_lens_cpu` 做容量、以裝置前綴排遮罩，並用 `plan_uniform_extend` 的固定欄寬取虛擬 KV，與這輪 Triton 契約一致。多筆若鏡像還在，會改讀裝置長度。單筆有鏡像時仍用舊鏡像排遮罩，而且驗證結束一定把驗證前的 `seq_lens_cpu` 與 `seq_lens_sum` 寫回。GDN 預填沿用 SGLang 的擷取與重播更新；AX 的 FlashInfer 圖只在 SM100 安裝，且 `defaults.py` 的 `_plan_gdn_prefill_sm100` 不主動打開。Thor 上替換最後一次 FlashInfer 的測試不能外推 B200。固定分組與連續補入是互斥路徑，全等比較會把對照組 `194721900035` 在 C8 重啟後的單筆首 token 差異判成失敗。

**1. 單筆沿用可能過期的 CPU 鏡像（程式對該輸入的結果已證實；排程是否送入過期鏡像仍是假設）**

`fc1_branch64.py` 的 `_tree_plan`（約 54–76 行）與單筆遮罩（約 197–200 行）。觸發：`bs == 1` 且 `seq_lens_cpu` 不是 None，並與裝置前綴不同，例如鏡像 `[12]`、前綴 `[10]`。同一函式註明多筆鏡像可能仍是上一輪提交長度；`finally` 在成功時也恢復進入前的兩個欄位。預期：與多筆相同，verify 的 CPU 長度與遮罩列寬等於裝置前綴 10，positions 為 10 加深度。實際：`host` 就是舊鏡像，`seq_lens_sum` 為 12，遮罩是 `n x 12` 再接祖先矩陣，positions 仍用前綴 10。Triton 用裝置長度做索引，列寬對不齊。修正：刪除「單筆且鏡像存在就沿用」這個分支，一律從裝置前綴讀回。測試：`test_branch_state.py` 的單筆案例只覆蓋鏡像為 None；應加上述輸入，斷言 `EagleVerifyInput` 的長度與遮罩列寬為 10。

**2. 尾端零長度列的卷積 metadata 沒清（清掉與否已證實；v1 是否給非零前綴是假設）**

`ax_gdn_prefill_graph.py` 的 `fill`（約 107–113 行）。卷積使用完整的 `has_initial_state`、`cache_indices` 與 `cu_seqlens`。觸發：長度 `[4, 9, 0]`、前綴 `[0, 5, 4]`、cache `[3, 1, 7]`。預期：被剝掉的填充列初始狀態為 False、cache 為 PAD。實際：只把 `num_seqs` 改成 2；第 3 列初始狀態仍為 True、cache 仍為 7。`launch_exact` 不發射該列，卷積仍讀整表。修正：縮小 `num_seqs` 後把這些列的初始狀態填 False、cache 填 PAD，再 clamp。測試：`test_request_padding_does_not_launch_dummy_sequences` 與 `gpu_gdn_prefill_graph.py` 的填充列前綴都是 0、index 為 PAD，沒有覆蓋。

**3. 共用狀態池與 graph 模式的 slot 0（假設，不是 Thor 預設）**

`supported()` 檢查 `state_pool.mamba_cache`，`extend_in_graph` 卻走 `state_layer_cache`。`launch_padded` 把 PAD clamp 成 0，並以 `output_final_state=True` 寫回同一池。註解假設 slot 0 沒有請求。GPU 測試在非 SM100 替換最後一次 FlashInfer，請求也沒有落到 slot 0，因此不能證明空序列不改寫 slot 0。預設是 `break`；SM110 上 `install()` 會拒絕。這項要在 SM100、真實 FlashInfer、且 slot 0 有請求時另測。

**4. 比較方法把重啟差異算成失敗（方法限制已證實）**

`bench_27b_nvfp4.py`：`run_fixed_pass` 依序送滿批，`run_pass` 是重疊單筆。一次執行只走一條；只有 `launch.json` 的 `fixed_groups` 分得開，stdout 的 tok/s 與 `report_matches` 沒有標模式。`verify_parity` 與 `ax_draft_parity` 任一字元不同就退出。對照組在 C8 重啟後已有一筆首 token 不同，這個閘門會判失敗。在批次 API 保持輸入順序時，`prompts * repeat` 對 C1 取餘數的對齊是對的；測試只 mock 了該順序。修正：分模式報告，並把「重啟後僅首 token 不同」與序列分歧分開計。

批次遮罩在 bound 大於裝置前綴時，尾端不會被 kernel 覆寫；以所述 Triton 索引與 `_tree_bound` 的緩衝區檢查，尾端不會被讀到。仍缺：B200 的數值與加速比、SM100 上 slot 0 的真實寫入，以及單筆過期鏡像是否真的進入 `verify_branch`。
