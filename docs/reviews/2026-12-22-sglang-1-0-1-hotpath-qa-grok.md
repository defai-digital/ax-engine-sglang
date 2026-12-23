這次只做唯讀評審：依閱讀順序對照 1.0.1 上游與外掛熱路徑，不改檔、不跑測試、不讀其他評審。先從 worker 產生器與驗證取樣管線開始。

窄化 chain 的驗證寬度是對齊的；會悄悄出錯的是樹回合略過 sampling mask，以及 `TreeSpec` 沒被 `min_p` 的身分檢查擋下。以下依嚴重度排列。字數有限，路徑用檔名。

**1. 樹回合不寫 sampling mask（已在原始碼證實）**  
`fc1_branch64.py:181-183` 在 draft 後直接 `return verify_branch(...)`。`tree_round`（`ax_chain.py:272-286`）不看 `return_sampling_mask`。貪婪、單請求、無 grammar／logprob 時會走樹。1.0.1 的 DFlash 在 `dflash_worker_v2.py:4170-4180` 寫入 `sampling_mask_output`；`run_eagle_verify` 沒有這步。  
觸發：上述請求加上 `return_sampling_mask`。可觀察：該步沒有 mask。結果處理不在離線副本，缺欄位是報錯還是空回傳，沒有把握。  
修正：`tree_round` 在要 mask 時改走 chain。驗證：同一請求對 chain 與 tree，比對回傳的 mask。

**2. `min_p` 因身分比對漏掉 `TreeSpec`（漏檢已證實；輸出偏差是推測）**  
`scheduler.py:4074-4078` 只在 `isinstance(..., SpeculativeAlgorithm)` 時拒絕 `min_p > 0`。`TreeSpec` 是 `CustomSpecAlgo`。`min_p` 且非貪婪會走 chain（`policy.py:21`）。Stock DFlash 會拒收。selector 草稿不讀 `min_p`；目標機率是否在 accept 裡重算，副本裡沒有 `accept_sampling` 本體。  
修正：改成 `spec_algorithm.is_some() and min_p > 0` 就拒絕。驗證：送 `min_p>0`，應在進佇列前被拒。

**3. `create_future_map` 被綁到 DFLASH（推測）**  
`plugin.py:59-60` 用 `getattr(SpeculativeAlgorithm.DFLASH, name)(*args)`。這是已綁定方法，`spec_info.py:236-250` 會把 DFLASH 而不是 `TreeSpec` 傳進 `FutureMap`。`FutureMap` 不在副本，無法判斷 `make_staged_spec_input` 是否因此做錯。  
修正：委派時把 `TreeSpec` 實例傳進去，或自行實作 `create_future_map`。驗證：印出 `future_map` 裡的 algorithm 名稱。

**題 1（查過，寬度一致）**  
窄化後 `bind_verify` 用裁過的 `draft_tokens` 與 `positions_2d`（generated `1814-1816`）。`adjust` 讀 `rows.width`。accept、`commit` 的 logprob（`verify_accept.py:141-156` 用 `tokens` 寬度）、sampling mask 都讀當時的 `block_size`。`record_accept` 在 `commit` 之後記 `accept_lens - 1`；`accept_lens` 含 bonus（`verify_accept.py:21`）。

**題 2（除 mask 外，後續回合依賴的步驟有補上）**  
樹路徑的 hisparse prepare、mamba track 在 `eagle_utils.py:529-536`；mamba commit 在 `run_eagle_verify`。`next_draft_input` 與 draft KV 由 `_append_draft_kv` 寫回。penalty／watermark 由 eagle 的 `verify.commit` 提交。

**題 3（呼叫點已證實；resolve 本體不在副本）**  
lattice 的 `__call__`（`ax_lattice.py:75-76`）與 stock 一樣先 `_resolve_rows`，再讀 `temperatures`／`greedy_mask`。`prepare_step` 在 replay 前執行（`dflash_worker_v2.py:3826`）。`resolve_greedy_rows_by_slot` 不在副本，無法核對擷取後是否仍按槽位重讀。批次大於 `max_bs` 時 draft graph 不跑，樹回合退回 chain；lattice 緩衝列數不足會在 `LatticeBuffers` 直接報錯。

**題 4（清單完整；aux graph 會退回 eager）**  
`_ensure_*` 配置的名稱與 `worker_gen.py:69-72` 一致，並依寬度切換。`_draft_probs_buf` 在 gamma 不符時重建（`dflash_worker_v2.py:2218`）。aux graph 固定啟動時的 `block_size`（`2819`）；窄化後 shape 不符就 eager 寫入（`2866-2886`），會打一次 warning。

**題 5**  
公開方法有委派成 DFLASH，`is_dflash` 為真。不該委派的 `create_worker` 已排除。另見第 2、3 項。`get_platform_worker_cls` 未委派；非 out-of-tree 平台兩邊都回傳 None。

**題 6**  
`needs_cpu_seq_lens` 預設 True、`nxt_kv_lens_cpu` 預設 None，缺屬性時只會關掉 fast path。`DFlashVerifyInput` 的 retrieve 欄位若缺失會補 None（`plugin.py:317-319`）。worker 錨點對不上會在啟動失敗。未發現仍呼叫、但 1.0.1 已拿掉的掛鉤。
