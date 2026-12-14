## 結論

`194721900035` 的方向可接受，但目前程式不能直接在 SGLang 1.0.0 啟用，只能做實驗性選項。

預填走 AX 的窄閘門是對的：SM100、FlashInfer、連續 fp32 池、無 checkpoint、無 MIS，保留原生選路和時序。現行 [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L142) 仍呼叫 1.0.0 已移除的 `mamba2_layer_cache`，而 [B200 1.0.0 報告](../../results/b200_sglang_v1_speed/REPORT.md#L10) 已記錄此失敗，且量測的 AX 通道是用 `AX_GDN_PREFILL_GRAPH=0` 跑的。同目錄 [ax_gdn_verify_views.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py#L40) 已改用 `backend.state_pool`，所以移植有先例，但預填圖尚未移植。

批次樹的兩條路也合理：FlashInfer 保留精確偏移但把 D2H 非同步化，Triton 走安全上界加 GPU 實際偏移。現行批次路徑在 [fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L42) 每輪阻塞讀一次精確前綴；[ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L168) 的遮罩核心已分開主機定界和裝置排版，但 planner、`EagleVerifyInput`、entries 仍吃精確主機值，所以非同步化和上界化都要補競態和回退。

歷史數字不得當作新版加速幅度。B200 1.0.0 數字是關掉 AX 預填圖的完整路由比較；Thor 批次樹數字是舊 SGLang 和舊 AX 預設下的結果；單輪分解只說明瓶頸結構，不證明本案在 1.0.0 的收益。

## 發現一：預填圖狀態存取與填充槽契約最高風險

程式位置：[ax_gdn_prefill_graph.py:109-135](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L109)、[ax_gdn_prefill_graph.py:142](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L142)、[ax_gdn_verify_views.py:40-47](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py#L40)、[test_gdn_prefill_graph.py](../../ax-engine-sglang/tests/test_gdn_prefill_graph.py#L64)。

【直接觀察】預填圖用 `req_to_token_pool.mamba2_layer_cache` 取層狀態，1.0.0 已無此介面，啟動即失敗。填充序列把 attention 索引鉗到槽 0，conv 用 `PAD_SLOT_ID`，但程式沒有檢查槽 0 空閒。既有測試只驗主機表格和鉗位值，沒有驗池保留。

【推測】FlashInfer 對零長序列是否真的只讀不寫，以及槽 0 在 radix、搶佔、重用下是否永遠空閒，皆未在指定程式內證明。

修正：移植到 `backend.state_pool` 和 `state_layer_cache(layer.layer_id)`；slot 轉換改用上游現行 helper，不再自寫 `_translate` 加 `_original_batch_size` 分支；只在 SM100、FlashInfer、連續 fp32、無 checkpoint、無 MIS 進入 AX，其餘走原生；填充槽改為每輪保留的 dummy 列或斷言空閒，失敗就回退 eager，不可默默借用槽 0。

驗證：1.0.0 上 `AX_GDN_PREFILL_GRAPH=1` 啟動不再呼叫舊介面；slot 對照單元測試覆蓋 `real_bs` 截短；GPU 同位檢查比較開關圖的 token 和狀態，且在槽 0 被佔時必須回退而不污染狀態。

## 發現二：預填圖生命週期、選路、桶上限與重播

程式位置：[ax_gdn_prefill_graph.py:96-106](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L96)、[ax_gdn_prefill_graph.py:138-169](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L138)、[ax_gdn_prefill_graph.py:208-255](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L208)。

【直接觀察】AX 只在 `init_forward_metadata` 清 `_ax_prefill_graph`；`forward_extend` 除了 `is_target_verify` 都走 AX；capture 上限會被合成批次撐大；`packed` 用非阻塞 H2D；`num_seqs` 是主機整數，供段間 FlashInfer 選前綴視圖；尾列用 `pad_mask` 置零。

【推測】1.0.0 原生 metadata 初始化、更新、eager 清除的時序可能與此不同；桶是填充固定形狀還是截短可變形狀，指定程式內沒有 1.0.0 契約證明；若 refresh 缺席而重播，`cu` 和視圖會是舊批次的。

修正：完整保留原生鉤子集合與時序，每條 eager 路都清 AX meta；改為逐層和逐 `forward_mode` 閘門，不只擋 `target_verify`；超過上限回退 eager 並記錄，不默默放大 capture；先確認桶填充契約再 capture，並保證 refresh 到重播同串流或事件排序；稽核尾列置零對後續層的意義。

驗證：鉤子時序測試確保 graph 後接 eager 不會殘留 meta；forward 模式矩陣測試；桶掃描覆蓋 1 到上限、滿桶、部分桶、超限回退；capture 對 eager 的輸出和有限性同位檢查。

## 發現三：批次樹非同步 D2H 的競態、重排與回退

程式位置：[fc1_branch64.py:41-50](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L41)、[ax_btree.py:168-190](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L168)、[ax_chain.py:833-876](../../ax-engine-sglang/ax_engine_sglang/ax_chain.py#L833)。

【直接觀察】批次路徑先建樹再阻塞讀精確前綴，然後才做 target planner、遮罩和 `EagleVerifyInput`。遮罩核心已支援主機上界加裝置前綴，但 planner 和驗證輸入仍要精確值。現行程式沒有非同步拷貝、事件等待、批次指紋或回退。

【推測】草稿計算窗口是否足以覆蓋拷貝，以及 1.0.0 排程重排或中止發生的時機，都要重測，不能用舊報告推定。

修正：用 pinned 主機緩衝加 CUDA 事件；只在當輪前綴張量定案後排入拷貝，並記錄 RID 順序、`bs`、張量版本；target 規劃前先等事件再驗指紋，不符就回退阻塞精確讀；拷貝放在 draft 圖和 `BatchedLatticeBuilder` 圖之外；事件完成前不得 `tolist`、`sum`、`int`；FlashInfer 路徑維持精確。

驗證：固定批次下非同步對阻塞的 token、遮罩、planner 等價；混入中止、變 `bs`、取樣和文法請求的壓力測試，要求零誤規劃且回退計數可觀測；沿用節點計數測試的禁讀守衛，確保事件前無主機讀；重測規劃前主機停頓，不引用舊加速比。

## 發現四：Triton 免讀路徑的上界短缺與精確值誤用

程式位置：[ax_fast.py:63-116](../../ax-engine-sglang/ax_engine_sglang/ax_fast.py#L63)、[fc1_branch64.py:125-141](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L125)、[ax_btree.py:144-190](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L144)。

【直接觀察】單請求 Triton 快路已用 `nxt_kv_lens_cpu` 上界加 GPU 前綴核心，並有 `AX_CHECK` 的上界短缺和遮罩比對。批次上界提案是同模式延伸，但 `seq_lens_cpu`、`seq_lens_sum`、entries、planner 的消費者目前按精確語意使用。既有測試沒有覆蓋批次上界路徑。

【推測】`nxt_kv_lens_cpu` 在 1.0.0 是否恆不小於真值，以及 Triton planner 和後續記帳是否都容忍加長緩衝，皆未證明。

修正：只給文件化為可容忍上界的輸入傳上界，記帳類輸入保留精確或裝置衍生值；上界缺失、短缺、未知後端一律回退阻塞精確讀；把 `AX_CHECK` 式驗證器移植到批次驗證模式；此路只開給 Triton，FlashInfer 不得走上界。

驗證：注入上界短缺必須回退或報錯，不可截斷；GPU 上界遮罩的前綴等價性覆蓋多 `bs`、多 `N`、多前綴；後端矩陣確認 FlashInfer 和 FA3 不進上界路；`new_seq_lens`、accept、commit 與精確基線一致。

## 可推翻建議的測試

- 若證明空序列不碰狀態且槽 0 在 1.0.0 永遠保留，則放寬發現一的 dummy 槽要求。
- 若證明 `init_forward_metadata` 已覆蓋全部 eager 清除且桶契約不變，則放寬發現二的部分閘門。
- 若 1.0.0 實測草稿窗口為零或 planner 主導，則非同步 D2H不值得做。
- 若證明上界恆成立且全部消費者容忍加長，則放寬發現四的回退範圍。
- 若 1.0.0 重測顯示預填主機時間已非瓶頸，則預填圖優先級應下調。

## 優先量測順序

先量預填主機時間對 GPU 時間，區分段間 FlashInfer 網格與填充開銷。再量批次輪主機關鍵路徑：draft 圖、建樹、planner、遮罩，對比 GPU verify 的覆蓋程度。接著量 FlashInfer planner 對 Triton 遮罩核心。最後才是 target GEMM、草稿 GEMM、詞表投影和提交核心的細分。Thor 單輪分解和 B200、Thor 吞吐表只當背景，不當新版收益證據。
