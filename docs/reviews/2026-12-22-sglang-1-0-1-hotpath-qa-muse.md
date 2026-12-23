共5項。Q1、Q3查過無問題。

- [重][Q2][已在原始碼證實] `ax-engine-sglang/ax_engine_sglang/ax_chain.py:272-286`、`policy.py:17-27`：`tree_round`只擋`grammar`、`return_logprob`，未擋`return_sampling_mask`。觸發：單一greedy請求帶mask且樹開啟。錯誤：樹走`v101/speculative/eagle_worker_common.py:653`的`run_eagle_verify`，全檔無`sampling_mask`，回應靜默缺mask；鏈在`v101/speculative/dflash_worker_v2.py:4170-4178`會建。修正：`tree_round`加`not batch.return_sampling_mask`。驗證：單請求mask測試看欄位有無。
- [重][Q4][已在原始碼證實] `ax_chain.py:720-722`、`v101/speculative/dflash_worker_v2.py:1499-1508,1088`：窄draft取樣器重用主寬`self._fused_select`（`gamma=B-1`）。觸發：SM100啟用fused且`AX_CHAIN_DRAFT_WIDTHS`有`W<B`。錯誤：形狀錯或靜默錯draft；沒有把握是哪種，需GPU看。修正：每`W`重建fused或窄取樣器傳`None`。驗證：SM100跑`W<B`比對draft tokens。
- [中][Q5][推測] `v101/managers/scheduler.py:4074-4087`：`min_p`拒絕僅`isinstance(...,SpeculativeAlgorithm)`，`TreeSpec`是`CustomSpecAlgo`故放行。觸發：任何`min_p>0`。錯誤：推測鏈忽略`min_p`致錯分布，或退greedy警告；未在副本看到`accept_sampling`的`min_p`處理。修正：插件補`min_p`拒絕。驗證：送`min_p`看拒絕與否。
- [中][Q5][推測] `ax-engine-sglang/ax_engine_sglang/plugin.py:55-61`、`v101/speculative/spec_info.py:236-251`：`create_future_map`被委派，`FutureMap`存的是`DFLASH`而非`TreeSpec`。觸發：恆定。錯誤：若按名或身分分派則靜默錯，否則僅標錯名；`FutureMap`源碼不在副本，沒有把握。修正：此方法不委派。驗證：印`future_map`的算法名。
- [輕][Q4/Q6][已在原始碼證實] `ax-engine-sglang/ax_engine_sglang/worker_gen.py:67-83`、`v101/speculative/dflash_worker_v2.py:2217-2223`：`_check_buffers`只查兩個`_ensure_*`，漏`_draft_probs_buf(cap,gamma,vocab)`、`_fused_select`等。觸發：寬度切換加取樣。錯誤：前者靠realloc正確但每次切換重配大緩衝，後者如上。修正：擴大檢查或分寬保存。驗證：切換寬度跑取樣看重配與正確性。
- [輕][Q6][推測] `ax_chain.py:297-303,795-814`：`captured_req_width`、`topk`用`hasattr`/`getattr`靜默跳過；`model_executor`與attention不在副本，無法證實1.0.1是否更名。修正：改明確檢查並報錯。驗證：印是否找到。

Q1：`tree_worker_generated.py:1814-1881`窄後`bind_verify`、`positions`、`iteration_ids`、`adjust`、`accept`、`commit`、`sampling_mask`皆`wid`，`record_accept`的`accept_lens-1`正確。Q3：`ax_lattice.py:67-75`沿用`_resolve_rows`故槽位正確；超容量時`draft_out.can_run_graph`為假，`ax_chain.py:839-853`退回鏈。
