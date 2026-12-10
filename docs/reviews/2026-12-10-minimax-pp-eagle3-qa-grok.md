我先按你指定的順序讀報告與補丁入口，再對照釘住的 SGLang 原始碼，只做唯讀審查。

報告與補丁入口已讀完。接下來對照 SGLang 裡 PP 驗證、MiniMax 輔助特徵與 EAGLE3 worker 的實際接線。

驗證門檻只放行非多層 EAGLE。我接著看 PP relay、輔助特徵打包，以及圖捕捉緩衝區怎麼接這些張量。

這個實驗該走的是原生 PP 代理張量接力，讓尾段仍用 `EAGLEWorkerV2.verify` 做目標驗證。它現在過不了啟動門檻，而且就算把 EAGLE3 放進窄例外，rank 0 的輔助特徵也不會進圖、也不會按 EAGLE3 的層號對上。不該改驗證，也不該未經驗證就收下草稿。

## 啟動門檻

`check_pipeline_parallel_compat` 在看 `SGLANG_ENABLE_PP_SPEC` 之前就要求演算法恰好是非多層 `EAGLE`。`EAGLE3` 到不了後面那個窄例外。

```242:249:/tmp/ax-minimax-win-20261210/source/arg_groups/validation_hook.py
    elif cfg.speculative_algorithm is not None:
        assert (
            cfg.speculative_algorithm.upper() == "EAGLE"
            and not cfg.enable_multi_layer_eagle
        ), (
            "Pipeline parallelism currently only supports EAGLE "
            "(non-multi-layer) speculative decoding"
        )
```

同一個函式把 `DSPARK` 和 `DFLASH` 綁在 prefill 解耦上，並拒絕 `SGLANG_ENABLE_PP_SPEC`。借用這兩個演算法來取得 `dspark_hidden_states` 槽，會同時違反「不解耦、仍是 EAGLE3」的閘門，而且驗證路徑會換成另一套。原生註解寫明，這條聚合接力只帶 EAGLE 形狀的樹，並且只由 `EAGLEWorkerV2` 在尾段起草。例外應加在這個斷言上，並重申既有限制：`disaggregation_mode=null`、非 adaptive、無 attention DP、無 routed-experts。TP1、topk 1、無 CP 要另加，現有檢查沒有涵蓋。

## 輔助特徵在 rank 0 被丟掉

MiniMax 的 setter 在非尾段直接返回，`capture_aux_hidden_states` 維持 false，`layers_to_capture` 維持空。

```1070:1083:/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py
    def set_eagle3_layers_to_capture(self, layer_ids: Optional[list[int]] = None):
        if not get_parallel().pp_group.is_last_rank:
            return

        self.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [
                2,
                num_layers // 2,
                num_layers - 3,
            ]  # Specific layers for EAGLE3 support
        else:
            self.model.layers_to_capture = [val + 1 for val in layer_ids]
```

就算在 rank 0 填了層號，模型仍在組輔助清單之後、把清單交出去之前返回 PP 代理。

```1010:1018:/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py
        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        hidden_states = residual_batch.final_norm(
            hidden_states, forward_batch, self.norm, skip_empty=True
        )

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states
```

捕捉點是該層 attention 邊界的輸入，不是層輸出。草稿 config 裡的 id 必須維持 `+1`。少加 1 時，最後一維仍是 3072，`fc` 不會報錯，但欄位會整層偏掉。

`can_run_tbo` 為真時走 `model_forward_stages`，這條路徑根本不讀 `layers_to_capture`。PP 已禁止 overlap schedule；若 TBO 仍打開，尾段自己的層也會丟。

可對照的原生接法是 Kimi：非首段把已收到的 `dspark_hidden_states` 放進清單最前，非尾段再把本段特徵 cat 進同一個 key。MiniMax 沒有 `get_pp_proxy_dspark_hidden_size`。`resolve_pp_proxy_dspark_hidden_size` 因此回 0，圖輸入緩衝區不會建立這個槽。重放時只複製緩衝區裡已有的 key，多出來的 key 被悄悄跳過：

```1644:1647:/tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py
                for k, v in pp_proxy_tensors.tensors.items():
                    buf = self.buffers.pp_proxy_tensors.get(k)
                    if buf is not None:  # skip markers like __msg_type__
                        buf[: v.shape[0]].copy_(v)
```

尾段的 `fc` 權重是 `hidden_size_in * num_aux`。少一欄會在 matmul 直接失敗；這比補零好。不要為了讓形狀通過而對真實請求補零。

## 列對齊

代理裡的 `hidden_states` 與 `residual`，以及尾段本地捕捉，必須是同一次 forward 的同一列序：prefill 是該 chunk 的全部 token，verify 是每個請求 `draft_token_num` 列。`EagleDraftExtendInput` 寫明 decode 是 `(bs * num_draft_tokens, hidden)`，prefill 是 `(extend_num_tokens, hidden)`。

Prefill 起草延伸會把 `input_ids` 左移一格，但隱藏狀態仍對齊移位前的列。只在某一側改成每請求最後一列，`fc` 的列數會和 token 數錯開。

特徵順序必須是草稿 `eagle_aux_hidden_state_layer_ids` 的順序：rank 0 依層號 cat 成前綴，尾段把這一整塊接在自己的清單之前，再沿最後一維 cat。`AuxHiddenStatePacker.append` 會把它寫進下一個寬度為 H 的槽，不能拿來接這塊已打包的前綴。`resolve_aux_hidden_states_width` 對非 DFlash 家族直接回 0，EAGLE3 也拿不到那個打包輸出緩衝。

PP 重建的 verify 輸入把 `capture_hidden_mode` 設成 `None`。這是既有 EAGLE PP 行為，驗證入口必須仍要求完整列。若改成 `LAST`，draft extend 會少掉未接受的樹節點。

啟動時用 `+1` 之後的全域層號斷言：至少一個 id 小於尾段 `start_layer`，且個數等於 `LlamaModel.num_aux_hidden_states`（config 沒寫 layer ids 時預設 3）。三層剛好都落在尾段時，這次實驗根本沒測到接力。

## 圖的形狀與生命期

Thor 上已測到的加速來自 decode 圖重放，不是來自 AX kernel。輔助特徵若在圖裡 `clone` 或 `torch.cat` 出新儲存，捕捉會失敗，或重放退回 eager，速度就不再能和 17.31 / 40.26 tok/s 那一列比較。

尾段的槽必須在 `configure_aux_hidden_state_capture` 之後、`DecodeInputBuffers.create` 之前就定寬，寬度是「落在尾段 `start_layer` 之前的捕捉數 × 3072」。rank 0 不分配輸入槽。rank 0 要另有一塊圖內穩定輸出，forward 結束後再交給 proxy send。非同步 send 不能和下一輪重放共用這塊緩衝，否則前綴會被寫壞。

`BaseRunner._alloc_dummy_decode_buffers` 的代理只有 `hidden_states`、`residual` 和可選的 `topk_indices`，沒有 `dspark_hidden_states`。捕捉若依「key 是否存在」分支，dummy 路徑會把「沒有前綴」烤進圖。dummy 列可以是零，但那只代表圖的填充列；真實列缺前綴時應在 logits 之前直接失敗。

Prefill 圖用另一組 `PrefillInputBuffers`，而且首段不分配代理。這次若 prefill 維持 eager、只有 decode 走圖，也要把 eager 尾段的同一條 prepend 走完，否則第一個 verify 的草稿狀態是錯的。

## 取樣與驗證邊界

尾段草稿只在最後一個 PP rank 建立。`verify` 呼叫的是 `run_eagle_verify`，接受長度、bonus token 和下一輪鏈都從這裡出來，再由 `spec_accept_lens`、`spec_next_chain`、`spec_next_parents`、`spec_next_top_scores` 接力。前面的 rank 用這份鏈重建同一棵驗證樹，不看輔助特徵。

因此輔助特徵只影響草稿提案。驗證仍是目標 logits。greedy、topk 1 時，草稿被拒也不會改寫已接受的 token。答案可以和無投機的目標一致，同時接受長度接近 1。速度必須和接受長度一起報，不能只看 tok/s。

不要改這條驗證，也不要在未比對目標 token 的情況下收下草稿。後者會讓完整回答比較失去意義。

`d2t` 若在 safetensors 裡，`LlamaForCausalLMEagle3.load_weights` 會做成 `hot_token_id`，草稿 id 在進驗證前被映射。卡片上的 200064 不足以證明沒有這張表。有表時應走既有 scatter，而不是改成不映射的 argmax。沒有表、且 `draft_vocab_size` 為空時，會把目標 `lm_head` 載進草稿；這仍是 EAGLE3 的原有分支。

Prefill 的最後一個 chunk 在 `SGLANG_ENABLE_PP_SPEC` 下寫入的是退化鏈：bonus 加上零草稿，那些草稿會被拒絕。這是 `scheduler_pp_mixin.py` 裡 `_pp_spec_rebuild_verify_input` 的既有契約，不是這次接力的失敗。第一個 decode step 不要算進接受率，也不要為了填掉它而跳過驗證。

輸出字典裡的 `draft_hidden_states` 是草稿延伸之後的草稿隱藏狀態，寬度是草稿 H，不是三段目標特徵。退化鏈那條路徑也不會把它帶進下一輪驗證。前綴必須在目標 forward 的代理裡，而不是事後塞進這個輸出槽。

## 建議的約束測試

用同一批 token、TP1 與 TP1/PP2 各跑一次目標 prefill 和一次 verify。尾段 `fc` 的輸入應與 TP1 的三段 cat 逐欄一致，列數分別等於 chunk token 數和 `bs * draft_token_num`。拿掉 rank 0 的發送時，尾段應在 logits 之前失敗，而不是帶著零前綴跑完。

再重放已捕捉的 bs=1 與 bs=4 decode 圖：真實列必須等於 rank 0 的捕捉，填充列可以是 dummy。比較對象是關閉投機、同一檢查點、同一取樣的完整回答，並另報接受長度。回答一致只說明驗證沒有改寫目標 token；速度只有在圖仍是重放、且接受長度高於 1 時才能算到這條接力上。
