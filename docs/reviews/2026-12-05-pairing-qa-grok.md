我先對未提交的 diff 做唯讀審查，對照 issue #4 的四項驗收，再核對 launch 路徑與 `tendem.json` 讀取行為。

Diff 已對上 issue 條文。接著核對 `plan()` 的各條 launch 路徑，以及 `read_json` 在沒有 pairing record 時會不會多打一次 hub。

上游 `0.5.23` 的 DFLASH 解析已對上。我再用一段唯讀程式確認 alias 與非物件 `tendem.json` 的實際行為。

主路徑符合 issue #4。沒有帶 draft-token flag 的 `FC1_DFLASH_TREE` launch 會用 pairing record 的 16，旗標與矛盾的 `FC1_DRAFT_BLOCK` 仍照舊。Commit 前要修一處：只設 `--speculative-dflash-block-size` 時，tree 的 `FC1_DRAFT_BLOCK` 仍跟 record，已指名的 block 會被改掉。非物件的 `tendem.json` 也會讓 `plan()` 丟出 `AttributeError`。

我用 Python 3.12 對目前的 `plan()` 做了探針。沒有重跑整套 519。SGLang 0.5.23 的 `speculative_hook.py` 是從該 tag 讀的。

## A. 驗收

1. **Block 預設、旗標優先、launch note：主旗標成立，alias 不成立。** 兩個 flag 都空、又不是 parity 或 verified 時，tree 與原生 `DFLASH` 會把 `serve.speculative_num_draft_tokens` 宣告成 `speculative_num_draft_tokens`。Tree 推導在 `dflash_config.block_size` 之前讀 record，所以 `FC1_DRAFT_BLOCK` 跟著它；與 config 的 8 不同時會有 note。明示的 `--speculative-num-draft-tokens` 不寫入 `result.args`，`FC1_DRAFT_BLOCK` 跟旗標，矛盾的環境變數走原本的 mismatch error。
2. **Target 是 note。** `target.repo` 不同就記一筆。Revision 只在 `model_path` 等於該 repo、而且 launch 有帶 `--revision` 時比較。Doctor 把同一份 notes 放進 `derived.notes`，測試裡 `errors` 是空的。沒帶 `--revision` 的一行 launch 不會提 pin `319f741c…`；實作註解是故意不解析 hub 上的預設 revision。
3. **`requires` 在讀權重前印出。** 條目進 `plan()` 的 notes，`resolve()` 在 resolution hook 裡經 `describe()` 打到 stderr，早於 scheduler 載入權重。空 list 不印。
4. **沒有 record、未知 schema：成立。** `read_json` 缺檔或讀不到就回 `None`，block 回到 `dflash_config`。Schema 不是 `tendem-pairing-v1` 會先 note 再把 record 當成沒有。合法 JSON 但不是 object（例如陣列）會在 `pairing.get` 崩潰，見 D。

## B. 兩條數字會不會分叉

`FC1_TREE64=1`（tree 預設）時，worker 的 draft 長度是 `FC1_DRAFT_BLOCK`。`TreeSpec.handle_server_args` 之後把 `speculative_num_draft_tokens` 改成 `FC1_TREE_N`，`speculative_num_steps` 是 `draft_block - 1`。這和今天明示 `--speculative-num-draft-tokens 16` 相同。上游 `_handle_dflash` 只在 resolved 的 `speculative_num_draft_tokens` 仍是 `None` 時才從 checkpoint 推 block。Hook 先宣告 16，原生 handler 不會把它改回 8。`FC1_TREE64=0` 時 worker 用的就是這次宣告的 16。

| 路線 | 結果 |
|---|---|
| Tree，含 `AX_TREE=0` 的 chain | Arg 與 `FC1_DRAFT_BLOCK` 都是 record（或明示的 `--speculative-num-draft-tokens`） |
| tree64 | Env 是 draft block；arg 稍後被改成 node 數。與現有設計一致 |
| 原生 `DFLASH`（非 Qwen4） | 只宣告 arg。`FC1_DRAFT_BLOCK` 不設。Config 的 8 不會蓋掉 16 |
| Qwen4 `DFLASH` | 在宣告之前就 return。Block 仍走 `dflash_config` 與既有的 width-four 規則。Target 與 `requires` 的 note 仍會印 |
| Replay | `_plan_gdn_chain_replay` 只看 raw flag。Record 16、沒帶旗標，仍是「需要 `--speculative-num-draft-tokens` 8 或 16」。不會悄悄打開實驗性的 width 16。Auto-replay 用同一道檢查，沒帶旗標也不會因此打開 |
| Parity / verified | 兩處都跳過 record。Verified 仍拿 raw flag 對 `VERIFIED_BLOCK` |
| `AX_AUTO_DEFAULTS=0` | 一般 `resolve()` 在讀檔前就返回。`plan()` 也不宣告 block、在 `FC1` 推導前返回。Doctor 若直接呼叫 `plan()`，仍會附上 target/`requires` note |

只有 alias 會讓兩邊不一致。探針：`speculative_dflash_block_size=8`、record 16、config 8。`result.args` 沒有 `speculative_num_draft_tokens`，`FC1_DRAFT_BLOCK` 是 `16`，note 還寫 drafting 16 from the record。宣告處已把這個 alias 當成明示旗標，tree 推導沒有。上游 `_handle_dflash` 會把 alias 抄進 `speculative_num_draft_tokens`，tree64 再把它改成 node 數，worker 卻 draft 16。這會改掉一條已經指定 block 的 launch。

`server_args_error` 在 `tree64` 時用 `config.draft_block`，所以 doctor 不會因為 alias 是 8、`FC1_DRAFT_BLOCK` 是 16 而報錯。

## C. `read_json`

沒有「沒有 record 就啟動失敗」的路徑。本地目錄只做 `is_dir` 與 `is_file`，沒有 hub。Repo id 每次 `resolve()` 多一次 `hf_hub_download`；`_ax_defaults_resolved` 讓後面的 MoE 與 speculative hook 不再讀。404、離線、權限錯誤都進既有的 `except Exception`，回 `None`。Qwen4 的 `graph_hook` 會呼叫 `resolve()`，那條路徑也會抓一次。`resolve_attention()` 不讀 `tendem.json`；attention 選擇不看 draft block。

壞掉的 JSON 與缺檔一樣是安靜的 `None`，於是又回到 block 8，而且沒有 note。這符合 brief 寫的 unreadable 行為，也是這次要修的靜默 fallback 還留著的一種。

## D. 該不該擋

要修再 commit：

- Tree 推導要跟宣告處一樣，先看 `speculative_dflash_block_size`，再看 record，再看 `dflash_config`。補一個「只設 alias 8、record 16、`FC1_DRAFT_BLOCK` 必須是 8」的測試。
- `plan()` 對非 `dict` 的 record 要當成未知內容：note 之後忽略。現在 `["not","a","dict"]` 是 `AttributeError`。`pairing_block_size` 與 `pairing_notes` 的 `except` 沒有 `AttributeError`，`target` 若是字串也會在 `.get` 崩潰。

不擋：

- Replay 繼續要求明示旗標。值得加一個測試把這條鎖住，避免以後把 record 算進 width gate、悄悄打開 width 16。
- 原生 `DFLASH` 得到 16 且不設 `FC1_DRAFT_BLOCK`；Qwen4 不改 block。都沒有測試，程式路徑是對的。
- `README.md` 的 launch-defaults 表仍寫 `FC1_DRAFT_BLOCK` 來自旗標，否則 `dflash_config.block_size`。下面那段 pairing 說明是對的，表本身會讓人以為 8 還是預設。
- `requires` 若是字串，會逐字元印 note。
- 沒有測試 `resolve()` 真的向 `load` 要 `tendem.json`。Doctor 的假 `load` 蓋到了 doctor 那條。
