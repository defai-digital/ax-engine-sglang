我先按指定順序讀文件，只做設計審查，不改檔、不啟動測試、也不連 Thor 主機。

設計方向正確，但現在這兩個腳本還不能直接產出可比較的結果。單機重跑有對上凍結的 Tendem 客戶端與 Qwen4 的 128-token 流程，QSFP 測試也有把管理路由留在原處、把空閒鏈路和 PP2 自動回歸分開。缺的是三道必須失敗即停的關卡：跨主機平均、實際網卡歸屬，以及工件身分。

## 發現

1. **QSFP 臂在網卡沒被證實時仍會留下吞吐數字。** `run_pp` 把 NCCL 設成精確介面（Docker 的 `NCCL_SOCKET_IFNAME==mgbe0_0` 會把值設成 `=mgbe0_0`，這是 NCCL 的精確比對寫法），Gloo 與 `--dist-init-addr` 也指向該介面的位址。`isolated_link` 只在 QSFP 上暫時加上 `198.18.17.0/30`，不改管理介面的位址或預設路由。可是 bootstrap 字串和位元組計數只被寫進 JSON，確認失敗一樣當成該臂成功。計數也只讀預定的那張網卡，所以流量若改走 `enP2p1s0`，QSFP 計數可以是零，結果仍標成 `qsfp`。主機是否空出來只看 `docker ps`；1.0.0 重跑是主機上的 Python，不會被這道檢查看到。

```210:212:benchmarks/sglang/bench_thor_qsfp.py
        data["nccl_socket_confirmed"] = all(
            f"Bootstrap : Using {interface}:" in (run / f"rank{i}.log").read_text()
            for i in range(2))
        return data
```

補救：兩條臂都要在 rank log 看到該介面的 bootstrap，而且計時窗內兩台主機的 `rx_bytes` 與 `tx_bytes` 都以這張網卡為主、另一張接近閒置，否則整臂標失敗、不留 tok/s。`network` 階段的 iperf 也對兩張網卡做同樣的計數核對。開始前兩台都不得有容器或 SGLang 行程；結束時刪除測試位址並 `docker rm`。

2. **跨主機平均規則沒有落地，失敗車道仍會留下可被拿去平均的數字。** 凍結 Tendem 的定義是每個並行度把 6,144 個輸出 token 除以兩次 pass 的牆鐘時間，再對兩台主機做等權平均。Qwen4 公布值則是兩次 pass 的中位數，而且當初兩台的 stock 路線不同，所以沒有平均。這個重跑腳本兩種統計都寫進 `summary.json`，一條車道失敗後仍繼續跑下一條，`passes.json` 還會留下半成品。`stock-nvfp4` 若再被載入器拒絕，那是啟動失敗，不是 0 tok/s。

```233:240:benchmarks/sglang/bench_thor_v1_refresh.py
    return {
        str(clients): {
            "passes": len(rows),
            "median_output_tok_s": median(row["tok_s"] for row in rows),
            "pooled_output_tok_s": sum(req["tokens"] for row in rows for req in row["requests"]) /
            sum(row["wall_s"] for row in rows),
        }
        for clients, rows in sorted(groups.items())
    }
```

補救：另寫一個只讀結果目錄的彙總。一條車道要兩台都是 `status=complete`、prompt SHA、argv、套件版本與 server_info 一致，才取等權平均。Tendem 用 `pooled_output_tok_s`，Qwen4 用 `median_output_tok_s`。標題比較只做共用 BF16 drafter 的 `stock-bf16` 對 `ax-bf16`。NVFP4 drafter、vLLM、TensorRT Edge-LLM，以及 README 裡那張單機 block-8、C1–C8 表，都分開列。兩台還要記錄相同的 120 W 電源模式；啟動前記錄可用記憶體，並只在兩台解析出的 KV pool 一致時才平均，因為 `--mem-fraction-static` 用的是啟動當下的剩餘統一記憶體。

3. **重跑沒有鎖住凍結工件的身分。** 版本檢查只要求套件版號字串是 `1.0.0`，沒有 AX 原始碼修訂，也沒有權重 SHA。凍結研究的目標是 `319f741c…`，BF16 drafter 是 `b5e582a9…`，NVFP4 drafter 是 `e63a4d21…`，prompt receipt 是 `2b5502ab…`。PP2 預設映像是另一個 digest，而且 `results.json` 不記錄映像、`/server_info` 或實際計時的索引。那次客戶端只用每個 family 的前三則、共 8 則 prompt、64 token，CUDA graph 關閉；prompt SHA 卻是整份檔案。樹的形狀也只明確鎖了 chain width、`AX_BTREE_NODES_BY_BATCH=2:16` 和 `AX_TREE_TEMP=1.55`，`FC1_TREE_N`、`AX_LATTICE`、`AX_BTREE` 與 GDN replay 仍靠 1.0.0 預設值。

補救：車道開始前核對上述 SHA 與約定的 AX git 修訂，不一致就拒絕啟動。AX 車道把凍結樹形狀寫進環境，並要 server log 或 server_info 對得上才算完成。PP2 的 JSON 寫上映像 digest、`pp_size=2`、沒有 speculative algorithm、計時索引與 `output_tokens: 64`。

一次完整的雙主機 1.0.0 重跑，只能支持「兩台都成功、且 BF16 drafter 與 prompt、啟動參數相同」的等權平均；PP2 A/B 只能說明這次 socket-only、eager 的自動回歸在單一 QSFP 通道上是否快過管理網路。它不能推出 TCP goodput 會加快解碼、不支持把 QSFP 重刷成 4×25GbE，也不能把 Integrated DFlash 或 AX GDN Replay 當成 PP2 配置，更不能取代 README 的 1.0.0 單機表、Edge-LLM/vLLM 列，或 2026-11-19 在 2.5GbE 上的 MTP 數字。
