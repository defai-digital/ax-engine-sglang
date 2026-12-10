### 結論（Verdict）

**有條件通過（建議先修補歸因與重現性缺口後再執行）。**
整體實驗設計將單機 1.0.0 刷新（[bench_thor_v1_refresh.py](../../benchmarks/sglang/bench_thor_v1_refresh.py)）與雙機網路／PP2 煙霧測試（[bench_thor_qsfp.py](../../benchmarks/sglang/bench_thor_qsfp.py)）清楚分離，並保留管理路由不變、不將啟動拒絕當作效能數據，方向正確；但目前腳本在 **PP2 網路路徑真實歸因**、**單機 1.0.0 原始碼修訂版與跨主機等權平均強制門檻**、以及 **Jetson Thor 統一記憶體／環境紀錄** 上仍有可影響判讀的缺口。

---

### 優先發現與具體補救措施（Prioritized Findings）

#### 1. [P0 — 網路路徑歸因與量測公平性] `bench_thor_qsfp.py` 僅檢查 NCCL Bootstrap 且固定關閉 CUDA Graph
* **檔案參照**：
  * [bench_thor_qsfp.py#L121](../../benchmarks/sglang/bench_thor_qsfp.py#L121)（`--disable-cuda-graph`）
  * [bench_thor_qsfp.py#L129-L131](../../benchmarks/sglang/bench_thor_qsfp.py#L129-L131)（`NCCL_SOCKET_IFNAME=={interface}`、`GLOO_SOCKET_IFNAME={interface}`）
  * [bench_thor_qsfp.py#L195-L212](../../benchmarks/sglang/bench_thor_qsfp.py#L195-L212)（`interface_bytes` 與 `nccl_socket_confirmed`）
  * [bench_thor_qsfp.py#L244-L250](../../benchmarks/sglang/bench_thor_qsfp.py#L244-L250)（僅檢查 `docker ps -q` 與固定 `management` → `qsfp` 順序）
* **問題說明**：
  1. `nccl_socket_confirmed` 僅驗證日誌出現 `Bootstrap : Using {interface}:`，無法確認實際張量通訊的 `NET/Socket` 資料通道確實走目標網卡；同時 `interface_bytes` 只讀取選定介面的 `rx_bytes`/`tx_bytes`，未同步檢查非目標介面是否出現流量洩漏（且 `management` 介面計數器會混入 SSH 與容器日誌串流流量）。
  2. PP2 A/B 固定傳入 `--disable-cuda-graph`，在每步解碼增加 eager-mode launch 開銷，會稀釋 2.5 GbE 與 QSFP 之間的延遲佔比；且測試永遠先跑 `management` 再跑 `qsfp`，未對熱降頻做順序對照。
  3. 保留檢查僅呼叫 `docker ps -q`，無法攔截主機上非容器化的 GPU／網路常駐程式（如 [2026-11-19-jetson-thor.md#L26](../../docs/reports/2026-11-19-jetson-thor.md#L26) 曾提到的共置服務）。
* **具體補救**：
  * 在 `run_pp` 同時解析 `rank*.log` 中的 `NET/Socket` 資料通道綁定紀錄，並在每次 PP2 執行前後**同時**記錄 `management` 與 `qsfp` 兩張網卡的 `rx_bytes`/`tx_bytes` 差值，確認非目標介面無 PP2 流量洩漏。
  * 確認 SGLang 1.0.0 PP2 是否支援 CUDA Graph；若必須關閉，應在報告中明列 eager 開銷並維持雙路徑相同設定，同時記錄執行前後的 GPU 時脈／溫度或採用交替順序（如 ABBA）。
  * 在保留主機前加入非容器 GPU 程序檢查，並在測試完成後確實釋放兩台主機。

#### 2. [P1 — 跨主機公平性與固定版本] `bench_thor_v1_refresh.py` 缺少雙主機等權平均門檻與 AX 原始碼修訂版固定驗證
* **檔案參照**：
  * [bench_thor_v1_refresh.py#L23-L25](../../benchmarks/sglang/bench_thor_v1_refresh.py#L23-L25)（`VERSIONS`、`LANES`）
  * [bench_thor_v1_refresh.py#L48-L55](../../benchmarks/sglang/bench_thor_v1_refresh.py#L48-L55)（`installed_versions()`）
  * [bench_thor_v1_refresh.py#L244-L298](../../benchmarks/sglang/bench_thor_v1_refresh.py#L244-L298)（單機 `run_lane`）
  * [results/jetson_thor_tendem/REPORT.md#L81-L87](../../results/jetson_thor_tendem/REPORT.md#L81-L87) 與 [README.md#L815-L845](../../README.md#L815-L845)（歷史車道相容性與雙主機平均規則）
* **問題說明**：
  1. `installed_versions()` 只比對 `sglang==1.0.0` 與 `ax-engine-sglang==1.0.0` 的套件版號字串，未記錄 `ax-engine-sglang` 的 Git commit SHA、working tree 乾淨狀態或 wheel 雜湊，無法保證兩台 Thor 使用同一固定原始碼修訂版。
  2. 腳本僅做單機執行，缺乏跨主機彙整／稽核機制來強制執行「僅兩台主機皆成功且設定一致的車道才計算等權平均」，也未驗證目標與 BF16 drafter checkpoint 的修訂版／SHA-256，存在誤將失敗啟動（如 `stock-nvfp4` 拒絕載入或 `qwen4-stock` 異常）、不同量化或不同工作負載（例如 [README.md#L225-L240](../../README.md#L225-L240) 的 1.0.0 C1–C8 跑法）混比的風險。
* **具體補救**：
  * 在 `installed_versions()` 與 `run.json` 中寫入 `ax-engine-sglang` 的 Git commit SHA 與 dirty 狀態（或安裝來源 `direct_url.json`／wheel SHA-256），以及 `--tendem-*`／`--qwen4-*` checkpoint 目錄修訂資訊。
  * 新增唯讀彙整檢查，比對 `Thor-01` 與 `Thor-02` 的 `versions`、Git SHA、`prompt_sha256` 與 `expected_server_info`，僅對兩機皆 `status == "complete"` 且一致的車道計算等權平均（`BF16` drafter 與同 checkpoint 對照），將任何啟動拒絕單獨標示為不相容事件而非效能數據。

#### 3. [P2 — 可重現性] 未檢查或記錄 Jetson Thor 統一記憶體狀態、電源模式與 PP2 容器內軟體資訊
* **檔案參照**：
  * [bench_thor_v1_refresh.py#L75](../../benchmarks/sglang/bench_thor_v1_refresh.py#L75)（`--mem-fraction-static` `0.60` / `0.85`）
  * [bench_thor_qsfp.py#L117](../../benchmarks/sglang/bench_thor_qsfp.py#L117)（`--mem-fraction-static 0.7`）
  * [docs/reports/2026-11-19-jetson-thor.md#L16-L28](../../docs/reports/2026-11-19-jetson-thor.md#L16-L28), [#L212-L218](../../docs/reports/2026-11-19-jetson-thor.md#L212-L218)
* **問題說明**：
  Jetson Thor 的 `--mem-fraction-static` 依啟動時可用統一記憶體（不含 page cache）計算；目前兩支腳本都未檢查或記錄主機 `120 W` 電源模式、啟動前可用記憶體與 page cache 清理狀態，且 `bench_thor_qsfp.py` 未將容器內的 `sglang`/PyTorch/NCCL 版本、`/server_info` 及實際 PP 層切分保存至輸出目錄。
* **具體補救**：
  * 在兩支腳本的 preflight 記錄電源模式（`nvpmodel`）、L4T／驅動版本與 `/proc/meminfo` 可用記憶體，並在單機刷新前保持一致的記憶體清理流程。
  * 讓 `bench_thor_qsfp.py` 在每次 `run_pp` 保存 `launch.json`（含容器內套件版本與模型修訂資訊）與 `/server_info` 快照。

---

### 證據邊界總結（What the Evidence Would and Would Not Establish）

這組測試若依上述修訂執行，**能證明**在固定 SGLang 1.0.0 與 AX 1.0.0 修訂版下、兩台 Thor 各自單機運行相同冷凍工作負載與同 checkpoint BF16 drafter 的再現性與雙機平均加速比，以及單一獨立 QSFP 路徑相較閒置 2.5 GbE 管理路徑在該套 Socket-only PP2 自回歸基準上的實際延遲／吞吐差異；但**不能證明**跨不同推論引擎、不同量化或不同提示詞集合的等效替代比較，也不能證明僅憑更高的裸 TCP goodput 就必然加速 PP2 自回歸解碼，更不能將單機的 Integrated DFlash 或 AX GDN Replay 推論為 PP2 組態的表現。
