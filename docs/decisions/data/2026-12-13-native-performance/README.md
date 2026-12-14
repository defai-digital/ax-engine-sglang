# 主機端微基準與既有 GPU 追蹤重算

[返回效能評審](../../2026-12-13-native-performance.md)。基準版本為 `194721900035`。
下列兩個實驗相互獨立。第一個在 Mac 上計時，第二個唯讀分析既有 NVIDIA 資料。

## Python 與 Rust

在 Apple M2 Ultra、macOS arm64、CPython 3.12.13、NumPy 2.5.4、
rustc 1.98.0 和 PyO3 0.29.3 release 模式下執行。每組先暖機 1,000 次，
然後打亂三種實作的次序，取 11 組每次呼叫平均耗時的中位數。
策略每組 100,000 次，建表每組 10,000 次。亂數種子為 42。單位均為微秒。

| 合成輸入 | 目前做法 | 簡化 Python | Rust，含 Python 呼叫 |
|---|---:|---:|---:|
| 選路及節點數，1 筆 | 0.733 | 0.057 | 0.054 |
| 同上，2 筆 | 1.421 | 0.058 | 0.054 |
| 同上，4 筆 | 1.386 | 0.057 | 0.054 |
| 同上，8 筆 | 1.334 | 0.058 | 0.054 |
| GDN 主機表，1 × 128 tokens | 9.602 | 3.068 | 0.173 |
| GDN 主機表，8 × 64 tokens | 9.807 | 3.309 | 0.247 |

- 策略基線取自 [tree_round](../../../../ax-engine-sglang/ax_engine_sglang/ax_chain.py#L271)，直接呼叫
  [policy.py](../../../../ax-engine-sglang/ax_engine_sglang/policy.py#L17) 的規則。輸入已拆成純量。
  固定貪婪樹、最多八筆、節點表 `2:32,4:16`、擷取大小 1 至 8。兩個候選都先算好節點數，
  0 表示走 chain。未測量 SGLang 物件存取、控制器、實際 GPU 建樹或整輪解碼。
  兩種查表實作只差幾奈秒，無法據此排名。
- 建表基線含 [host_tables 與回填](../../../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L72)。
  兩個候選直接覆寫同型別、同大小的預配置輸出，固定 512-token bucket、8 個序列、
  每區塊 8 個 token、填充值 −1。Rust 包含 Python list 轉換與輸出緩衝區借用。
  省下的時間同時包含減少 NumPy 暫存陣列的效果，不含鎖頁、傳輸或重播。
- 以下 Bash 片段在儲存庫根目錄執行，使用有 NumPy 的 Python 及已快取 PyO3 的 Cargo。
  只在新的暫存目錄編譯，無需安裝外掛或模型。腳本比對 160 個選路案例和 1,030 個建表案例。

```bash
set -euo pipefail
work="$(mktemp -d)"
mkdir -p "$work/src"
cat > "$work/Cargo.toml" <<'TOML'
[package]
name = "ax_host_probe"
version = "0.0.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib"]

[dependencies]
pyo3 = "=0.29.3"
TOML
cat > "$work/src/lib.rs" <<'RS'
#[pyo3::pymodule]
mod ax_host_probe {
    use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};

    // Frozen AX_TREE=1, AX_BTREE=8, FC1_TREE_N=32, tree_sampling off.
    // nodes is populated once using round_nodes, including graph padding.
    #[pyfunction]
    fn route(
        nodes: &[u8],
        n: usize,
        grammar: bool,
        logprobs: bool,
        custom: bool,
        greedy: bool,
    ) -> u8 {
        if grammar || logprobs || custom || !greedy {
            0
        } else {
            nodes.get(n).copied().unwrap_or(0)
        }
    }

    // Synthetic prefill table, matching the CPU tests (block_m=8, pad=-1).
    #[pyfunction]
    fn pack(py: Python<'_>, lens: Vec<usize>, host: PyBuffer<i32>) -> PyResult<()> {
        let invalid = || PyValueError::new_err("invalid table or lengths");
        let out = host.as_mut_slice(py).ok_or_else(invalid)?;
        const CAP: usize = 8;
        const BUCKET: usize = 512;
        const M: usize = 8;
        if out.len() != CAP + 2 + 2 * (BUCKET / M + CAP)
            || lens.len() > CAP
            || lens.iter().any(|&n| n > BUCKET)
            || lens.iter().sum::<usize>() > BUCKET
        {
            return Err(invalid());
        }
        let mut total = 0;
        let mut pos = CAP + 1;
        out[0].set(0);
        for i in 0..CAP {
            let len = lens.get(i).copied().unwrap_or(0);
            total += len;
            out[1 + i].set(total as i32);
            for block in 0..len.div_ceil(M) {
                out[pos].set(i as i32);
                out[pos + 1].set(block as i32);
                pos += 2;
            }
        }
        while pos < out.len() - 1 {
            out[pos].set(-1);
            out[pos + 1].set(0);
            pos += 2;
        }
        out[pos].set(total as i32);
        Ok(())
    }
}
RS
cat > "$work/probe.py" <<'PY'
import itertools
import random
import statistics
import timeit
import numpy as np
from ax_engine_sglang.config import PluginConfig
from ax_engine_sglang.policy import RoundFeatures, use_tree, use_btree, round_nodes
from ax_engine_sglang.ax_gdn_prefill_graph import GDNPrefillGraphMetadata
from ax_host_probe import route, pack

cfg = PluginConfig(tree=True, btree=8, tree_nodes=32, btree_nodes_table=((2, 32), (4, 16)))
sizes = tuple(range(1, 9))
nodes = bytes([0] + [round_nodes(cfg, n, sizes) for n in sizes])
rng = random.Random(42)
def current(n, grammar, logprobs, custom, greedy):
    if not cfg.tree or not (n == 1 or 2 <= n <= cfg.btree) or grammar or logprobs:
        return 0
    rule = use_tree if n == 1 else use_btree
    if not rule(cfg, RoundFeatures(requests=n, grammar=grammar, logprobs=logprobs,
                                  custom_processor=custom, greedy=greedy, min_p=False)):
        return 0
    return round_nodes(cfg, n, sizes)

def lookup(nodes, n, grammar, logprobs, custom, greedy):
    if grammar or logprobs or custom or not greedy or n >= len(nodes):
        return 0
    return nodes[n]

m = GDNPrefillGraphMetadata.__new__(GDNPrefillGraphMetadata)
m.num_tokens, m.max_seqs, m.block_m, m.pad_slot_id, m.np = 512, 8, 8, -1, np
m.max_conv_blocks = m.num_tokens // m.block_m + m.max_seqs
out = np.zeros(m.max_seqs + 2 * m.max_conv_blocks + 2, dtype=np.int32)
v = memoryview(out)
def pack_py(lens, v):
    total = 0
    v[0] = 0
    pos = 9
    for i in range(8):
        n = lens[i] if i < len(lens) else 0
        total += n
        v[1 + i] = total
        for block in range((n + 7) // 8):
            v[pos] = i
            v[pos + 1] = block
            pos += 2
    for j in range(pos, len(v) - 1, 2):
        v[j] = -1
        v[j + 1] = 0
    v[-1] = total

for n in range(10):
    for flags in itertools.product((False, True), repeat=4):
        assert current(n, *flags) == lookup(nodes, n, *flags) == route(nodes, n, *flags)
examples = [[128], [64]*8, [0]*8, [], [512], [9,1,16]]
for _ in range(1024):
    bs = rng.randint(1, 8)
    ii = sorted([0] + [rng.randint(0, 512) for _ in range(bs)])
    examples.append([b-a for a,b in zip(ii,ii[1:])])
for lens in examples:
    expected = m.host_tables(lens)
    out.fill(-999)
    pack(lens, out)
    np.testing.assert_array_equal(expected, out)
    out.fill(-999)
    pack_py(lens, v)
    np.testing.assert_array_equal(expected, out)
print('ok: 160 route cases,',len(examples),'table cases',flush=True)

def measure(title, statements, count):
    samples = {s: [] for s in statements}
    timers = {s: timeit.Timer(s, globals=globals()) for s in statements}
    for t in timers.values():
        t.timeit(1000)
    for r in range(11):
        order = list(statements)
        rng.shuffle(order)
        for s in order:
            samples[s].append(timers[s].timeit(count)*1e6/count)
    for s, t in samples.items():
        print(title,s,'median us',round(statistics.median(t),5),'min/max',round(min(t),5),round(max(t),5),flush=True)

for n in [1, 2, 4, 8]:
    measure(f'bs={n}', ['current(n,False, False, False, True)',
                        'lookup(nodes, n, False, False, False, True)',
                        'route(nodes, n, False, False, False, True)'],100000)
for lens in [[128],[64]*8]:
    measure(f'lens={lens}', ['out[:] = m.host_tables(lens)', 'pack_py(lens, v)', 'pack(lens, out)'],10000)
PY
(
    export PYO3_PYTHON="$(python -c 'import sys; print(sys.executable)')"
    export PYO3_BUILD_EXTENSION_MODULE=1
    suffix=so
    if [[ "$(uname -s)" == Darwin ]]; then
        export RUSTFLAGS='-C link-arg=-undefined -C link-arg=dynamic_lookup'
        suffix=dylib
    fi
    export CARGO_TARGET_DIR="$work/target"
    cargo build --offline --release --manifest-path "$work/Cargo.toml"
    ln -s "$work/target/release/libax_host_probe.$suffix" "$work/ax_host_probe.so"
    PYTHONPATH="$PWD/ax-engine-sglang" "$PYO3_PYTHON" "$work/probe.py"
)
```

## RTX 5090 草稿執行區間

使用 [Qwen4 啟動差異實驗](../../../../results/qwen4_rtx5090_restart_variation/REPORT.md#separate-nsight-systems-capture)
與 [MoE CUTLASS 對照](../../../../results/qwen4_rtx5090_moe/REPORT.md#kernel-identity)
的本機 Nsight Systems 匯出檔。`nvtx.csv` 和 `decode.sqlite` 沒有納入 Git。
每份資料來自單一 GPU。先合併所有 stream 的 kernel、memcpy、memset 區間，
再從每個草稿 forward 的投影範圍扣除覆蓋時間。另取投影開始到對應 CPU
執行緒呼叫 `cudaGraphLaunch` 前的相同指標。兩項取中位數，後者是前者的子集。
沒有記錄到上述三類活動的時間包含發射、相依、排程及量測成本，尚未歸因至 Python。

| 來源 | 草稿區間數 | 投影區間 ms | 未覆蓋 ms | 其中，graph 呼叫前 ms |
|---|---:|---:|---:|---:|
| AUTO，C1 | 116 | 2.105 | 0.958 | 0.899 |
| AUTO，C4 | 31 | 2.154 | 0.970 | 0.903 |
| CUTLASS，C4 | 31 | 2.174 | 0.993 | 0.929 |

下列程式限這批單行前言的匯出檔。每個草稿區間恰好包含同一執行緒的一次 graph 呼叫，
並以 correlation ID 核對其第一個 GPU kernel。C1、C4 分別為一個和四個並行用戶端。

```python
import bisect
import csv
from pathlib import Path
import sqlite3
from statistics import median


def covered_intervals(db):
    tables = ("KERNEL", "MEMCPY", "MEMSET")
    query = " UNION ALL ".join(
        f"SELECT start, end FROM CUPTI_ACTIVITY_KIND_{kind}" for kind in tables
    )
    spans = []
    for start, end in db.execute(query + " ORDER BY start, end"):
        if end <= start:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return spans


def uncovered(spans, start, end):
    if end <= start:
        return 0
    ns = end - start
    index = max(0, bisect.bisect_left(spans, (start,)) - 1)
    for i in range(index, len(spans)):
        left, right = spans[i]
        if left >= end:
            break
        ns -= max(0, min(end, right) - max(start, left))
    assert 0 <= ns <= end - start
    return ns


def analyze(root):
    with (root / "nvtx.csv").open(newline="") as f:
        next(f)  # These exports have one status line before the CSV header.
        windows = [r for r in csv.DictReader(f) if r["Name"] == ":fwd.draft.TARGET_VERIFY"]
    uri = (root / "decode.sqlite").resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        assert db.execute("SELECT COUNT(DISTINCT deviceId) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0] == 1
        spans = covered_intervals(db)
        launches = list(db.execute("""
            SELECT r.start, r.globalTid, r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id = r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
        """))
        first = dict(db.execute("""
            SELECT correlationId, MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE graphNodeId IS NOT NULL GROUP BY correlationId
        """))
    finally:
        db.close()
    rows = []
    for r in windows:
        cpu = int(r["Orig Start (ns)"])
        stop = cpu + int(r["Orig Duration (ns)"])
        gpu = int(r["Projected Start (ns)"])
        end = gpu + int(r["Projected Duration (ns)"])
        # One process in each capture. globalTid stores the thread ID in its low bits.
        matches = [(t, cid) for t, tid, cid in launches
                   if cpu <= t < stop and tid % (1 << 24) == int(r["TID"])]
        assert len(matches) == 1
        t, cid = matches[0]
        assert gpu <= first[cid] < end and t <= first[cid]
        rows.append((end - gpu, uncovered(spans, gpu, end), uncovered(spans, gpu, min(t, end))))
    assert rows
    print(root, len(rows), *(round(median(col) / 1e6, 6) for col in zip(*rows)))


base = Path("results/qwen4_rtx5090_restart_variation/nsys")
for root in (base / "c1", base / "c4", Path("results/qwen4_rtx5090_moe/nsys-cutlass")):
    analyze(root)
```
