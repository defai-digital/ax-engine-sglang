#!/usr/bin/env bash
set -euo pipefail

: "${GPU:?Set GPU to b200 or h200}"
: "${WHEEL:?Set WHEEL to the wheel under test}"
TARGET=${TARGET:-RadixArk/Qwen3.8-27B-NVFP4}
TARGET_REVISION=${TARGET_REVISION:-319f741cce68d7914884900c138a1fbb70a42f30}
DRAFT=${DRAFT:-incoai/Qwen3.8-27B-DFlash2}
DRAFT_REVISION=${DRAFT_REVISION:-015e795645c74b1a0eeef3b570031fb62e769bc5}
ROOT=${RUNNER_TEMP:-/tmp}
WORK=$(mktemp -d "$ROOT/ax-gpu-wheel-smoke-$GPU.XXXXXX")
WHEEL=$(realpath "$WHEEL")
# A local model directory may be named relative to the caller's directory; the script changes directory below.
if [[ -d "$TARGET" ]]; then TARGET=$(realpath "$TARGET"); fi
if [[ -d "$DRAFT" ]]; then DRAFT=$(realpath "$DRAFT"); fi
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SERVER_PID=""

if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "work-dir=$WORK" >> "$GITHUB_OUTPUT"
fi

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        sleep 5
        kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -rf -- "$WORK/venv" "$WORK/models" "$WORK/cache" "$WORK/home" "$WORK/hf"
}
trap cleanup EXIT

case "$GPU" in
    b200)
        CHAIN_ATTN=trtllm_mha
        FP4_BACKEND=flashinfer_cutedsl
        DRAFT_ATTN=(--speculative-draft-attention-backend trtllm_mha)
        ;;
    h200)
        CHAIN_ATTN=fa3
        FP4_BACKEND=marlin
        DRAFT_ATTN=()
        ;;
    *)
        echo "Unsupported GPU: $GPU" >&2
        exit 2
        ;;
esac

unset PYTHONPATH HF_HUB_OFFLINE
export HOME="$WORK/home"
export XDG_CACHE_HOME="$WORK/cache"
export HF_HOME="$WORK/hf"
export SGLANG_CACHE_DIR="$WORK/cache/sglang"
export TRITON_CACHE_DIR="$WORK/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$WORK/cache/torchinductor"
export FLASHINFER_CACHE_DIR="$WORK/cache/flashinfer"
export FLASHINFER_WORKSPACE_BASE="$WORK/cache/flashinfer-workspace"
export CUDA_CACHE_PATH="$WORK/cache/cuda"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HOME" "$HF_HOME" "$SGLANG_CACHE_DIR" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$CUDA_CACHE_PATH"
cd "$WORK"

python -m venv "$WORK/venv"
VENV="$WORK/venv/bin"
export PATH="$VENV:$PATH"
# SGLang is tested with PyTorch's CUDA 13.4 build, which PyPI does not carry.
"$VENV/python" -m pip install --no-cache-dir --timeout 120 --retries 5 \
    --extra-index-url https://download.pytorch.org/whl/cu134 "$WHEEL" 'torch==2.15.0+cu134'
if [[ "$GPU" == h200 ]]; then
    "$VENV/python" -m pip install --no-cache-dir --timeout 120 --retries 5 --no-deps humming-kernels==0.1.20
fi

if [[ -d "$TARGET" ]]; then
    TARGET_PATH=$(realpath "$TARGET")
else
    TARGET_PATH="$WORK/models/target"
    "$VENV/hf" download "$TARGET" --revision "$TARGET_REVISION" --local-dir "$TARGET_PATH"
fi
if [[ -d "$DRAFT" ]]; then
    DRAFT_PATH=$(realpath "$DRAFT")
else
    DRAFT_PATH="$WORK/models/draft"
    "$VENV/hf" download "$DRAFT" --revision "$DRAFT_REVISION" --local-dir "$DRAFT_PATH"
fi
export HF_HUB_OFFLINE=1

"$VENV/python" - <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
import ax_engine_sglang

package = Path(ax_engine_sglang.__file__).resolve()
assert package.is_file() and package.is_relative_to(Path(sys.prefix).resolve()), package
print("installed AX:", package)
print("installed SGLang:", version("sglang"))
print("installed FlashInfer:", version("flashinfer-python"))
PY

PACKAGE_DIR=$("$VENV/python" -c 'from pathlib import Path; import ax_engine_sglang; print(Path(ax_engine_sglang.__file__).parent)')
export PYTHONPATH="$PACKAGE_DIR"
for NODES in 16 32; do
    AX_LATTICE=1 FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_FUSED=1 FC1_TREE_N="$NODES" \
        FC1_DRAFT_BLOCK=16 AX_BTREE=8 "$VENV/python" "$SCRIPT_DIR/../../ax-engine-sglang/tests/gpu_btree_kernels.py"
done
unset PYTHONPATH

# Kernel and graph checks without model weights: a port error stops here instead of after two server starts.
"$VENV/python" "$SCRIPT_DIR/../../ax-engine-sglang/tests/gpu_dflash_sampling_check.py"
"$VENV/python" "$SCRIPT_DIR/../../ax-engine-sglang/tests/gpu_gdn_prefill_graph.py"

free_port() {
    "$VENV/python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

stop_server() {
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 60); do
        kill -0 -- "-$SERVER_PID" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
}

# The documented launch, with nothing but the derived defaults, for both drafters. 1.0.0 shipped with
# an SM100 default that stopped this start, and the explicit launch below does not cover the defaults.
for FAMILY in dflash2 tendem; do
    DRAFT_FLAGS=()
    if [[ "$FAMILY" == dflash2 ]]; then DRAFT_FLAGS=(--speculative-draft-model-path "$DRAFT_PATH"); fi
    PORT=$(free_port)
    HF_HUB_OFFLINE=0 setsid "$VENV/ax-engine-sglang" serve "$TARGET_PATH" --ax-auto "$FAMILY" \
        "${DRAFT_FLAGS[@]}" --host 127.0.0.1 --port "$PORT" > "$WORK/server-auto-$FAMILY.log" 2>&1 &
    SERVER_PID=$!
    "$VENV/python" "$SCRIPT_DIR/gpu_wheel_smoke.py" --auto \
        --base "http://127.0.0.1:$PORT" --model-path "$TARGET_PATH" --server-pid "$SERVER_PID" \
        --server-log "$WORK/server-auto-$FAMILY.log" --summary "$WORK/summary-auto-$FAMILY.json"
    stop_server
done

export SGLANG_PLUGINS=ax-engine
export AX_TREE=1
export AX_LATTICE=1
export AX_GDN_LAYERS=48
export AX_GDN_HEADS=48
export AX_FAST=1
export AX_GDN_CHAIN_REPLAY=1
export AX_CHAIN_ATTN="$CHAIN_ATTN"
export AX_CHAIN_WIDTH=8
export AX_CHAIN_GRAPH_WIDTHS=8
export AX_CHAIN_DRAFT_WIDTHS=8
export AX_SSM_POSITIONS=8
export AX_BTREE=8
export AX_BTREE_NODES_BY_BATCH=2:32,3:16
export AX_ROUND_DUMP="$WORK/rounds.jsonl"
export FC1_TREE64=1
export FC1_BRANCH_PILOT=1
export FC1_OURS=1
export FC1_FUSED=1
export FC1_COMPILE_BUILD=1
export FC1_TREE_N=32
export FC1_DRAFT_BLOCK=16

PORT=$(free_port)
setsid "$VENV/ax-engine-sglang" serve "$TARGET_PATH" \
    --host 127.0.0.1 --port "$PORT" \
    --speculative-algorithm FC1_DFLASH_TREE \
    --speculative-draft-model-path "$DRAFT_PATH" \
    --speculative-num-draft-tokens 16 \
    --max-running-requests 8 --cuda-graph-max-bs-decode 8 \
    --context-length 4096 --max-total-tokens 16384 --mem-fraction-static 0.90 \
    --chunked-prefill-size 8192 --disable-radix-cache --disable-flashinfer-autotune \
    --random-seed 42 --skip-server-warmup --attention-backend triton \
    --fp4-gemm-backend "$FP4_BACKEND" "${DRAFT_ATTN[@]}" > "$WORK/server.log" 2>&1 &
SERVER_PID=$!

"$VENV/python" "$SCRIPT_DIR/gpu_wheel_smoke.py" \
    --base "http://127.0.0.1:$PORT" --model-path "$TARGET_PATH" --server-pid "$SERVER_PID" \
    --rounds "$WORK/rounds.jsonl" --server-log "$WORK/server.log" --summary "$WORK/summary.json"
echo "GPU wheel smoke passed: $WORK"
