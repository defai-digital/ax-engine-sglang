#!/usr/bin/env bash
# Install AX Engine for SGLang into a virtual environment and check it.
#   bash scripts/install.sh [VENV]        (default: .venv in the current directory)
# Installs this checkout. Set AX_VERSION=1.2.0 to install that release from PyPI instead.
# Set PYTHON to choose the interpreter. An existing VENV is reused.
set -euo pipefail

VENV=${1:-.venv}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
fail() { echo "install: $*" >&2; exit 1; }

[[ "$(uname -s)" == Linux ]] || fail "SGLang's CUDA runtime needs Linux, this is $(uname -s)"
command -v nvidia-smi > /dev/null || fail "nvidia-smi not found: install an NVIDIA driver that supports CUDA 13"

supported() { "$1" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 12))' 2> /dev/null; }
if [[ -x "$VENV/bin/python" ]]; then
    supported "$VENV/bin/python" || fail "$VENV does not use Python 3.11 or 3.12: name another directory"
else
    [[ ! -e "$VENV" ]] || fail "$VENV exists and is not a virtual environment"
    python=""
    for candidate in ${PYTHON:+"$PYTHON"} python3.12 python3.11 python3; do
        if supported "$candidate"; then python=$candidate; break; fi
    done
    if [[ -n "$python" ]]; then
        "$python" -m venv "$VENV" || fail "could not create $VENV (on Debian or Ubuntu install the python3-venv package)"
    elif command -v uv > /dev/null; then
        uv venv --seed --python 3.12 "$VENV"
    else
        fail "Python 3.11 or 3.12 not found: install one, or install uv"
    fi
fi

if [[ -n "${AX_VERSION:-}" ]]; then
    # Releases before 1.1.0 pin another SGLang and PyTorch.
    [[ "$AX_VERSION" != 0.* && "$AX_VERSION" != 1.0.* ]] || fail "AX_VERSION=$AX_VERSION needs its own dependencies: run python -m pip install ax-engine-sglang==$AX_VERSION"
    package="ax-engine-sglang==$AX_VERSION"
else
    package="$ROOT/ax-engine-sglang"
fi
CUDA_INDEX=https://download.pytorch.org/whl/cu134
TORCH_BUILD=torch==2.15.0+cu134
FLASHINFER_BUILD=flashinfer_python[cu13]==0.7.7
printf -v repair '%q -m pip install --force-reinstall --extra-index-url %q %q %q' \
    "$VENV/bin/python" "$CUDA_INDEX" "$TORCH_BUILD" "$FLASHINFER_BUILD"
# The public version pin in SGLang also accepts a previously installed CUDA 13.2 wheel.
"$VENV/bin/python" -m pip install --extra-index-url "$CUDA_INDEX" "$package" "$TORCH_BUILD"
if ! "$VENV/bin/python" - <<'PY'
from importlib.metadata import version
import torch

installed = torch.__version__, torch.version.cuda, version("flashinfer-python")
expected = "2.15.0+cu134", "13.4", "0.7.7"
print(f"torch {installed[0]}, CUDA {installed[1]}, FlashInfer {installed[2]}")
raise SystemExit(installed != expected)
PY
then
    fail "expected torch 2.15.0+cu134, CUDA 13.4 and FlashInfer 0.7.7. Run: $repair"
fi
"$VENV/bin/ax-engine-sglang" --version

cat <<NEXT

Installed in $VENV. Check a launch without loading weights, then serve it:

  $VENV/bin/ax-engine-sglang doctor RadixArk/Qwen3.8-27B-NVFP4 --ax-auto
  $VENV/bin/ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto

Use --ax-auto tendem for the Tendem drafter.
NEXT
