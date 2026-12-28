"""Launch the SGLang language-model server with the AX plugin enabled, check a launch, or fetch prebuilt kernels."""

import argparse
from importlib import util
import os
from pathlib import Path
import subprocess
import sys

from . import __version__


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Run ax-engine-sglang serve MODEL [SGLang server flags]. "
                                "Add --ax-auto [dflash2|tendem] to fill in the drafter and speculative flags "
                                "for Qwen3.8-27B. "
                                "Run ax-engine-sglang doctor MODEL [flags] to check a launch without loading weights. "
                                "Run ax-engine-sglang download-kernels once after an install to shorten the first start."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("command", nargs="?", choices=["serve", "doctor", "download-kernels"],
                        help="serve: start serving a model; doctor: report whether a launch is supported; "
                             "download-kernels: install the prebuilt FlashInfer kernels for this GPU")
    parser.add_argument("server_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    if args.command == "download-kernels":
        raise SystemExit(download_kernels(args.server_args))
    from .auto import AutoLaunchError, describe, expand

    try:
        launch = expand(args.server_args, os.environ)
    except AutoLaunchError as error:
        raise SystemExit(f"ax-engine-sglang: {error}") from None
    if launch.added:
        os.environ.update(launch.env)
        print(describe(launch), file=sys.stderr, flush=True)
    if args.command == "doctor":
        from .doctor import main as doctor

        raise SystemExit(doctor(launch.argv))
    return serve(launch.argv)


def download_kernels(argv):
    """Install FlashInfer's prebuilt kernels for this GPU. FlashInfer picks the packages that match its own
    version, PyTorch's CUDA build and the GPU; `--sm sm120` names a GPU that is not in this machine."""
    if util.find_spec("flashinfer") is None:
        raise SystemExit("ax-engine-sglang: FlashInfer is missing. Install ax-engine-sglang with its dependencies.")
    return subprocess.run([sys.executable, "-m", "flashinfer", "install-jit-cache-wheel", "--mode", "minimal",
                           *argv]).returncode


def serve(argv):
    if argv and not argv[0].startswith("-"):
        argv = ["--model-path", argv[0], *argv[1:]]

    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + (
        os.environ.get("PATH") or os.defpath)

    # SGLang loads all discovered plugins when the allowlist is empty.
    selection = os.environ.get("SGLANG_PLUGINS")
    if selection and "ax-engine" not in {name.strip() for name in selection.split(",")}:
        os.environ["SGLANG_PLUGINS"] = f"{selection},ax-engine"

    try:
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree
    except ModuleNotFoundError as error:
        if error.name != "sglang":
            raise
        raise SystemExit(
            "SGLang is missing. Install ax-engine-sglang with its dependencies "
            "or use a CUDA-enabled SGLang environment."
        ) from None

    if argv in (["--help"], ["-h"]):
        prepare_server_args(argv)
        return

    try:
        load_plugins()
        plugin = sys.modules.get("ax_engine_sglang.plugin")
        if plugin is None or not plugin._registered:
            raise SystemExit("The AX Engine SGLang plugin failed to load. Check the SGLang startup logs.")
        run_server(prepare_server_args(argv))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
