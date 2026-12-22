"""Launch the SGLang language-model server with the AX plugin enabled, or check a launch."""

import argparse
import os
from pathlib import Path
import sys

from . import __version__


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Run ax-engine-sglang serve MODEL [SGLang server flags]. "
                                "Add --ax-auto [dflash2|tendem] to fill in the drafter and speculative flags "
                                "for Qwen3.8-27B. "
                                "Run ax-engine-sglang doctor MODEL [flags] to check a launch without loading weights."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("command", nargs="?", choices=["serve", "doctor"],
                        help="serve: start serving a model; doctor: report whether a launch is supported")
    parser.add_argument("server_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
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
