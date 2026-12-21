"""Compatibility checks and reversible startup patches to upstream Python objects."""
import __future__
from contextlib import contextmanager
from contextvars import ContextVar
import importlib
import inspect
import sys
import textwrap


TESTED_SGLANG = ("1.0.0",)
TENDEM_BF16_SGLANG = "1.0.0"
QWEN4_DAY0_SGLANG = "0.5.24.dev1+gcd1dc28"
QWEN4_MTP3_SGLANG = QWEN4_DAY0_SGLANG
_missing = object()
_active: ContextVar[object] = ContextVar("ax_engine_sglang_patches", default=None)


class PatchSet:
    def __init__(self):
        self.undo = []

    def attribute(self, target, name, value):
        # Preserve inherited descriptors by deleting the override on rollback.
        old = vars(target).get(name, _missing)
        setattr(target, name, value)
        self.undo.append((target, name, old, False))

    def item(self, target, name, value):
        self.undo.append((target, name, target.get(name, _missing), True))
        target[name] = value

    def rollback(self):
        for target, name, old, mapping in reversed(self.undo):
            if mapping:
                if old is _missing:
                    target.pop(name, None)
                else:
                    target[name] = old
            elif old is _missing:
                delattr(target, name)
            else:
                setattr(target, name, old)
        self.undo.clear()


@contextmanager
def installation():
    existing = _active.get()
    if existing is not None:
        yield existing
        return
    patches = PatchSet()
    token = _active.set(patches)
    try:
        yield patches
    except BaseException:
        patches.rollback()
        raise
    finally:
        _active.reset(token)


def patch_attribute(target, name, value):
    patches = _active.get()
    if patches is None:
        setattr(target, name, value)
    else:
        patches.attribute(target, name, value)


def patch_item(target, name, value):
    patches = _active.get()
    if patches is None:
        target[name] = value
    else:
        patches.item(target, name, value)


def already_installed(module, flag="_installed"):
    """Whether this patch module finished install() and kept that flag."""
    return bool(getattr(module, flag, False))


def mark_installed(module, flag="_installed"):
    """Record a finished install on the active patch set.

    When ``installation()`` is active, rollback clears the flag with the other
    patches, so a failed startup can retry. Without that scope,
    ``patch_attribute`` writes the flag directly and leaves earlier patches in
    place. Call this only after the install body has succeeded. A return that
    means "not applicable" must happen before this call.
    """
    patch_attribute(module, flag, True)


def mixed_selector_version(replay: bool) -> str:
    """The two selector paths use different upstream sampling batch implementations."""
    return "1.0.0" if replay else QWEN4_DAY0_SGLANG


def check_sglang(config):
    version = getattr(importlib.import_module("sglang"), "__version__", "?")
    if config.thor_bf16_tiles and version != QWEN4_DAY0_SGLANG:
        raise RuntimeError(f"AX_THOR_BF16_TILES=1 requires SGLang {QWEN4_DAY0_SGLANG}, found {version}")
    if config.tendem_bf16_tiles and version != TENDEM_BF16_SGLANG:
        raise RuntimeError(f"AX_TENDEM_BF16_TILES=1 requires SGLang {TENDEM_BF16_SGLANG}, found {version}")
    if config.dflash_mixed_greedy:
        expected = mixed_selector_version(config.gdn_chain_replay)
        if version != expected:
            raise RuntimeError(f"AX_DFLASH_MIXED_GREEDY=1 requires SGLang {expected}, found {version}")
    if config.dflash_draft_vocab and config.qwen4_stable_hc and version != QWEN4_DAY0_SGLANG:
        raise RuntimeError(f"Qwen4 AX_DFLASH_DRAFT_VOCAB=1 requires SGLang {QWEN4_DAY0_SGLANG}, found {version}")
    if config.qwen4_mtp3:
        if version != QWEN4_MTP3_SGLANG:
            raise RuntimeError(f"AX_QWEN4_MTP3=1 requires SGLang {QWEN4_MTP3_SGLANG}; found {version}")
        return version
    if version.split("+")[0] not in TESTED_SGLANG and not config.allow_untested_sglang:
        raise RuntimeError(
            f"ax-engine-sglang: untested SGLang {version}; tested: {', '.join(TESTED_SGLANG)}. "
            "Port and validate the hooks, or explicitly set AX_ALLOW_UNTESTED_SGLANG=1."
        )
    return version


def rebuild_function(cls, name, edits, *, feature):
    """Compile a version-checked replacement without changing the live class."""
    fn = getattr(cls, name)
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new, count in edits:
        found = src.count(old)
        if found != count:
            raise RuntimeError(f"ax-engine {feature}: {cls.__name__}.{name} has {found} matches "
                               f"for {old!r}, expected {count} (SGLang changed?)")
        src = src.replace(old, new)
    mod = sys.modules[fn.__module__]
    ns = {}
    filename = f"<ax-engine {feature} {fn.__module__}.{cls.__name__}.{name}>"
    flags = fn.__code__.co_flags & __future__.annotations.compiler_flag
    exec(compile(src, filename, "exec", flags=flags, dont_inherit=True), mod.__dict__, ns)
    new_fn = ns[name]
    new_fn.__qualname__ = fn.__qualname__
    return new_fn
