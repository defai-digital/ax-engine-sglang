"""Load the Tendem mixed BF16/NVFP4 DFlash2 drafter for tree and chain verification."""
from functools import wraps
import logging
from typing import Mapping

from .compat import patch_attribute

PAIRING_SCHEMA = "tendem-pairing-v1"
PAIRING_REASON = "the drafter's tendem.json pairing record"


def pairing_block_size(record) -> int | None:
    """The draft block the drafter was trained and measured with, from its pairing record."""
    if not isinstance(record, Mapping):
        return None
    try:
        value = (record.get("serve") or {})["speculative_num_draft_tokens"]
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            return None
        block = int(value)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None
    return block if block > 0 else None


def pairing_notes(record, model_path=None, revision=None) -> list[str]:
    """Advisories of a pairing record: an unmeasured target and the runtime requirements.

    A mismatch is a note, not an error: the drafter may serve another pack, it was not measured
    with it. The revision is compared only when the target is the repository the record names;
    a local directory carries no revision."""
    if not isinstance(record, Mapping):
        return []
    notes = []
    target = record.get("target")
    target = target if isinstance(target, Mapping) else {}
    repo, pinned = target.get("repo"), target.get("revision")
    if repo and model_path and model_path != repo:
        notes.append(f"{PAIRING_REASON} was measured with target {repo}, not {model_path}")
    elif repo and pinned and model_path == repo:
        if revision and revision != pinned:
            notes.append(f"{PAIRING_REASON} pins target revision {pinned}, the launch names {revision}")
        elif not revision:
            notes.append(f"{PAIRING_REASON} measured target revision {pinned}; "
                         "the launch names no revision (not checked)")
    requires = record.get("requires")
    for entry in requires if isinstance(requires, (list, tuple)) else ():
        notes.append(f"pairing record requirement: {entry}")
    return notes


def is_tendem_nvfp4(metadata) -> bool:
    return (isinstance(metadata, dict) and metadata.get("quant_algo") == "NVFP4"
            and metadata.get("producer") == {"name": "ax-tendem nvfp4_drafter.py, axquant.nvfp4 RTN"})


def enable_tendem_quantization(draft_class):
    """Keep layer names so ModelOpt excludes BF16 attention when loading the NVFP4 MLPs."""
    if getattr(draft_class, "supports_quantization", None) is not False:
        return
    original = draft_class.__init__
    if getattr(original, "_ax_tendem_quantization", False):
        return

    @wraps(original)
    def init(self, config, quant_config=None, prefix=""):
        if is_tendem_nvfp4(getattr(config, "quantization_config", None)):
            if quant_config is None:
                raise ValueError("AX Tendem NVFP4 drafter requires the ModelOpt FP4 quantization config")
            self.supports_quantization = True
            logging.getLogger(__name__).info("Loading the AX Tendem NVFP4 DFlash2 drafter with quantized MLPs")
        original(self, config, quant_config=quant_config, prefix=prefix)

    init._ax_tendem_quantization = True
    patch_attribute(draft_class, "__init__", init)


def install():
    from sglang.srt.models import dflash

    enable_tendem_quantization(getattr(dflash, "DFlash2DraftModel", None))
