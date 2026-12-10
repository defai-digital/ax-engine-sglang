"""AX Draft proposal model and its SGLang compatibility gate."""

import json
from pathlib import Path
import sys

from .compat import already_installed, check_sglang
from .config import get_config

_installed = False
_installed_directory = None


class ProposalModel:
    """Run the independent AX checkpoint. Each depth scores a compact vocabulary."""

    def __init__(self, directory, target, device):
        import torch
        from safetensors.torch import load_file

        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        self.depth = config["depth"]
        self.hidden_size = config["hidden_size"]
        vocabulary = config["vocabulary"]
        if (config["version"] != 1 or self.depth != 7 or self.hidden_size != target.hidden_size
                or config["target_vocab_size"] != target.vocab_size
                or len(vocabulary) < 4 or len(set(vocabulary)) != len(vocabulary)
                or min(vocabulary) < 0 or max(vocabulary) >= target.vocab_size):
            raise ValueError("invalid AX Draft checkpoint for the target")
        width, size, rank = config["width"], len(vocabulary), config["rank"]
        if min(width, rank) < 1:
            raise ValueError("invalid AX Draft dimensions")
        self.rank_scale = rank ** -0.5
        shapes = {
            "context.weight": (width, self.hidden_size), "anchor.weight": (size + 1, width),
            "mix.weight": (width, width), "mix.bias": (width,), "depth": (self.depth, width),
            "output.weight": (size, width), "output.bias": (size,),
            "parent.weight": (size, rank), "child": (size, rank),
        }
        tensors = load_file(directory / "model.safetensors")
        for name, shape in shapes.items():
            if name not in tensors or tensors[name].shape != shape or tensors[name].dtype != torch.float32:
                raise ValueError(f"invalid AX Draft tensor {name}")
        self.weights = {name: tensors[name].to(device) for name in shapes}
        self.vocabulary = torch.tensor(vocabulary, device=device)
        self.classes = torch.full((target.vocab_size,), size, dtype=torch.long, device=device)
        self.classes[self.vocabulary] = torch.arange(size, device=device)
        self.select_chain = None
        if self.vocabulary.is_cuda and torch.version.hip is None:
            from .ax_draft_kernels import select_chain

            self.select_chain = select_chain

    def __call__(self, hidden, anchor, depth=None):
        import torch
        from torch.nn import functional as F

        w = self.weights
        depth = self.depth if depth is None else depth
        normalized = F.rms_norm(hidden.float(), (self.hidden_size,), eps=1e-5)
        shared = F.linear(normalized, w["context.weight"]) + w["anchor.weight"][self.classes[anchor]]
        shared = shared + F.silu(F.linear(shared, w["mix.weight"], w["mix.bias"]))
        queries = F.silu(shared[:, None, :] + w["depth"][:depth])
        logits = F.linear(queries, w["output.weight"], w["output.bias"])
        if depth == 1:
            return self.vocabulary[logits.argmax(dim=-1)]
        # Select each position conditioned on the actual proposed parent.
        # The parallel logits and all shortlist edges are computed only once.
        scores, candidates = logits.topk(min(8, self.vocabulary.numel()), dim=-1)
        parent = w["parent.weight"][candidates[:, :-1]]
        child = w["child"][candidates[:, 1:]]
        edges = (parent @ child.transpose(-1, -2)) * self.rank_scale
        if self.select_chain is not None:
            return self.select_chain(scores, candidates, edges, self.vocabulary)
        picks = [scores[:, 0].argmax(-1)]
        lanes = torch.arange(anchor.numel(), device=anchor.device)
        for position in range(1, depth):
            picks.append((scores[:, position] + edges[lanes, position - 1, picks[-1]]).argmax(-1))
        selected = torch.gather(candidates, 2, torch.stack(picks, dim=1).unsqueeze(-1)).squeeze(-1)
        return self.vocabulary[selected]


def install(directory):
    module = sys.modules[__name__]
    if already_installed(module):
        recorded = getattr(module, "_installed_directory", None)
        if recorded != directory:
            raise RuntimeError(f"AX Draft is already installed from {recorded}; refusing {directory}")
        return
    check_sglang(get_config())
    raise RuntimeError(
        "AX_DRAFT_MODEL is not supported on SGLang 1.0.0; its worker integration still targets "
        "SGLang 0.5.23. Use a DFlash2 drafter instead."
    )
