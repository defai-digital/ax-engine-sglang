"""Select per-node-count GDN tree metadata during graph capture and replay."""
import sys

from ax_engine_sglang.compat import already_installed, installation, mark_installed, patch_attribute
from ax_engine_sglang.config import get_config
from ax_engine_sglang.runtime import current_runtime

_installed = False


def select_metadata_buffers(backend, spec_info):
    if spec_info is None:
        return
    import torch

    nodes = spec_info.draft_token_num
    store = backend.__dict__.setdefault("_ax_btree_graph_buffers", {})
    for name in ("retrieve_next_token_list", "retrieve_next_sibling_list", "retrieve_parent_token_list"):
        values = getattr(backend, name)
        for index, saved in enumerate(values):
            store.setdefault((name, index, saved.shape[1]), saved)
            if saved.shape[1] == nodes:
                continue
            key = name, index, nodes
            if key not in store:
                store[key] = torch.zeros((index + 1, nodes), dtype=saved.dtype, device=saved.device)
            values[index] = store[key]
    saved = backend.cached_cuda_graph_verify_query_start_loc
    if saved is not None:
        # The buffer in place and its node count. Reading the count from the tensor waits for the GPU,
        # so that happens once per buffer SGLang allocates, not every round.
        held = store.get("verify_query_start_loc")
        if held is None or held[0] is not saved:
            held = saved, int(saved[1] - saved[0])
            store.setdefault(("verify_query_start_loc", held[1]), saved)
        if held[1] != nodes:
            key = "verify_query_start_loc", nodes
            if key not in store:
                count = len(backend.retrieve_next_token_list)
                store[key] = torch.arange(0, count * nodes + 1, step=nodes, dtype=saved.dtype, device=saved.device)
            held = store[key], nodes
            backend.cached_cuda_graph_verify_query_start_loc = held[0]
        store["verify_query_start_loc"] = held


def install():
    if already_installed(sys.modules[__name__]):
        return
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    original = GDNAttnBackend.init_forward_metadata_out_graph

    def metadata(self, forward_batch, in_capture=False):
        if current_runtime().kind in ("tree", "btree") and get_config().btree_nodes_table:
            select_metadata_buffers(self, forward_batch.spec_info)
        return original(self, forward_batch, in_capture=in_capture)

    with installation():
        patch_attribute(GDNAttnBackend, "init_forward_metadata_out_graph", metadata)
        mark_installed(sys.modules[__name__])
