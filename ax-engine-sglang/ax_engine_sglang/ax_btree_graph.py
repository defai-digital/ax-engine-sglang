"""Select per-node-count GDN tree metadata during graph capture and replay."""
from ax_engine_sglang.compat import patch_attribute
from ax_engine_sglang.config import get_config
from ax_engine_sglang.runtime import current_runtime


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
        store.setdefault(("verify_query_start_loc", int(saved[1] - saved[0])), saved)
        key = "verify_query_start_loc", nodes
        if key not in store:
            count = len(backend.retrieve_next_token_list)
            store[key] = torch.arange(0, count * nodes + 1, step=nodes, dtype=saved.dtype, device=saved.device)
        backend.cached_cuda_graph_verify_query_start_loc = store[key]


def install():
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    original = GDNAttnBackend.init_forward_metadata_out_graph

    def metadata(self, forward_batch, in_capture=False):
        if current_runtime().kind in ("tree", "btree") and get_config().btree_nodes_table:
            select_metadata_buffers(self, forward_batch.spec_info)
        return original(self, forward_batch, in_capture=in_capture)

    patch_attribute(GDNAttnBackend, "init_forward_metadata_out_graph", metadata)
