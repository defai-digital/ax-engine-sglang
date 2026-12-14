# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
import sys

import torch

from ax_btree_kernels import tree_conv
import fc1_fused as F
from ax_engine_sglang.ax_gdn_verify_tiles import tree_conv_tile
from ax_engine_sglang.compat import already_installed, installation, mark_installed, patch_attribute

_installed = False


def install():
    if already_installed(sys.modules[__name__]):
        return
    from sglang.srt.layers.attention.linear import gdn_backend as backend
    original = backend.causal_conv1d_update

    def call(x, conv_state, weight, bias=None, activation=None, **kw):
        nodes = F.current_runtime().tree_nodes or F.NN
        if not F.NATIVE_REFERENCE and x.ndim == 3 and x.shape[-1] == nodes and F._batched_round():
            ctx = F.ensure_batched_context(nodes)
            cidx = ctx.cidx[:x.shape[0]]
        elif (not F.NATIVE_REFERENCE and x.ndim == 3 and x.shape[0] == 1
              and x.shape[-1] == F.NN and F._tree_round()):
            ctx = F.ensure_context()
            if not hasattr(ctx, 'cidx'):
                # Graph capture needs a valid convolution path before the first live tree.
                prefix = torch.arange(3, device=x.device).expand(F.NN, 3)
                current = torch.arange(3, 3 + F.NN, device=x.device)[:, None]
                ctx.cidx = torch.cat((prefix, current), 1).int()
            cidx = ctx.cidx
        else:
            return original(x, conv_state, weight, bias, activation, **kw)
        assert weight.shape[-1] == 4 and activation in ['silu', 'swish', True]
        window = kw['intermediate_conv_window']
        tile = tree_conv_tile(F.context().conv_capability, x, conv_state, weight, bias, window, torch)
        out = tree_conv(x, conv_state, weight, bias, cidx, kw['conv_state_indices'],
                        kw['intermediate_state_indices'], window, node_tile=tile)
        ctx.current_mixed = out.flatten(0, 1)
        return out.transpose(1, 2)

    with installation():
        patch_attribute(backend, 'causal_conv1d_update', call)
        mark_installed(sys.modules[__name__])
