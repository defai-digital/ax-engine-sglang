"""Validated startup settings; importing this module never imports a GPU runtime."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from typing import Mapping

SILU_FP4_FUSION_ENV = "SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"


def btree_nodes_setting(environ: Mapping[str, str]) -> str:
    """AX_BTREE_NODES_BY_BATCH as given. "0" is no table: one tree size (FC1_TREE_N) at every batch size,
    also where the launch defaults would set a table."""
    value = (environ.get("AX_BTREE_NODES_BY_BATCH") or "").strip()
    return "" if value == "0" else value


@dataclass(frozen=True)
class PluginConfig:
    tree: bool = True
    tree_sampling: bool = False
    tree_max_context: int = 0   # tokens; a longer single request takes chain rounds, 0 is no limit
    tree64: bool = False
    branch_pilot: bool = False
    fused: bool = False
    lattice: bool = False
    tree_nodes: int = 64
    draft_block: int = 24
    gdn_layers: int = 24
    gdn_heads: int = 32
    chain_width: int | None = None
    chain_schedule: tuple[int, ...] = ()
    chain_width_table: tuple[tuple[int, int], ...] = ()   # (first batch size, width), ascending
    graph_widths: tuple[int, ...] = ()
    draft_widths: tuple[int, ...] = ()
    chain_attention: str | None = None
    chain_check: bool = False
    round_dump: str | None = None
    lattice_trace: str | None = None
    btree: int = 0
    btree_native: bool = False
    btree_fused_build: bool = False
    btree_nodes_table: tuple[tuple[int, int], ...] = ()   # (first batched request count, nodes), ascending
    btree_nodes_adaptive: bool = False                    # AX_BTREE_NODES_BY_BATCH=adaptive
    btree_nodes_margin: float = 0.03
    tree_temp: float = 1.0
    tree_branch_penalty: float = 0.0
    tree_tail: bool = True
    tree_lmax: int = 99
    ssm_positions: int = 0
    qsa_ring: int = 0
    qsa_stable_topk: bool = False
    qsa_short_context: bool = False
    qwen4_stable_hc: bool = False
    qwen4_mtp3: bool = False
    eagle_joint_sampling: bool = False
    dflash_joint_sampling: bool = False
    allow_untested_sglang: bool = False
    gdn_unpacked_decode: bool = False
    gdn_recurrent_verify: bool = False
    gdn_chain_replay: bool = False
    ax_draft_model: str | None = None
    dflash_kv_graph: bool = False
    dflash_kv_direct: bool = False
    dflash_plan_reuse: bool = False
    dflash_draft_vocab: bool = False
    dflash_mixed_greedy: bool = False
    thor_bf16_tiles: bool = False
    nvfp4_b12x_down128: bool = False
    nvfp4_humming: bool = False
    norm_fp4: bool = False
    minimax_attention_w8a16: bool = False
    gdn_verify_tiles: bool = False
    gdn_tree_conv: bool = False
    gdn_tree_finish: bool = False
    gdn_tree_inverse: bool = False
    gdn_tree_snapshot: bool = False
    gdn_verify_views: bool = False
    gdn_verify_conv: bool = False
    verify_combine: bool = False
    gdn_prefill_pool: bool = False
    gdn_prefill_graph: bool = False
    nvfp4_verify_parity: bool = False
    nvfp4_parity_rows: int = 0
    quality_profile: str | None = None
    policy_mode: str = "static"
    adaptive_min_samples: int = 32
    adaptive_margin: float = 0.08
    adaptive_cooldown: int = 50
    adaptive_explore: int = 32

    @property
    def tree_requested(self) -> bool:
        return bool(self.tree64 or self.branch_pilot or self.fused or self.lattice
                    or self.chain_width is not None or self.chain_schedule or self.chain_width_table
                    or self.graph_widths
                    or self.draft_widths or self.chain_attention or self.ssm_positions)

    @property
    def lattice_read(self) -> bool:
        """Some round reads the DFlash2 lattice: tree rounds (AX_BTREE needs AX_TREE=1 too) or
        AX_LATTICE_TRACE, which records chain rounds' lattices. AX_TREE=0 alone serves chain rounds
        that draft the same greedy path without it."""
        return self.lattice and (self.tree or bool(self.lattice_trace))

    @property
    def configured_chain_widths(self) -> tuple[int, ...]:
        if self.chain_width_table:
            return tuple(width for _, width in self.chain_width_table)
        if self.policy_mode == "adaptive" and self.chain_width is None:
            return self.graph_widths
        return self.chain_schedule or (self.chain_width if self.chain_width is not None else self.draft_block,)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, validate: bool = True) -> PluginConfig:
        env = os.environ if env is None else env

        def flag(name, default=False):
            value = env.get(name, "1" if default else "0")
            if value not in ("0", "1"):
                raise ValueError(f"{name} must be 0 or 1, got {value!r}")
            return value == "1"

        def integer(name, default):
            try:
                return int(env.get(name) or default)
            except ValueError as error:
                raise ValueError(f"{name} must be an integer") from error

        def widths(name):
            try:
                result = tuple(int(x) for x in env.get(name, "").split())
            except ValueError as error:
                raise ValueError(f"{name} must contain integer widths") from error
            if len(set(result)) != len(result):
                raise ValueError(f"{name} contains duplicate widths")
            return result

        schedule = []
        if env.get("AX_CHAIN_SCHEDULE"):
            for part in env["AX_CHAIN_SCHEDULE"].split(","):
                try:
                    width, count = (int(x) for x in part.strip().split("x"))
                except ValueError as error:
                    raise ValueError("AX_CHAIN_SCHEDULE must contain widthxcount entries") from error
                if count <= 0 or len(schedule) + count > 10000:
                    raise ValueError("AX_CHAIN_SCHEDULE needs positive counts, at most 10000 rounds")
                schedule.extend([width] * count)
        table = []
        for part in (env.get("AX_CHAIN_WIDTH_BY_BATCH") or "").split(","):
            if not part.strip():
                continue
            try:
                first, width = (int(x) for x in part.strip().split(":"))
            except ValueError as error:
                raise ValueError("AX_CHAIN_WIDTH_BY_BATCH must contain requests:width entries, "
                                 "such as 1:16,4:8") from error
            table.append((first, width))
        if (env.get("AX_CHAIN_WIDTH_BY_BATCH") or "").strip() and not table:
            raise ValueError("AX_CHAIN_WIDTH_BY_BATCH must contain requests:width entries, such as 1:16,4:8")
        btree_nodes = []
        nodes_by_batch = btree_nodes_setting(env)
        nodes_adaptive = nodes_by_batch.lower() == "adaptive"
        for part in ("" if nodes_adaptive else nodes_by_batch).split(","):
            if not part.strip():
                continue
            try:
                first, nodes = (int(x) for x in part.strip().split(":"))
            except ValueError as error:
                raise ValueError("AX_BTREE_NODES_BY_BATCH must contain requests:nodes entries, "
                                 "such as 2:32,3:16") from error
            btree_nodes.append((first, nodes))
        if nodes_by_batch and not btree_nodes and not nodes_adaptive:
            raise ValueError("AX_BTREE_NODES_BY_BATCH must contain requests:nodes entries, such as 2:32,3:16, "
                             "or be adaptive, or 0 for one tree size")

        def number(name, default):
            try:
                return float(env.get(name) or default)
            except ValueError as error:
                raise ValueError(f"{name} must be a number") from error

        if flag("AX_MINIMAX_PP_EAGLE3"):
            raise ValueError("AX_MINIMAX_PP_EAGLE3=1 is not available on SGLang 1.0.1, which changed the "
                             "pipeline-parallel verify step it extends; use AX Engine 1.0.1 with SGLang 1.0.0, "
                             "or serve MiniMax M2.7 without speculative decoding")
        config = cls(
            tree=flag("AX_TREE", True), tree_sampling=flag("AX_TREE_SAMPLING"),
            tree_max_context=integer("AX_TREE_MAX_CONTEXT", 0),
            tree64=flag("FC1_TREE64"), branch_pilot=flag("FC1_BRANCH_PILOT"),
            fused=flag("FC1_FUSED"), lattice=flag("AX_LATTICE"),
            tree_nodes=integer("FC1_TREE_N", 64), draft_block=integer("FC1_DRAFT_BLOCK", 24),
            gdn_layers=integer("AX_GDN_LAYERS", 24), gdn_heads=integer("AX_GDN_HEADS", 32),
            chain_width=integer("AX_CHAIN_WIDTH", 0) if env.get("AX_CHAIN_WIDTH") else None,
            chain_schedule=tuple(schedule), chain_width_table=tuple(table),
            graph_widths=widths("AX_CHAIN_GRAPH_WIDTHS"),
            draft_widths=widths("AX_CHAIN_DRAFT_WIDTHS"),
            chain_attention=env.get("AX_CHAIN_ATTN") or None,
            chain_check=flag("AX_CHAIN_CHECK"), round_dump=env.get("AX_ROUND_DUMP") or None,
            lattice_trace=env.get("AX_LATTICE_TRACE") or None,
            btree=integer("AX_BTREE", 0), btree_native=flag("AX_BTREE_NATIVE"),
            btree_fused_build=flag("AX_BTREE_FUSED_BUILD"),
            btree_nodes_table=tuple(btree_nodes), btree_nodes_adaptive=nodes_adaptive,
            btree_nodes_margin=number("AX_BTREE_NODES_MARGIN", 0.03) if nodes_adaptive else 0.03,
            tree_temp=number("AX_TREE_TEMP", 1.0), tree_branch_penalty=number("AX_TREE_BRANCH_PENALTY", 0.0),
            tree_tail=flag("AX_TREE_TAIL", True), tree_lmax=integer("AX_TREE_LMAX", 99),
            ssm_positions=integer("AX_SSM_POSITIONS", 0),
            qsa_ring=integer("AX_QSA_RING", 0),
            qsa_stable_topk=flag("AX_QSA_STABLE_TOPK"),
            qsa_short_context=flag("AX_QSA_SHORT_CONTEXT"),
            eagle_joint_sampling=flag("AX_EAGLE_JOINT_SAMPLING"),
            dflash_joint_sampling=flag("AX_DFLASH_JOINT_SAMPLING"),
            allow_untested_sglang=flag("AX_ALLOW_UNTESTED_SGLANG"),
            qwen4_stable_hc=flag("AX_QWEN4_STABLE_HC"),
            qwen4_mtp3=flag("AX_QWEN4_MTP3"),
            gdn_unpacked_decode=flag("AX_GDN_UNPACKED_DECODE"),
            gdn_recurrent_verify=flag("AX_GDN_RECURRENT_VERIFY"),
            gdn_chain_replay=flag("AX_GDN_CHAIN_REPLAY"),
            ax_draft_model=env.get("AX_DRAFT_MODEL") or None,
            dflash_kv_graph=flag("AX_DFLASH_KV_GRAPH"),
            dflash_kv_direct=flag("AX_DFLASH_KV_DIRECT"),
            dflash_plan_reuse=flag("AX_DFLASH_PLAN_REUSE"),
            dflash_draft_vocab=flag("AX_DFLASH_DRAFT_VOCAB"),
            dflash_mixed_greedy=flag("AX_DFLASH_MIXED_GREEDY"),
            thor_bf16_tiles=flag("AX_THOR_BF16_TILES"),
            nvfp4_b12x_down128=flag("AX_NVFP4_B12X_DOWN128"),
            nvfp4_humming=flag("AX_NVFP4_HUMMING"),
            norm_fp4=flag("AX_NORM_FP4"),
            minimax_attention_w8a16=flag("AX_MINIMAX_ATTN_W8A16"),
            gdn_verify_tiles=flag("AX_GDN_VERIFY_TILES"),
            gdn_tree_conv=flag("AX_GDN_TREE_CONV"),
            gdn_tree_finish=flag("AX_GDN_TREE_FINISH"),
            gdn_tree_inverse=flag("AX_GDN_TREE_INVERSE"),
            gdn_tree_snapshot=flag("AX_GDN_TREE_SNAPSHOT"),
            gdn_verify_views=flag("AX_GDN_VERIFY_VIEWS"),
            gdn_verify_conv=flag("AX_GDN_VERIFY_CONV"),
            verify_combine=flag("AX_VERIFY_COMBINE"),
            gdn_prefill_pool=flag("AX_GDN_PREFILL_POOL"),
            gdn_prefill_graph=flag("AX_GDN_PREFILL_GRAPH"),
            nvfp4_verify_parity=flag("AX_NVFP4_VERIFY_PARITY"),
            nvfp4_parity_rows=integer("AX_NVFP4_PARITY_ROWS", 0),
            quality_profile=env.get("AX_QUALITY_PROFILE") or None,
            policy_mode=env.get("AX_POLICY_MODE") or "static",
            adaptive_min_samples=integer("AX_ADAPTIVE_MIN_SAMPLES", 32),
            adaptive_margin=number("AX_ADAPTIVE_MARGIN", 0.08),
            adaptive_cooldown=integer("AX_ADAPTIVE_COOLDOWN", 50),
            adaptive_explore=integer("AX_ADAPTIVE_EXPLORE", 32),
        )
        if validate:
            if env.get("AX_NVFP4_PARITY_ROWS") not in (None, "") and not config.nvfp4_verify_parity:
                raise ValueError("AX_NVFP4_PARITY_ROWS needs AX_NVFP4_VERIFY_PARITY=1")
            if config.nvfp4_humming and env.get(SILU_FP4_FUSION_ENV) not in (None, "", "1"):
                raise ValueError(f"AX_NVFP4_HUMMING requires {SILU_FP4_FUSION_ENV}=1 "
                                 "because Humming consumes 16-bit activations")
            config.validate()
        return config

    def validate(self):
        if self.quality_profile not in (None, "verified", "fast"):
            raise ValueError(f"AX_QUALITY_PROFILE must be verified or fast, got {self.quality_profile!r}")
        if self.thor_bf16_tiles and (
                self.quality_profile == "verified" or self.qwen4_mtp3 or self.nvfp4_verify_parity
                or self.qwen4_stable_hc or self.qsa_short_context or self.qsa_stable_topk
                or self.dflash_draft_vocab or self.ax_draft_model or self.tree_requested or self.gdn_chain_replay):
            raise ValueError("AX_THOR_BF16_TILES requires the deterministic Qwen4 DFlash2 configuration")
        if self.dflash_mixed_greedy and (
                self.tree_requested or self.qwen4_mtp3 or self.dflash_draft_vocab or self.ax_draft_model
                or self.dflash_kv_graph or self.dflash_kv_direct or self.dflash_plan_reuse
                or self.qwen4_stable_hc or self.qsa_short_context or self.qsa_stable_topk
                or self.nvfp4_verify_parity or self.quality_profile == "verified"):
            raise ValueError("AX_DFLASH_MIXED_GREEDY requires standalone deterministic Qwen4 DFlash2 "
                             "or Tendem DFlash2 replay with full draft vocabulary and native draft KV")
        if self.qwen4_stable_hc and self.quality_profile == "verified":
            raise ValueError("AX_QWEN4_STABLE_HC is not covered by AX_QUALITY_PROFILE=verified")
        if self.qwen4_mtp3 and self.qwen4_stable_hc:
            raise ValueError("AX_QWEN4_MTP3=1 uses the native worker without AX patches; "
                             "unset AX_QWEN4_STABLE_HC")
        if self.minimax_attention_w8a16 and self.quality_profile == "verified":
            raise ValueError("AX_MINIMAX_ATTN_W8A16 changes projection precision and is not covered by "
                             "AX_QUALITY_PROFILE=verified")
        if self.quality_profile == "verified" and not self.nvfp4_verify_parity:
            raise ValueError("AX_QUALITY_PROFILE=verified runs the parity path: it needs the launch defaults or "
                             "AX_NVFP4_VERIFY_PARITY=1, and AX_NVFP4_VERIFY_PARITY=0 contradicts it")
        if self.verify_combine and self.nvfp4_verify_parity:
            raise ValueError("AX_VERIFY_COMBINE=1 changes the order of attention sums; unset it with "
                             "AX_NVFP4_VERIFY_PARITY=1")
        if self.quality_profile == "fast" and self.nvfp4_verify_parity:
            raise ValueError("AX_QUALITY_PROFILE=fast contradicts AX_NVFP4_VERIFY_PARITY=1; use verified or unset one")
        if self.policy_mode not in ("static", "adaptive"):
            raise ValueError(f"AX_POLICY_MODE must be static or adaptive, got {self.policy_mode!r}")
        if self.policy_mode == "adaptive":
            if len(self.graph_widths) < 2:
                raise ValueError("AX_POLICY_MODE=adaptive chooses among AX_CHAIN_GRAPH_WIDTHS; list at least two widths")
            if self.chain_schedule:
                raise ValueError("AX_POLICY_MODE=adaptive and AX_CHAIN_SCHEDULE both choose the chain width; unset one")
            if self.nvfp4_verify_parity:
                raise ValueError("AX_POLICY_MODE=adaptive is not measured with AX_NVFP4_VERIFY_PARITY "
                                 "(parity results cover a fixed chain width)")
            if self.adaptive_min_samples < 1 or self.adaptive_cooldown < 0 or self.adaptive_explore < 2:
                raise ValueError("AX_ADAPTIVE_MIN_SAMPLES must be at least 1, AX_ADAPTIVE_COOLDOWN at least 0 "
                                 "and AX_ADAPTIVE_EXPLORE at least 2")
            if not math.isfinite(self.adaptive_margin) or not 0 <= self.adaptive_margin <= 1:
                raise ValueError("AX_ADAPTIVE_MARGIN must be finite and between 0 and 1")
        if self.chain_width_table:
            firsts = [first for first, _ in self.chain_width_table]
            if firsts[0] != 1 or any(b <= a for a, b in zip(firsts, firsts[1:])):
                raise ValueError("AX_CHAIN_WIDTH_BY_BATCH entries are requests:width, starting at 1 request "
                                 "and ascending, such as 1:16,4:8")
            if self.chain_width is not None or self.chain_schedule or self.policy_mode == "adaptive":
                raise ValueError("AX_CHAIN_WIDTH_BY_BATCH chooses the chain width; unset AX_CHAIN_WIDTH, "
                                 "AX_CHAIN_SCHEDULE and AX_POLICY_MODE=adaptive")
            if self.nvfp4_verify_parity:
                raise ValueError("AX_CHAIN_WIDTH_BY_BATCH is not measured with AX_NVFP4_VERIFY_PARITY "
                                 "(parity results cover a fixed chain width)")
            if not self.graph_widths:
                # Measured with one captured graph per width; the tree's own graph serves one width.
                raise ValueError("AX_CHAIN_WIDTH_BY_BATCH needs its widths in AX_CHAIN_GRAPH_WIDTHS")
        if self.lattice_trace and not self.lattice:
            raise ValueError("AX_LATTICE_TRACE records the DFlash2 lattice: it needs AX_LATTICE=1")
        if self.tree_max_context < 0:
            raise ValueError("AX_TREE_MAX_CONTEXT is a number of tokens, or 0 for no limit")
        if self.btree:
            if not 2 <= self.btree <= 8:
                raise ValueError("AX_BTREE is the largest batch served by one tree per request: 0 (off) or 2..8")
            if not (self.tree and self.lattice and self.tree64 and self.branch_pilot):
                raise ValueError("AX_BTREE extends the DFlash2 lattice tree: it needs AX_TREE=1, AX_LATTICE=1, "
                                 "FC1_TREE64=1 and FC1_BRANCH_PILOT=1")
            if self.nvfp4_verify_parity or self.gdn_recurrent_verify:
                raise ValueError("AX_BTREE serves greedy rounds with the tree GDN kernels: unset "
                                 "AX_NVFP4_VERIFY_PARITY and AX_GDN_RECURRENT_VERIFY")
            if self.ssm_positions and (self.btree_native or not self.fused):
                # SGLang's native GDN tree verify keeps a state per node; the fused kernels commit the
                # accepted state directly, as the one-request tree does.
                raise ValueError("AX_SSM_POSITIONS with AX_BTREE needs the fused kernels (FC1_FUSED=1, "
                                 "not AX_BTREE_NATIVE)")
            if self.fused and not self.btree_native and self.tree_nodes not in (16, 32, 64):
                raise ValueError("AX_BTREE with FC1_FUSED=1 runs the fused tree kernels: FC1_TREE_N 16, 32 or 64")
        if self.btree_nodes_table:
            firsts = [first for first, _ in self.btree_nodes_table]
            nodes = [nodes for _, nodes in self.btree_nodes_table]
            if not self.btree or not self.fused or self.btree_native:
                raise ValueError("AX_BTREE_NODES_BY_BATCH needs AX_BTREE and the fused kernels (FC1_FUSED=1, "
                                 "not AX_BTREE_NATIVE)")
            if firsts[0] != 2 or any(b <= a for a, b in zip(firsts, firsts[1:])) or firsts[-1] > self.btree:
                raise ValueError("AX_BTREE_NODES_BY_BATCH entries start at 2 requests and ascend within AX_BTREE, "
                                 "such as 2:32,3:16")
            if any(n not in (16, 32) for n in nodes):
                raise ValueError("AX_BTREE_NODES_BY_BATCH supports 16 or 32 nodes")
            if any(n > self.tree_nodes for n in nodes):
                raise ValueError("AX_BTREE_NODES_BY_BATCH cannot exceed FC1_TREE_N, which sizes the static verify buffers")
        if self.btree_nodes_adaptive:
            if not self.btree or not self.fused or self.btree_native:
                raise ValueError("AX_BTREE_NODES_BY_BATCH needs AX_BTREE and the fused kernels (FC1_FUSED=1, "
                                 "not AX_BTREE_NATIVE)")
            if self.tree_nodes != 32:
                raise ValueError("AX_BTREE_NODES_BY_BATCH=adaptive chooses between 16 and 32 nodes: FC1_TREE_N=32")
            if not self.graph_widths:
                raise ValueError("AX_BTREE_NODES_BY_BATCH=adaptive needs AX_CHAIN_GRAPH_WIDTHS (the launch with "
                                 "private graph runners)")
            if self.policy_mode == "adaptive":
                raise ValueError("AX_BTREE_NODES_BY_BATCH=adaptive and AX_POLICY_MODE=adaptive share the round "
                                 "timer; use one")
            if self.adaptive_min_samples < 1 or self.adaptive_cooldown < 0 or self.adaptive_explore < 2:
                raise ValueError("AX_ADAPTIVE_MIN_SAMPLES must be at least 1, AX_ADAPTIVE_COOLDOWN at least 0 "
                                 "and AX_ADAPTIVE_EXPLORE at least 2")
            if not math.isfinite(self.btree_nodes_margin) or not 0 <= self.btree_nodes_margin <= 1:
                raise ValueError("AX_BTREE_NODES_MARGIN must be between 0 and 1")
        shaped = (self.tree_temp != 1.0 or self.tree_branch_penalty != 0.0 or not self.tree_tail
                  or self.tree_lmax != 99)
        if shaped and not self.lattice:
            raise ValueError("AX_TREE_TEMP, AX_TREE_BRANCH_PENALTY, AX_TREE_TAIL and AX_TREE_LMAX shape the "
                             "DFlash2 lattice tree: they need AX_LATTICE=1")
        if not (math.isfinite(self.tree_temp) and self.tree_temp > 0):
            raise ValueError("AX_TREE_TEMP must be a positive number")
        if not (math.isfinite(self.tree_branch_penalty) and self.tree_branch_penalty >= 0):
            raise ValueError("AX_TREE_BRANCH_PENALTY must be a number at least 0")
        if self.tree_lmax < 1:
            raise ValueError("AX_TREE_LMAX (branches off the greedy child along a path) must be at least 1")
        if self.btree_native and not self.btree:
            raise ValueError("AX_BTREE_NATIVE selects the GDN kernels of AX_BTREE rounds: set AX_BTREE")
        if self.dflash_kv_graph and not self.gdn_chain_replay:
            raise ValueError("AX_DFLASH_KV_GRAPH requires AX_GDN_CHAIN_REPLAY=1")
        if self.dflash_kv_direct and not self.gdn_chain_replay:
            raise ValueError("AX_DFLASH_KV_DIRECT requires AX_GDN_CHAIN_REPLAY=1")
        if self.dflash_kv_direct and self.dflash_kv_graph:
            raise ValueError("AX_DFLASH_KV_DIRECT and AX_DFLASH_KV_GRAPH are separate experiments")
        if self.dflash_plan_reuse and not self.gdn_chain_replay:
            raise ValueError("AX_DFLASH_PLAN_REUSE requires AX_GDN_CHAIN_REPLAY=1")
        if self.tree_requested:
            # The tree worker is generated from SGLang's source, so patches on DFlashWorkerV2 do not reach it.
            for name, on in (("AX_DFLASH_KV_GRAPH", self.dflash_kv_graph), ("AX_DFLASH_KV_DIRECT", self.dflash_kv_direct),
                             ("AX_DFLASH_PLAN_REUSE", self.dflash_plan_reuse)):
                if on:
                    raise ValueError(f"{name} works with --speculative-algorithm DFLASH only, not with FC1_DFLASH_TREE")
        if self.dflash_draft_vocab:
            if not (self.gdn_chain_replay or self.qwen4_stable_hc):
                raise ValueError("AX_DFLASH_DRAFT_VOCAB requires AX_GDN_CHAIN_REPLAY=1 or "
                                 "AX_QWEN4_STABLE_HC=1 on Thor")
            if (self.tree_requested or self.qwen4_mtp3 or self.nvfp4_verify_parity
                    or (self.gdn_chain_replay and self.qwen4_stable_hc)):
                raise ValueError("AX_DFLASH_DRAFT_VOCAB requires standalone DFlash2 with a single draft route")
        if self.nvfp4_b12x_down128 and not self.gdn_chain_replay:
            raise ValueError("AX_NVFP4_B12X_DOWN128 requires AX_GDN_CHAIN_REPLAY=1")
        if self.nvfp4_humming and (self.nvfp4_verify_parity or self.nvfp4_b12x_down128):
            raise ValueError("AX_NVFP4_HUMMING replaces SGLang's SM90 Marlin kernels: it is not measured with "
                             "AX_NVFP4_VERIFY_PARITY and does not combine with AX_NVFP4_B12X_DOWN128 (SM12x)")
        if self.norm_fp4 and self.nvfp4_verify_parity:
            raise ValueError("AX_NORM_FP4 changes the NVFP4 activation codes the parity profile pins")
        if self.ax_draft_model and (not self.gdn_chain_replay or self.dflash_kv_graph
                                    or self.dflash_kv_direct or self.dflash_plan_reuse
                                    or self.dflash_draft_vocab or self.nvfp4_b12x_down128):
            raise ValueError("AX_DRAFT_MODEL requires standalone AX_GDN_CHAIN_REPLAY=1")
        if self.gdn_chain_replay and (self.gdn_recurrent_verify
                                      or self.nvfp4_verify_parity or self.gdn_unpacked_decode):
            raise ValueError("AX_GDN_CHAIN_REPLAY does not combine with the parity options "
                             "(recurrent verify, NVFP4 verify parity, unpacked GDN decode)")
        if self.gdn_chain_replay and self.tree_requested and (
                not (self.fused and self.tree and self.ssm_positions)
                or self.policy_mode == "adaptive" or self.chain_schedule
                or any(width != 8 for width in (*self.configured_chain_widths, *self.graph_widths))):
            # Tree rounds must write the accepted state themselves: a replay pool has no state snapshots.
            # The chain rounds were measured at width eight, on SGLang's own attention backend (SM120) and
            # on private AX_CHAIN_ATTN runners (trtllm_mha on a B200, fa3 on an H200): the ring verify and the
            # fold belong to the Gated-DeltaNet backend, whichever attention backend the round's runner has.
            raise ValueError("AX_GDN_CHAIN_REPLAY with FC1_DFLASH_TREE needs the fused tree (FC1_FUSED=1, AX_TREE=1) "
                             "with AX_SSM_POSITIONS and chain width 8, and no "
                             "AX_CHAIN_SCHEDULE or AX_POLICY_MODE=adaptive")
        if self.fused and self.tree and self.tree_nodes not in (16, 32, 64):
            raise ValueError("FC1_FUSED=1 requires FC1_TREE_N to be 16, 32 or 64")
        if self.nvfp4_verify_parity and (not self.gdn_unpacked_decode
                or (self.tree_requested and not self.gdn_recurrent_verify)):
            raise ValueError("AX_NVFP4_VERIFY_PARITY requires unpacked GDN decode and recurrent DFlash2 verify")
        if self.nvfp4_verify_parity and self.chain_attention:
            # ax_chain builds that backend by name, outside the FlashInfer verification patch.
            raise ValueError("AX_NVFP4_VERIFY_PARITY does not support AX_CHAIN_ATTN")
        if self.nvfp4_parity_rows not in (0, 1, 2, 4, 8):
            # The sizes checked on SGLang 1.0.1 (RTX PRO 6000). With 12 or 16 rows more projections go to cuBLASLt,
            # whose CUDA 13.4 build gave a row different last bits at different positions.
            raise ValueError("AX_NVFP4_PARITY_ROWS must be 0, 1, 2, 4 or 8")
        if self.gdn_recurrent_verify and self.fused:
            raise ValueError("AX_GDN_RECURRENT_VERIFY requires FC1_FUSED=0 for native convolution and state commit")
        for name, value, minimum in (
            ("FC1_TREE_N", self.tree_nodes, 2), ("FC1_DRAFT_BLOCK", self.draft_block, 2),
            ("AX_GDN_LAYERS", self.gdn_layers, 1), ("AX_GDN_HEADS", self.gdn_heads, 1),
            ("AX_SSM_POSITIONS", self.ssm_positions, 0),
        ):
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if self.tree64 and self.draft_block > 32:
            raise ValueError("FC1_DRAFT_BLOCK must be at most 32 with FC1_TREE64=1")
        if self.qsa_ring and (self.qsa_ring < 4 or self.qsa_ring % 4):
            raise ValueError("AX_QSA_RING must be 0 or a positive multiple of 4")
        if self.chain_attention and not self.graph_widths:
            raise ValueError("AX_CHAIN_ATTN needs AX_CHAIN_GRAPH_WIDTHS")
        chain = self.configured_chain_widths
        for width in (*chain, *self.graph_widths, *self.draft_widths):
            if not 2 <= width <= self.draft_block:
                raise ValueError(f"chain width {width} outside 2..{self.draft_block}")
        if self.graph_widths and not set(chain) <= set(self.graph_widths):
            raise ValueError("every configured chain width needs an AX_CHAIN_GRAPH_WIDTHS runner")
        if any(w not in self.graph_widths or w >= self.draft_block for w in self.draft_widths):
            raise ValueError("AX_CHAIN_DRAFT_WIDTHS needs graph widths below FC1_DRAFT_BLOCK")
        if self.ssm_positions:
            if (not (self.fused or self.gdn_recurrent_verify) or not self.tree
                    or (self.chain_width is None and self.policy_mode != "adaptive"
                        and not self.chain_width_table)):
                raise ValueError("AX_SSM_POSITIONS needs FC1_FUSED=1 or AX_GDN_RECURRENT_VERIFY=1, "
                                 "AX_TREE=1 and AX_CHAIN_WIDTH or AX_CHAIN_WIDTH_BY_BATCH")
            widest = max((*chain, *self.graph_widths))
            if widest > self.ssm_positions:
                raise ValueError("chain graph widths exceed AX_SSM_POSITIONS")
            if self.tree64 and widest > self.tree_nodes:
                raise ValueError(f"chain width {widest} exceeds the {self.tree_nodes} SSM positions "
                                 f"allocated per slot by FC1_TREE_N={self.tree_nodes}")


def _decode_graph_part(server_args):
    import json
    raw = getattr(server_args, "cuda_graph_config", None)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return None, False
    if isinstance(raw, dict):
        decode = raw.get("decode")
        return (decode, False) if isinstance(decode, dict) else (None, False)
    decode = getattr(raw, "decode", None)
    return (decode, True) if decode is not None else (None, False)


def _decode_graph_backend(server_args):
    decode, _ = _decode_graph_part(server_args)
    if decode is not None:
        backend = decode.get("backend") if isinstance(decode, dict) else getattr(decode, "backend", None)
        if backend is not None:
            return backend
    backend = getattr(server_args, "cuda_graph_backend_decode", None)
    if backend is not None:
        return backend
    if (getattr(server_args, "disable_decode_cuda_graph", False)
            or getattr(server_args, "disable_cuda_graph", False)
            or getattr(server_args, "disaggregation_mode", None) == "prefill"):
        return "disabled"
    return None


def _decode_graph_bounds(server_args):
    decode, resolved = _decode_graph_part(server_args)
    if decode is not None:
        if resolved:
            return getattr(decode, "bs", None), getattr(decode, "max_bs", None)
        bs = decode.get("bs", getattr(server_args, "cuda_graph_bs_decode", None))
        max_bs = decode.get("max_bs", getattr(server_args, "cuda_graph_max_bs_decode", None))
        return bs, max_bs
    return (getattr(server_args, "cuda_graph_bs_decode", None),
            getattr(server_args, "cuda_graph_max_bs_decode", None))


def fa3_tree_error(config: PluginConfig, server_args) -> str | None:
    if config.tree and not config.branch_pilot:
        return "FA3 tree verification needs FC1_BRANCH_PILOT=1; set AX_TREE=0 for chain-only serving"
    if (_decode_graph_backend(server_args) != "disabled"
            and any(nodes != config.tree_nodes for _, nodes in config.btree_nodes_table)):
        return ("FA3 decode graphs use one tree width per backend; use Triton for tree verification "
                "with AX_BTREE_NODES_BY_BATCH, or use one fixed tree width")
    return None


def server_args_error(config: PluginConfig, server_args) -> str | None:
    """Rules that need SGLang's server arguments (TreeSpec.handle_server_args and the doctor)."""
    role = ("decode" if getattr(server_args, "speculative_attention_mode", None) == "decode"
            else "prefill")
    verify_backend = (getattr(server_args, f"{role}_attention_backend", None)
                      or getattr(server_args, "attention_backend", None))
    if verify_backend == "fa3":
        error = fa3_tree_error(config, server_args)
        if error:
            return error
    if config.ssm_positions and config.gdn_recurrent_verify and (getattr(server_args, "pp_size", 1) or 1) != 1:
        # verify() collapses every request's snapshot rows into one; PP stable-row commits index them separately.
        return "AX_SSM_POSITIONS with AX_GDN_RECURRENT_VERIFY requires PP1"
    if config.ssm_positions and getattr(server_args, "enable_unified_memory", False):
        # The unified arena sizes and allocates its verify snapshots itself, at the full draft count.
        return "AX_SSM_POSITIONS does not support --enable-unified-memory"
    if config.fused and config.tree and any((getattr(server_args, name, 1) or 1) != 1 for name in ("tp_size", "pp_size")):
        # The fused tree kernels index every Gated-DeltaNet layer and value head of the target
        # (AX_GDN_LAYERS / AX_GDN_HEADS) in one rank's state pool; a TP or PP rank holds a part.
        # Chain-only launches (AX_TREE=0) never run them.
        return "FC1_FUSED=1 (the fused tree) supports TP1 and PP1; it indexes every Gated-DeltaNet head on one GPU"
    if config.ssm_positions and not getattr(server_args, "disable_radix_cache", False):
        # The fused tree writes the radix cache's state checkpoints itself (fc1_fused.track_checkpoint);
        # the recurrent verify path has no checkpoint write under the cap.
        if not config.fused:
            return "AX_SSM_POSITIONS without FC1_FUSED=1 requires --disable-radix-cache"
        if any((getattr(server_args, name, 1) or 1) != 1 for name in ("tp_size", "pp_size", "dp_size")):
            # The checkpoint write was validated on one rank holding every Gated-DeltaNet head.
            return "AX_SSM_POSITIONS with the radix cache supports one GPU (TP1, PP1 and DP1); add --disable-radix-cache"
    if config.btree_nodes_adaptive and any((getattr(server_args, name, 1) or 1) != 1
                                           for name in ("tp_size", "pp_size", "dp_size")):
        # Each rank would time its own rounds and could verify another node count in the same step.
        return "AX_BTREE_NODES_BY_BATCH=adaptive supports one GPU (TP1, PP1 and DP1)"
    graph_feature = ("AX_CHAIN_WIDTH_BY_BATCH" if config.chain_width_table else
                     "AX_BTREE_NODES_BY_BATCH=adaptive" if config.btree_nodes_adaptive else
                     "AX_CHAIN_ATTN" if config.chain_attention else None)
    backend = _decode_graph_backend(server_args)
    if graph_feature and backend == "disabled":
        return f"{graph_feature} needs decode CUDA graphs; the resolved decode backend is disabled"
    if config.btree and backend != "disabled":
        sizes, largest = _decode_graph_bounds(server_args)
        try:
            captured = {int(size) for size in (sizes or ())}
            largest = int(largest) if largest is not None else None
            requests = int(getattr(server_args, "max_running_requests", None) or 48)
        except (TypeError, ValueError):
            captured, largest, requests = set(), None, 48
        if captured:
            largest = max(captured)   # memory_hook ignores max_bs when an explicit list is present
            if largest > requests:
                captured.add(requests)   # get_batch_sizes_to_capture clamps the list to the request pool
            captured = {size for size in captured if size <= requests}
        if config.btree and config.fused and sizes is not None and 1 not in captured:
            return "AX_BTREE needs batch size 1 among the decode graph sizes (--cuda-graph-bs-decode)"
        if (config.btree_nodes_adaptive
                and ((sizes is not None and not any(2 <= size <= config.btree for size in captured))
                     or (largest is not None and largest < 2))):
            return (f"AX_BTREE_NODES_BY_BATCH=adaptive needs a decode graph size between 2 and "
                    f"AX_BTREE={config.btree}")
    # The worker drafts FC1_DRAFT_BLOCK tokens with FC1_TREE64=1, else --speculative-num-draft-tokens.
    block = config.draft_block if config.tree64 else getattr(server_args, "speculative_num_draft_tokens", None)
    if config.ssm_positions and not config.tree64 and block is not None:
        # With FC1_TREE64=0 the allocator starts from SGLang's resolved block, even if the cap is larger.
        widest = max((*config.configured_chain_widths, *config.graph_widths))
        if widest > int(block):
            return f"chain width {widest} exceeds the {block} SSM positions allocated per slot by DFlash"
    if config.chain_width_table:
        widest = max(width for _, width in config.chain_width_table)
        if block is not None and widest > int(block):
            return f"AX_CHAIN_WIDTH_BY_BATCH: chain width {widest} exceeds the draft block {block}"
        if (getattr(server_args, "dp_size", 1) or 1) != 1:
            # DP ranks hold different numbers of requests, so they would verify different widths
            # in one step and disagree on the sizes they gather.
            return "AX_CHAIN_WIDTH_BY_BATCH supports DP1 (each DP rank would choose its own width)"
        return None
    if config.policy_mode != "adaptive":
        return None
    if getattr(server_args, "speculative_adaptive", False):
        return "AX_POLICY_MODE=adaptive and --speculative-adaptive both change the draft length; use one"
    if any((getattr(server_args, name, 1) or 1) != 1 for name in ("tp_size", "pp_size", "dp_size")):
        # Each rank would time its own rounds and could choose another width for the same round.
        return "AX_POLICY_MODE=adaptive supports one GPU (TP1, PP1 and DP1)"
    if block is not None and max(config.graph_widths) > int(block):
        return (f"AX_POLICY_MODE=adaptive: chain width {max(config.graph_widths)} in AX_CHAIN_GRAPH_WIDTHS "
                f"exceeds the draft block {block}")
    return None


def get_config() -> PluginConfig:
    return _loaded()[0]


def startup_config(environ=None, hooks_available=None):
    """The configuration to validate when the plugin loads, and whether it is provisional.

    In the launcher the tree defaults (FC1_FUSED=1 and the rest of TREE_ENV) are filled in later,
    while SGLang resolves the server arguments. A tree setting that depends on them, such as
    AX_SSM_POSITIONS, is checked against those defaults instead of being refused. The resolver
    clears the cache once it has written the defaults, so the next get_config() is final."""
    if environ is None:
        return _loaded()
    from .defaults import env_defaults, parity_requested, resolution_hooks_available

    try:
        config = PluginConfig.from_env(environ)
        if config.quality_profile == "verified":
            if hooks_available is None:
                hooks_available = resolution_hooks_available()
            if not hooks_available or environ.get("AX_AUTO_DEFAULTS", "1") == "0":
                raise LookupError("AX_QUALITY_PROFILE=verified needs SGLang 1.0.1 launch defaults "
                                  "(resolution hooks, AX_AUTO_DEFAULTS on) to check the qualification")
        return config, False
    except LookupError as error:
        raise ValueError(str(error)) from None
    except ValueError:
        if hooks_available is None:
            hooks_available = resolution_hooks_available()
        if not hooks_available or environ.get("AX_AUTO_DEFAULTS", "1") == "0":
            raise
        tree = PluginConfig.from_env(environ, validate=False).tree_requested
        merged = {**env_defaults(environ, tree),
                  **{name: value for name, value in environ.items() if value != ""}}
        # AX_BTREE, and the lattice it needs, may come from the model- and GPU-derived launch defaults,
        # which are not known yet. The table was parsed above; it is left out here and
        # unresolved_table_error() refuses the launch if the resolved settings still do not take it.
        waiting = bool(btree_nodes_setting(merged)) and not merged.get("AX_BTREE")
        if not tree and not parity_requested(environ) and not waiting:
            raise
        if waiting:
            del merged["AX_BTREE_NODES_BY_BATCH"]
        return PluginConfig.from_env(merged), True


def unresolved_table_error(config: PluginConfig, environ: Mapping[str, str] | None = None) -> str | None:
    """After the launch defaults are resolved: AX_BTREE_NODES_BY_BATCH set, but no AX_BTREE came with it."""
    environ = os.environ if environ is None else environ
    if btree_nodes_setting(environ) and not config.btree_nodes_table and not config.btree_nodes_adaptive:
        return ("AX_BTREE_NODES_BY_BATCH needs AX_BTREE and the fused kernels (FC1_FUSED=1, not "
                "AX_BTREE_NATIVE); the launch defaults did not turn AX_BTREE on for this launch")
    return None


@lru_cache(maxsize=1)
def _loaded() -> tuple[PluginConfig, bool]:
    return startup_config(os.environ)


get_config.cache_clear = _loaded.cache_clear
