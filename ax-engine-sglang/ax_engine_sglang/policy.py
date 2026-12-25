"""Round decisions without backend objects. Tensor operations stay in ax_chain."""
from dataclasses import dataclass

from .config import PluginConfig


@dataclass(frozen=True)
class RoundFeatures:
    requests: int
    grammar: bool = False
    logprobs: bool = False
    custom_processor: bool = False
    greedy: bool = True
    min_p: bool = False
    sampling_mask: bool = False   # only SGLang's chain round captures one
    context: int = 0              # committed tokens of a single request


def use_tree(config: PluginConfig, features: RoundFeatures) -> bool:
    if (not config.tree or features.requests != 1 or features.grammar
            or features.logprobs or features.custom_processor or features.sampling_mask):
        return False
    if config.tree_max_context and features.context > config.tree_max_context:
        return False     # the tree's extra cost per round grows with the context, its extra tokens do not
    return features.greedy or (config.tree_sampling and not features.min_p)


def use_btree(config: PluginConfig, features: RoundFeatures) -> bool:
    """AX_BTREE: one lattice tree per request for a greedy batch of 2..AX_BTREE requests."""
    return (config.tree and 2 <= features.requests <= config.btree and not features.grammar
            and not features.logprobs and not features.custom_processor and not features.sampling_mask
            and features.greedy)


def btree_nodes(config: PluginConfig, requests: int) -> int:
    """Node count of a tree round; FC1_TREE_N remains the single-request and static-buffer size."""
    if requests <= 1 or not config.btree_nodes_table:
        return config.tree_nodes
    return next(nodes for first, nodes in reversed(config.btree_nodes_table) if first <= requests)


def graph_batch(captured, requests: int) -> int:
    """The batch size of the graph SGLang replays for this many requests: the smallest captured size
    that holds them. AX_BTREE_NODES_BY_BATCH reads its table at that size, so a step that falls between
    two captured sizes cannot send a round to a graph captured for another node count."""
    sizes = [size for size in (captured or ()) if size >= requests]
    return min(sizes) if sizes else requests


def round_nodes(config: PluginConfig, requests: int, captured=None) -> int | None:
    """Node count the hooks follow in a tree round under AX_BTREE_NODES_BY_BATCH. None without the table:
    every hook then keeps FC1_TREE_N and the runner's own request width, as before the option existed."""
    if not config.btree_nodes_table:
        return None
    if requests <= 1:    # the one-request tree is built with FC1_TREE_N nodes whatever the graph sizes are
        return config.tree_nodes
    return btree_nodes(config, graph_batch(captured, requests))


def chain_width(config: PluginConfig, block: int, round_index: int, requests: int = 1) -> int:
    if config.chain_width_table:
        # AX_CHAIN_WIDTH_BY_BATCH: the last entry whose first batch size is not above this round's.
        width = next(w for first, w in reversed(config.chain_width_table) if first <= max(requests, 1))
    elif config.chain_schedule:
        width = config.chain_schedule[round_index % len(config.chain_schedule)]
    else:
        width = config.chain_width if config.chain_width is not None else block
    if not 2 <= width <= block:
        raise ValueError(f"ax-engine: chain width {width} outside 2..{block} (drafter block)")
    return width


# Largest batch size of each bucket; larger batches share the last one.
BUCKET_LIMITS = (1, 2, 4, 8, 16)


def batch_bucket(requests: int) -> int:
    for index, limit in enumerate(BUCKET_LIMITS):
        if requests <= limit:
            return index
    return len(BUCKET_LIMITS)


class _Arm:
    __slots__ = ("cost", "cost_samples", "tokens", "token_samples", "ratio", "ratio_samples", "outliers",
                 "sampled")

    def __init__(self):
        self.cost = self.tokens = self.ratio = 0.0
        self.cost_samples = self.token_samples = self.ratio_samples = self.outliers = self.sampled = 0


class _Bucket:
    def __init__(self, widths, width):
        self.width = width
        self.rounds = self.since_switch = self.switches = self.probes = 0   # probes: warm-up samples
        self.recent = 0.0   # the current width's round time over its last few rounds
        self.arms = {w: _Arm() for w in widths}


class WidthController:
    """AX_POLICY_MODE=adaptive: choose a chain width from measured tokens per round and round time.

    One instance per worker. It holds numbers only; ax_chain feeds it and applies its choice.

    - A round at width W whose request accepted `a` draft tokens commits a + 1 tokens. Prefix
      acceptance does not depend on later positions, so the same round at a narrower width V would
      have committed min(a, V - 1) + 1: wide rounds also measure the narrower widths. Widths in
      `direct_only` draft with their own graph (other draft tokens) and use their own rounds only.
    - The bucket's current width is timed every round, the others only when sampled. Their round
      time is kept as a ratio to the current width's over its last few rounds, so a slowdown
      common to all widths (more requests, a busier GPU) does not favour the rarely timed ones.
    - Until every width has `min_samples` round times and accept samples, and was timed against
      the current width `min_samples` times, the bucket keeps its width (`fallback` at first)
      and samples the other widths in turn every fourth round.
    - Afterwards it switches when another width scores more than `margin` above the current one,
      at most once per `cooldown` rounds, and samples the other widths in turn every `explore` rounds.
    """

    def __init__(self, widths, fallback, *, min_samples=32, margin=0.08, cooldown=50, explore=32,
                 window=128, max_gap=0.5, min_gap=2e-4, direct_only=()):
        self.widths = tuple(sorted(set(widths)))
        if len(self.widths) < 2 or fallback not in self.widths:
            raise ValueError(f"adaptive chain widths {self.widths} need two entries including the fallback {fallback}")
        self.fallback = fallback
        self.min_samples, self.margin, self.cooldown, self.explore = min_samples, margin, cooldown, explore
        self.alpha = 2.0 / (window + 1)
        self.max_gap, self.min_gap = max_gap, min_gap
        self.direct_only = frozenset(direct_only)
        self.buckets: dict[int, _Bucket] = {}
        self.reasons: dict[str, int] = {}

    def _bucket(self, bucket):
        found = self.buckets.get(bucket)
        if found is None:
            found = self.buckets[bucket] = _Bucket(self.widths, self.fallback)
        return found

    def _ready(self, arm):
        return arm.cost_samples >= self.min_samples and arm.token_samples >= self.min_samples

    def _cost(self, state, width):
        arm, current = state.arms[width], state.arms[state.width]
        if width != state.width and arm.ratio_samples and current.cost > 0:
            return arm.ratio * current.cost
        return arm.cost

    def _comparable(self, state, width):
        """A width can replace the current one once it was timed against it `min_samples` times.

        One sampled round is compared with the current width's last few rounds, and a bucket spans
        several batch sizes, so a few comparisons can be off by more than the margin."""
        return width == state.width or state.arms[width].ratio_samples >= self.min_samples

    def _score(self, state, width):
        cost = self._cost(state, width)
        return state.arms[width].tokens / cost if cost > 0 else 0.0

    def choose(self, bucket: int) -> int:
        state = self._bucket(bucket)
        state.rounds += 1
        state.since_switch += 1
        ready = (all(self._ready(arm) for arm in state.arms.values())
                 and all(self._comparable(state, w) for w in self.widths))
        # Warm-up samples every fourth round, for as many samples as four clean warm-ups need. A width
        # whose round times keep being rejected would otherwise hold the bucket at that rate.
        fast = not ready and state.probes < 4 * self.min_samples * (len(self.widths) - 1)
        if state.rounds % (min(4, self.explore) if fast else self.explore) == 0:
            reason = "explore"
            state.probes += not ready
            width = min((w for w in self.widths if w != state.width),
                        key=lambda w: (state.arms[w].sampled, w))
            state.arms[width].sampled = state.rounds
        elif not ready:
            reason, width = "warmup", state.width
        elif state.since_switch <= self.cooldown:
            reason, width = "cooldown", state.width
        else:
            best = max((w for w in self.widths if self._comparable(state, w)),
                       key=lambda w: (self._score(state, w), w == state.width))
            if best != state.width and self._score(state, best) > self._score(state, state.width) * (1 + self.margin):
                reason = "switch"
                self._switch(state, best)
            else:
                reason = "hold"
            width = state.width
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return width

    def _switch(self, state, width):
        # Re-express the round-time ratios against the new current width.
        samples = state.arms[width].ratio_samples
        base = state.arms[width].ratio if samples else 0.0
        for other, arm in state.arms.items():
            if other == width or not base:
                arm.ratio, arm.ratio_samples = 0.0, 0
            elif other == state.width:
                arm.ratio, arm.ratio_samples = 1.0 / base, samples
            elif arm.ratio_samples:
                arm.ratio /= base
        state.recent *= base
        state.width, state.since_switch, state.probes = width, 0, 0
        state.switches += 1

    def _blend(self, mean, samples, value, count):
        """Moving average after `count` more samples of `value`; a plain mean while it has few."""
        weight = max(count / (samples + count), 1.0 - (1.0 - self.alpha) ** count)
        return mean + (value - mean) * weight

    def observe_cost(self, bucket: int, width: int, seconds: float):
        """Host time from the start of a chain round to the start of the next round."""
        state = self._bucket(bucket)
        arm = state.arms[width]
        # A gap with no running request is not a round time. One long round is dropped as a stall;
        # three in a row are the new round time (a bucket spans several batch sizes).
        idle = not self.min_gap <= seconds <= self.max_gap
        stall = not idle and arm.cost_samples >= 8 and seconds > 4 * arm.cost
        arm.outliers = arm.outliers + 1 if stall else 0
        if idle or (stall and arm.outliers < 3):
            self.reasons["cost_dropped"] = self.reasons.get("cost_dropped", 0) + 1
            return
        arm.cost = self._blend(arm.cost, arm.cost_samples, seconds, 1)
        arm.cost_samples += 1
        if width == state.width:
            state.recent = seconds if not state.recent else state.recent + (seconds - state.recent) * 0.5
        elif state.recent:
            # Against the current width's last few rounds, not its long average: both were
            # measured under the same load.
            arm.ratio = self._blend(arm.ratio, arm.ratio_samples, seconds / state.recent, 1)
            arm.ratio_samples += 1

    def observe_accepts(self, bucket: int, width: int, counts):
        """counts[a]: requests of rounds at `width` that accepted `a` draft tokens."""
        total = sum(counts)
        if not total:
            return
        arms = self._bucket(bucket).arms
        for other, arm in arms.items():
            if other != width and (other > width or other in self.direct_only or width in self.direct_only):
                continue
            tokens = sum(n * (min(a, other - 1) + 1) for a, n in enumerate(counts)) / total
            arm.tokens = self._blend(arm.tokens, arm.token_samples, tokens, total)
            arm.token_samples += total

    def snapshot(self) -> dict:
        return {
            "reasons": dict(self.reasons),
            "buckets": {bucket: {"width": state.width, "switches": state.switches, "rounds": state.rounds,
                                 "tokens_per_second": {w: round(self._score(state, w), 1) for w in state.arms}}
                        for bucket, state in sorted(self.buckets.items())},
        }


class _NodeBucket:
    def __init__(self, nodes):
        self.nodes = nodes                    # the node count this batch-size group runs
        self.rounds = self.since_switch = self.switches = self.probe_left = 0
        self.probes = self.last_probe = 0     # probes started, and the round the last one started in
        self.recent = {}                      # batch size -> this node count's round time over its last few rounds
        self.prior = None                     # the round time before this one: (nodes, size, seconds, counted)
        self.large = self.small = 0.0         # tokens per request in large rounds: committed, and by the small tree
        self.kept_samples = 0
        self.kept_var = 0.0                   # spread of the share kept, per request
        self.kept_reads = 0                   # readbacks that spread is the mean of
        self.cost = self.cost_samples = 0.0   # the other node count's round time over `recent`, one sample a probe
        self.cost_var = 0.0                   # spread of the ratios `cost` is the mean of
        self.probe_sum = self.probe_rounds = 0.0    # the probe in progress: its ratios, and how many
        self.settled = False                  # on the large tree, and the small one measured as no better


class NodeController:
    """AX_BTREE_NODES_BY_BATCH=adaptive: per batch-size group, run batched tree rounds at `large`
    (FC1_TREE_N) or `small` nodes per request, whichever commits more tokens per second.

    Both numbers it compares are ratios taken under the same load, so neither goes stale when the
    workload changes:

    - tokens: the small tree is the best nodes of the large tree, so every large round also counts what
      the small tree would have committed. `kept` is that share, from large rounds only.
    - round time: the other node count runs in probes of `probe` consecutive rounds. Its round time is
      kept as a ratio to the current node count's last few rounds at the same batch size (a group
      spans several sizes, and a round of eight requests is not timed against rounds of five). A probe
      is one sample of that ratio, the mean of its rounds: they follow each other under one load and
      say the same thing, so counting each would overstate how well the ratio is known. A round
      is timed only when the round before it ran the same node count and batch size: the host returns
      before the GPU finishes, so the first interval after a change still holds the previous round's
      work, and a change of batch size has another request's prefill in it.
    - A round time counts when it agrees with the one before it within `agree`. Rounds at one node
      count and batch size differ by about 1%, but a round in which the host waits for the GPU once
      more takes nearly two round times and leaves a fraction of one to the next. Dropping only the
      long one, or only the short one, would bias the ratio.
    - A group on the small tree probes every `explore` rounds, which is also its only source of token
      counts. A group on the large tree counts tokens in its own rounds and probes at the same rate while
      the small tree may still be the better one. Once `min_samples / 2` probes say it is not, it
      probes every `8 * explore` rounds and has its tokens counted in part of its rounds (`counted`):
      its rounds are then close to those of a launch without the policy.
      Until the share kept has `min_samples` requests and the round time `min_samples / 4` probes, a
      group probes every `2 * probe` rounds, for at most `16 * min_samples` rounds: a group whose
      rounds never give a round time (the batch size changes every round) would otherwise spend half
      its rounds on the other node count for good.
    - The gap between two probes grows by 0, 1 or 2 rounds in turn, so probes do not stay in step
      with a load that repeats every few rounds.

    The small tree's gain is kept / (small time / large time). Both ratios are means of samples that
    scatter (the share kept more than the round time), and a mean crosses a fixed threshold by chance,
    so the small tree wins a group only when the gain less two standard errors exceeds 1 + margin.
    It loses the group again as soon as the gain itself is below 1 / (1 + margin): the large tree is
    what a launch without the policy runs, and going back to it needs no more than the estimate.
    A switch waits `cooldown` rounds for the next.
    """

    SPREAD = 2.0    # standard errors of the gain a decision has to clear

    def __init__(self, small, large, *, min_samples=32, margin=0.03, cooldown=50, explore=32, probe=4,
                 window=16, token_window=256, max_gap=2.0, min_gap=2e-4, agree=0.10):
        if not 0 < small < large:
            raise ValueError(f"adaptive tree sizes need small < large, got {small} and {large}")
        self.small, self.large = small, large
        self.min_samples, self.margin, self.cooldown = min_samples, margin, cooldown
        self.min_probes = max(2, -(-min_samples // 4))  # probes before the round-time ratio is used
        self.explore, self.probe = max(explore, 2 * probe), probe
        self.alpha, self.token_alpha = 2.0 / (window + 1), 2.0 / (token_window + 1)
        self.max_gap, self.min_gap, self.agree = max_gap, min_gap, agree
        self.buckets: dict[int, _NodeBucket] = {}
        self.reasons: dict[str, int] = {}

    def _bucket(self, bucket):
        found = self.buckets.get(bucket)
        if found is None:
            found = self.buckets[bucket] = _NodeBucket(self.large)
        return found

    def _other(self, nodes):
        return self.small if nodes == self.large else self.large

    def _blend(self, mean, samples, value, count, alpha=None):
        weight = max(count / (samples + count), 1.0 - (1.0 - (alpha or self.alpha)) ** count)
        return mean + (value - mean) * weight

    @staticmethod
    def kept(state) -> float:
        """Share of the large tree's committed tokens that the small tree would have committed."""
        return state.small / state.large if state.large > 0 else 0.0

    def error(self, state) -> float:
        """Standard error of the gain as a share of it: those of the round-time ratio and of the share
        kept, each over the samples its moving average spans."""
        if state.cost <= 0 or state.large <= 0 or state.small <= 0:
            return 0.0
        # cost_var is the spread about the mean of the same probes, which is one sample short.
        span = min(state.cost_samples, (2.0 - self.alpha) / self.alpha)
        time = state.cost_var / max(span - 1.0, 1.0) / state.cost ** 2 if span > 0 else 0.0
        span = min(state.kept_samples, (2.0 - self.token_alpha) / self.token_alpha)
        kept = state.kept_var / span / self.kept(state) ** 2 if span > 0 else 0.0
        return (time + kept) ** 0.5

    def gain(self, state, spread=0.0) -> float:
        """Tokens per second of the small tree over the large tree's, 0.0 until both ratios are measured.
        `spread` moves it by that many standard errors."""
        if state.kept_samples < self.min_samples or state.cost_samples < self.min_probes or state.cost <= 0:
            return 0.0
        small_time = state.cost if state.nodes == self.large else 1.0 / state.cost
        return self.kept(state) / small_time * (1.0 + spread * self.error(state))

    def choose(self, bucket: int) -> int:
        state = self._bucket(bucket)
        state.rounds += 1
        state.since_switch += 1
        if state.probe_left:
            state.probe_left -= 1
            reason, nodes = "probe", self._other(state.nodes)
        else:
            self._end_probe(state)      # the probe that ended with the last round counts in this decision
            gain = self.gain(state)
            fast = not gain and state.rounds <= 16 * self.min_samples
            # The large tree is settled when the gain plus two standard errors is still short of the
            # margin, over enough probes to outweigh a server's first rounds.
            # A group that never got a round time has nothing to settle and probes as rarely.
            settled = state.nodes == self.large and (not state.cost_samples or (
                state.cost_samples >= 2 * self.min_probes and self.gain(state, self.SPREAD) <= 1 + self.margin))
            state.settled = settled
            period = 2 * self.probe if fast else self.explore * (8 if settled else 1)
            if state.rounds - state.last_probe >= period + state.probes % 3:
                state.probe_left = self.probe - 1
                state.probes += 1
                state.last_probe = state.rounds
                reason, nodes = "probe", self._other(state.nodes)
            elif not gain:
                reason, nodes = "warmup", state.nodes
            elif state.since_switch <= self.cooldown:
                reason, nodes = "cooldown", state.nodes
            else:
                better = (self.gain(state, -self.SPREAD) > 1 + self.margin if state.nodes == self.large
                          else gain < 1 / (1 + self.margin))
                if better:
                    reason = "switch"
                    state.nodes = self._other(state.nodes)
                    state.recent = {size: seconds * state.cost for size, seconds in state.recent.items()}
                    state.cost_var /= state.cost ** 4      # the spread of 1 / ratio
                    state.cost = 1.0 / state.cost          # the old node count's time, as a ratio to the new
                    # The ratio is kept, its weight is not: the group has to measure the new arrangement
                    # before it settles, and its first rounds there count as much as the ones carried over.
                    state.cost_samples = min(state.cost_samples, self.min_probes)
                    state.prior = None      # the next round time has no round of the new arrangement before it
                    state.since_switch = 0
                    state.switches += 1
                else:
                    reason = "hold"
                nodes = state.nodes
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return nodes

    def observe_cost(self, bucket: int, nodes: int, seconds: float, size: int = 0, follows: bool = True):
        """Host time of a batched tree round of `size` requests. `follows`: the round before it ran the
        same node count with the same number of requests."""
        state = self._bucket(bucket)
        prior, state.prior = state.prior, None
        if not follows or nodes == state.nodes:
            self._end_probe(state)
        if not follows:
            return
        if not self.min_gap <= seconds <= self.max_gap:     # a gap with no running request
            self.reasons["cost_dropped"] = self.reasons.get("cost_dropped", 0) + 1
            return
        state.prior = (nodes, size, seconds, False)
        if prior is None or prior[:2] != (nodes, size):
            return
        if not 1.0 / (1.0 + self.agree) <= seconds / prior[2] <= 1.0 + self.agree:
            self.reasons["cost_dropped"] = self.reasons.get("cost_dropped", 0) + 1
            return
        for value in (seconds,) if prior[3] else (prior[2], seconds):
            recent = state.recent.get(size, 0.0)
            if nodes == state.nodes:
                state.recent[size] = value if not recent else recent + (value - recent) * 0.25
            elif recent:
                state.probe_sum += value / recent
                state.probe_rounds += 1
        state.prior = (nodes, size, seconds, True)

    def _end_probe(self, state):
        """The probe that just ended becomes one sample of the round-time ratio."""
        if not state.probe_rounds:
            return
        ratio = state.probe_sum / state.probe_rounds
        state.probe_sum, state.probe_rounds = 0.0, 0
        weight = max(1.0 / (state.cost_samples + 1), self.alpha)
        delta = ratio - state.cost if state.cost_samples else 0.0
        state.cost += delta * weight if state.cost_samples else ratio
        state.cost_var = (1.0 - weight) * (state.cost_var + weight * delta * delta)
        state.cost_samples += 1

    def counted(self, bucket: int) -> bool:
        """True when the group has settled on the large tree and its share kept spans the token window:
        its rounds are then counted in part, to see a change of workload. A group with no round time
        yet is settled in this sense (it cannot move), so it is counted in part too once the window is
        full; a group whose decision is open has every round counted."""
        state = self.buckets.get(bucket)
        return (state is not None and state.nodes == self.large and state.settled
                and state.kept_samples >= (2.0 - self.token_alpha) / self.token_alpha)

    def observe_kept(self, bucket: int, large_tokens: int, small_tokens: int, count: int):
        """Tokens `count` requests committed in large rounds, and what the small tree would have committed."""
        if count <= 0:
            return
        state = self._bucket(bucket)
        # The spread of the share kept, per request. A readback of `new` requests and the mean of the
        # `span` requests before it differ by that spread times 1 / new + 1 / span, in either order
        # of the two (neither counts for more than the token window). Each readback is one sample of it.
        if state.kept_samples and large_tokens > 0:
            window = (2.0 - self.token_alpha) / self.token_alpha
            span, new = min(state.kept_samples, window), min(count, window)
            delta = small_tokens / large_tokens - self.kept(state)
            weight = max(1.0 / (state.kept_reads + 1), 1.0 - (1.0 - self.token_alpha) ** count)
            state.kept_var += (delta * delta * new * span / (span + new) - state.kept_var) * weight
            state.kept_reads += 1
        # The two means move together, so their ratio follows a change of workload with the token window.
        state.large = self._blend(state.large, state.kept_samples, large_tokens / count, count, self.token_alpha)
        state.small = self._blend(state.small, state.kept_samples, small_tokens / count, count, self.token_alpha)
        state.kept_samples += count

    def snapshot(self) -> dict:
        return {
            "reasons": dict(self.reasons),
            "buckets": {bucket: {"nodes": state.nodes, "switches": state.switches, "rounds": state.rounds,
                                 "kept": round(self.kept(state), 3), "other_time": round(state.cost, 3),
                                 "gain_error": round(self.error(state), 4), "probes": int(state.cost_samples),
                                 "small_gain": round(self.gain(state), 3)}
                        for bucket, state in sorted(self.buckets.items())},
        }
