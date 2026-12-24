# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NamedTuple, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from haliax.jax_utils import named_call
from jax import random
from jax.sharding import NamedSharding, auto_axes, reshard
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from levanter.analysis.backward_flow import (
    ACT_IN,
    is_backward_flow_active,
    log_backward_activation,
    trace_backward_activation,
    trace_grads,
)
from levanter.grug.attention import AttentionMask, RotaryConfig, apply_rotary_embedding, attention
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import Pbatch, Pembed_vocab, Plm_head, Plogits, unshard
from levanter.kernels.pallas.autotune_utils import named_sharding_of

# Fill for masked attention logits; finite so a fully masked (padding) row still softmaxes without NaNs.
_MASKED_LOGIT = -1e9
T = TypeVar("T")
# Seed of the random re-seeding of dead centroids; the training step folds in its step number.
_CENTROID_RESEED_SEED = 0


class LayerMode(StrEnum):
    """The attention a layer runs."""

    SPARSE = "sparse"
    """Routed partition attention."""
    DENSE = "dense"
    SLIDING_WINDOW = "sliding_window"


class CentroidUpdate(StrEnum):
    """How the routing centroids change during training."""

    GRADIENT = "gradient"
    """The optimizer trains them through the routing bias and the load-balancing loss."""
    EMA = "ema"
    """A running k-means step after each optimizer step (`update_centroids`); they get no gradient."""
    FROZEN = "frozen"
    """They keep their random init: no gradient, no EMA and no weight decay."""


class CentroidEmaSource(StrEnum):
    """Which routing-space vectors the EMA centroids average."""

    KEYS = "keys"
    """Each key under its partition."""
    QUERIES = "queries"
    """Each query head under its group's top-1 partition. A key then joins the query cluster that scores it highest."""
    QUERIES_AND_KEYS = "queries_and_keys"


@dataclass(frozen=True)
class GrugModelConfig:
    """Hyperparameters for the Grug Llama-style transformer."""

    vocab_size: int
    hidden_dim: int = 2048
    intermediate_dim: int = 5632
    num_layers: int = 24
    num_heads: int = 16
    num_kv_heads: int = 16
    head_dim: int | None = None
    max_seq_len: int = 4096
    layer_norm_eps: float = 1e-5
    initializer_std: float = 0.02
    rope: RotaryConfig = dataclasses.field(default_factory=RotaryConfig)
    # Routed partitions: every KV head has `n_partitions` centroids. Each key joins the partition of its
    # nearest centroid; each query reads the keys of its `partition_top_k` best partitions plus the last
    # `local_window` keys. With partition_top_k == n_partitions and uniform routing this is dense causal attention.
    n_partitions: int = 16
    partition_top_k: int = 2
    local_window: int = 128
    # Weight of the Switch-style load-balancing loss on key assignments, averaged over routed layers.
    router_aux_weight: float = 1e-2
    # Weight of a KL from the dense attention mass per partition to the query gate; 0 turns it off.
    router_distill_weight: float = 0.0
    # None routes on scaled dot products of q, k and the centroids. A value routes on their cosine similarity times
    # this temperature, so no centroid wins on norm alone.
    router_cosine_temp: float | None = None
    # Adds a learned projection of the previous position's block input to the routing key, so a key can be filed
    # under the token before it. The routing key at j still reads nothing after j.
    router_key_prev_token: bool = False
    # False drops the gate and membership bias from routed keys: the routing is then a pure mask, and attention over
    # the keys read is plain softmax attention.
    router_bias: bool = True
    # How the centroids change during training; see CentroidUpdate.
    centroid_update: CentroidUpdate = CentroidUpdate.GRADIENT
    # EMA centroids only: the decay, the vectors averaged, and the share of its uniform load under which a partition
    # counts as dead and is re-seeded with a vector of the batch (0 never re-seeds).
    centroid_ema_decay: float = 0.99
    centroid_ema_source: CentroidEmaSource = CentroidEmaSource.KEYS
    centroid_reseed_fraction: float = 0.0
    # Training steps at the start during which routed layers run dense causal attention, the same `attention` call
    # as a dense G layer, on the same q, k and v, and the router losses are off. Routing still runs, so EMA
    # centroids keep tracking the batches. Only the training step applies it; evaluation always routes.
    dense_warmup_steps: int = 0
    # Routed layers build their [Q, K] logits for this many queries at a time, under remat, to bound activation
    # memory; None builds them for the whole sequence at once. The output is the same either way.
    attention_query_chunk: int | None = None
    # Interleaved local and global layers, one letter per layer. "L": RoPE and causal attention over the last
    # `sliding_window` keys. "G": no positional encoding (NoPE) and routed partition attention over the whole prefix,
    # or dense causal attention if not `route_global`. None makes every layer a RoPE routed partition layer.
    layer_pattern: str | None = None
    route_global: bool = True
    sliding_window: int = 32

    def __post_init__(self) -> None:
        _ = self.inferred_head_dim
        if self.layer_pattern is not None and (
            len(self.layer_pattern) != self.num_layers or set(self.layer_pattern) - {"L", "G"}
        ):
            raise ValueError(f"layer_pattern needs one L or G per layer, got {self.layer_pattern!r}")
        if self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")
        if self.router_cosine_temp is not None and self.router_cosine_temp <= 0:
            raise ValueError(f"router_cosine_temp must be positive, got {self.router_cosine_temp}")
        if not 0 <= self.centroid_ema_decay < 1:
            raise ValueError(f"centroid_ema_decay must be in [0, 1), got {self.centroid_ema_decay}")
        if self.centroid_reseed_fraction < 0:
            raise ValueError(f"centroid_reseed_fraction must be non-negative, got {self.centroid_reseed_fraction}")
        if self.dense_warmup_steps < 0:
            raise ValueError(f"dense_warmup_steps must be non-negative, got {self.dense_warmup_steps}")
        if self.attention_query_chunk is not None and self.attention_query_chunk <= 0:
            raise ValueError(f"attention_query_chunk must be positive, got {self.attention_query_chunk}")
        if self.n_partitions <= 0:
            raise ValueError(f"n_partitions must be positive, got {self.n_partitions}")
        if not 0 < self.partition_top_k <= self.n_partitions:
            raise ValueError(
                f"partition_top_k must be in [1, n_partitions={self.n_partitions}], got {self.partition_top_k}"
            )
        if self.local_window <= 0:
            raise ValueError(f"local_window must be positive so each query sees itself, got {self.local_window}")
        if self.router_aux_weight < 0:
            raise ValueError(f"router_aux_weight must be non-negative, got {self.router_aux_weight}")
        if self.router_distill_weight < 0:
            raise ValueError(f"router_distill_weight must be non-negative, got {self.router_distill_weight}")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads for grouped-query attention")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

    @property
    def inferred_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} is not divisible by num_heads={self.num_heads}; set head_dim explicitly"
            )
        return self.hidden_dim // self.num_heads

    def layer_mode(self, layer_index: int) -> LayerMode:
        if self.layer_pattern is None:
            return LayerMode.SPARSE
        if self.layer_pattern[layer_index] == "L":
            return LayerMode.SLIDING_WINDOW
        return LayerMode.SPARSE if self.route_global else LayerMode.DENSE

    def uses_rope(self, layer_index: int) -> bool:
        return self.layer_pattern is None or self.layer_pattern[layer_index] == "L"

    @property
    def sparse_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_layers) if self.layer_mode(i) == LayerMode.SPARSE)


class PartitionRouting(NamedTuple):
    """Router decisions for one layer. `Hkv` is the KV head and `P` the partition."""

    key_partition: Int[Array, "B Hkv K"]
    key_log_prob: Float[Array, "B Hkv K"]
    """log π_j[e(j)], the log membership of each key in its own partition."""
    key_probs: Float[Array, "B Hkv K P"]
    gate_logits: Float[Array, "B Hkv Q P"]
    selected: Bool[Array, "B Hkv Q P"]
    log_gates: Float[Array, "B Hkv Q P"]
    """log g(q) on the selected partitions (a softmax over them only), and 0 on the others."""


class CentroidEmaStats(NamedTuple):
    """One batch's routing-space vectors per partition, for the EMA centroid step. Computed outside autodiff."""

    assign_sum: Float[Array, "Hkv P D"]
    assign_count: Float[Array, "Hkv P"]
    sample: Float[Array, "Hkv N D"]
    """The first sequence's vectors, to re-seed dead partitions from."""


class RoutingStats(NamedTuple):
    """Per-layer router diagnostics. `load_balancing_loss` and `distill_loss` also enter the training loss."""

    load_balancing_loss: jax.Array
    distill_loss: jax.Array
    max_partition_fraction: jax.Array
    partition_entropy: jax.Array
    keys_per_query: jax.Array
    keys_fraction: jax.Array
    ema: CentroidEmaStats | None
    """Only with EMA centroids."""


# The scalar fields of RoutingStats, logged per layer.
_SCALAR_STATS = tuple(name for name in RoutingStats._fields if name != "ema")


class CausalSelfAttention(eqx.Module):
    w_q: jax.Array
    w_k: jax.Array
    w_v: jax.Array
    w_o: jax.Array
    # Sparse layers only.
    centroids: jax.Array | None
    w_prev: jax.Array | None
    cfg: GrugModelConfig = eqx.field(static=True)
    layer_index: int = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray, layer_index: int) -> "CausalSelfAttention":
        k_q, k_k, k_v, k_o, k_c = random.split(key, 5)
        d_model, n_heads, n_kv_heads, head_dim = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        sparse = cfg.layer_mode(layer_index) == LayerMode.SPARSE
        centroids = None
        if sparse:
            centroids = reshard(
                _init_weight(k_c, (n_kv_heads, cfg.n_partitions, head_dim), cfg.initializer_std), P(None, None, None)
            )
        w_prev = None
        if sparse and cfg.router_key_prev_token:
            w_prev = reshard(
                _init_weight(random.fold_in(k_c, 1), (d_model, n_kv_heads * head_dim), cfg.initializer_std),
                P("data", "model"),
            )
        return CausalSelfAttention(
            w_q=reshard(_init_weight(k_q, (d_model, n_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_k=reshard(_init_weight(k_k, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_v=reshard(_init_weight(k_v, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_o=reshard(_init_weight(k_o, (n_heads * head_dim, d_model), cfg.initializer_std), P("model", "data")),
            centroids=centroids,
            w_prev=w_prev,
            cfg=cfg,
            layer_index=layer_index,
        )

    @named_call
    def __call__(
        self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array, dense_attention: jax.Array | bool = False
    ) -> tuple[Float[Array, "B S D"], RoutingStats | None]:
        """Return the attention output and, in sparse layers, the router stats.

        `dense_attention` (the dense warmup) makes a sparse layer run dense causal attention instead.
        """
        # The backward-flow probes of `trace_grads`, written out because this call also returns router stats.
        x = log_backward_activation(x, site=ACT_IN)
        cfg = self.cfg
        head_dim = cfg.inferred_head_dim
        seq_len = x.shape[1]
        mode = cfg.layer_mode(self.layer_index)

        q_content = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_q), "... (n d) -> ... n d", d=head_dim)
        k_content = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_k), "... (m d) -> ... m d", d=head_dim)
        v = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_v), "... (m d) -> ... m d", d=head_dim)
        if cfg.uses_rope(self.layer_index):
            q, k = apply_rotary_embedding(q_content, k_content, seq_len=seq_len, head_dim=head_dim, rope=cfg.rope)
        else:
            q, k = q_content, k_content

        stats = None
        if mode == LayerMode.SLIDING_WINDOW:
            attn_out = attention(q, k, v, sliding_window_mask(mask, cfg.sliding_window))
        elif mode == LayerMode.DENSE:
            attn_out = attention(q, k, v, mask)
        else:
            assert self.centroids is not None
            k_route = k_content
            if cfg.router_key_prev_token:
                assert self.w_prev is not None
                x_prev = jnp.pad(x[:, :-1], ((0, 0), (1, 0), (0, 0)))
                k_prev = jnp.einsum("bsh,hd->bsd", x_prev, self.w_prev)
                k_route = k_route + rearrange(k_prev, "... (m d) -> ... m d", d=head_dim)
            centroids = self.centroids
            if cfg.centroid_update != CentroidUpdate.GRADIENT:
                centroids = jax.lax.stop_gradient(centroids)
            route = functools.partial(
                routed_partition_attention,
                q_content,
                k_route,
                q,
                k,
                v,
                centroids,
                mask,
                top_k=cfg.partition_top_k,
                local_window=cfg.local_window,
                compute_distill=cfg.router_distill_weight > 0,
                cosine_temp=cfg.router_cosine_temp,
                router_bias=cfg.router_bias,
                ema_source=cfg.centroid_ema_source if cfg.centroid_update == CentroidUpdate.EMA else None,
                query_chunk=cfg.attention_query_chunk,
            )

            def dense() -> tuple[jax.Array, RoutingStats]:
                # The router stats of the warmup: routing runs for the EMA step, attention reads every allowed key.
                _, warmup_stats = route(attend=False)
                return pin_like(attention(q, k, v, mask), q), warmup_stats

            attn_out, stats = dense_warmup_switch(dense_attention, dense, lambda: route(attend=True))
        attn_out = rearrange(attn_out, "... n d -> ... (n d)")
        out = jnp.einsum("bsh,hd->bsd", attn_out, self.w_o, out_sharding=Pbatch)
        return log_backward_activation(out), stats


def dense_warmup_switch(dense_attention: jax.Array | bool, dense_fn: Callable[[], T], sparse_fn: Callable[[], T]) -> T:
    """Run `dense_fn` during the dense warmup and `sparse_fn` after it.

    A Python bool picks the branch at trace time, so evaluation and runs without a warmup trace the sparse path
    alone. The training step passes a traced flag, and `lax.cond` runs one branch per step.
    """
    if isinstance(dense_attention, bool):
        return dense_fn() if dense_attention else sparse_fn()
    return jax.lax.cond(dense_attention, dense_fn, sparse_fn)


def pin_like(x: jax.Array, like: jax.Array) -> jax.Array:
    """Give `x` the layout of `like`, so that the dense branch returns the type the sparse branch does."""
    sharding = named_sharding_of(like)
    return x if sharding is None else reshard(x, sharding)


def map_query_chunks(fn: Callable[..., Any], chunk: int | None, *row_args: jax.Array) -> Any:
    """`fn(*row_args)`, computed `chunk` queries at a time.

    Every array in `row_args` and in the output has the query axis at position 1.
    Chunks run one after another under `lax.map`, each under remat, so the backward pass also holds one chunk's
    intermediates at a time. Each query's output depends only on its own row, so this changes no value.
    """
    seq_len = row_args[0].shape[1]
    if chunk is None or chunk >= seq_len:
        return fn(*row_args)
    if seq_len % chunk != 0:
        raise ValueError(f"the sequence length {seq_len} is not a multiple of the query chunk {chunk}")
    num_chunks = seq_len // chunk

    def split(x: jax.Array) -> jax.Array:
        return jnp.moveaxis(x.reshape(x.shape[0], num_chunks, chunk, *x.shape[2:]), 1, 0)

    def merge(y: jax.Array) -> jax.Array:
        y = jnp.moveaxis(y, 0, 1)
        return y.reshape(y.shape[0], seq_len, *y.shape[3:])

    chunks = jax.lax.map(jax.checkpoint(lambda args: fn(*args)), tuple(split(x) for x in row_args))
    return jax.tree.map(merge, chunks)


def sliding_window_mask(mask: AttentionMask | jax.Array, window: int) -> AttentionMask | jax.Array:
    """Restrict `mask` to each query's last `window` keys, itself included."""
    if isinstance(mask, AttentionMask):
        return mask.with_sliding_window(window)
    positions = jnp.arange(mask.shape[-1])
    return jnp.logical_and(mask, (positions[:, None] - positions[None, :]) < window)


def partition_routing(
    q_content: Float[Array, "B Q Hq D"],
    k_content: Float[Array, "B K Hkv D"],
    centroids: Float[Array, "Hkv P D"],
    *,
    top_k: int,
    cosine_temp: float | None = None,
) -> PartitionRouting:
    """Assign keys to partitions and pick each query's `top_k` partitions, the way an MoE router picks experts.

    Routing reads the pre-RoPE q and k, so a key's partition depends on its content only, not on its position.
    Membership is `π_j = softmax(k_j · C / sqrt(D))` and a key's partition is the argmax. A key's partition depends
    on that key alone, so routing cannot carry information from later positions. The query heads of a KV group sum
    their gate logits `q · C / sqrt(D)` and share one selection, so the group reads one set of keys. The gate is a
    softmax over the selected logits only. Everything except the argmax and the top-k choice is differentiable, so
    the centroids and the q and k projections learn through the attention bias built from these.

    With `cosine_temp`, q, k and the centroids are unit-normalized and the scale is `cosine_temp` (the group's gate
    logit is `cosine_temp` times its mean cosine) instead of `1 / sqrt(D)`.
    """
    batch, seq_len, num_kv_heads, head_dim = k_content.shape
    groups = q_content.shape[2] // num_kv_heads
    n_partitions = centroids.shape[1]
    key_scale = gate_scale = 1.0 / math.sqrt(head_dim)

    centroids = centroids.astype(jnp.float32)
    k_content = k_content.astype(jnp.float32)
    q_content = q_content.astype(jnp.float32).reshape(batch, seq_len, num_kv_heads, groups, head_dim)
    if cosine_temp is not None:
        centroids, k_content, q_content = _unit(centroids), _unit(k_content), _unit(q_content)
        key_scale, gate_scale = cosine_temp, cosine_temp / groups

    key_logits = jnp.einsum("bkhd,hpd->bhkp", k_content, centroids) * key_scale
    key_log_probs = jax.nn.log_softmax(key_logits, axis=-1)
    key_partition = jnp.argmax(key_logits, axis=-1)
    key_log_prob = jnp.take_along_axis(key_log_probs, key_partition[..., None], axis=-1)[..., 0]

    gate_logits = jnp.einsum("bqhgd,hpd->bhqp", q_content, centroids) * gate_scale
    top_logits, top_index = jax.lax.top_k(gate_logits, top_k)
    top_one_hot = jax.nn.one_hot(top_index, n_partitions, dtype=jnp.float32)
    selected = top_one_hot.sum(axis=-2) > 0
    log_gates = jnp.einsum("bhqt,bhqtp->bhqp", jax.nn.log_softmax(top_logits, axis=-1), top_one_hot)
    return PartitionRouting(
        key_partition=key_partition,
        key_log_prob=key_log_prob,
        key_probs=jnp.exp(key_log_probs),
        gate_logits=gate_logits,
        selected=selected,
        log_gates=log_gates,
    )


def _unit(x: jax.Array) -> jax.Array:
    return x * jax.lax.rsqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True) + 1e-12)


def load_balancing_loss(key_partition: Int[Array, "B Hkv K"], key_probs: Float[Array, "B Hkv K P"]) -> jax.Array:
    """Switch-Transformer load balance `P · Σ_e f_e · P_e` over keys, averaged over KV heads.

    `f_e` is the fraction of keys assigned to partition e and `P_e` the mean membership probability. The loss is 1
    for uniform assignment and approaches `P` when every key collapses into one partition. Only `P_e` carries
    gradient.
    """
    n_partitions = key_probs.shape[-1]
    fraction = jax.nn.one_hot(key_partition, n_partitions, dtype=jnp.float32).mean(axis=(0, 2))
    mean_prob = key_probs.mean(axis=(0, 2))
    return n_partitions * jnp.mean(jnp.sum(fraction * mean_prob, axis=-1))


def centroid_ema_stats(
    q_content: Float[Array, "B Q Hq D"],
    k_content: Float[Array, "B K Hkv D"],
    routing: PartitionRouting,
    *,
    source: CentroidEmaSource,
    cosine: bool,
) -> CentroidEmaStats:
    """Sum the routing-space vectors (unit vectors under cosine routing) assigned to each partition.

    A key counts under its partition. A query head counts under its group's top-1 partition, so each query adds one
    vector per head of the group.
    """
    batch, seq_len, num_kv_heads, head_dim = k_content.shape
    groups = q_content.shape[2] // num_kv_heads
    n_partitions = routing.key_probs.shape[-1]
    space = _unit if cosine else (lambda x: x)
    keys = jax.lax.stop_gradient(space(k_content.astype(jnp.float32)))
    queries = jax.lax.stop_gradient(space(q_content.astype(jnp.float32)))
    queries = queries.reshape(batch, seq_len, num_kv_heads, groups, head_dim)

    assign_sum = jnp.zeros((num_kv_heads, n_partitions, head_dim), jnp.float32)
    assign_count = jnp.zeros((num_kv_heads, n_partitions), jnp.float32)
    if source != CentroidEmaSource.QUERIES:
        key_one_hot = jax.nn.one_hot(routing.key_partition, n_partitions, dtype=jnp.float32)
        assign_sum = assign_sum + jnp.einsum("bhkp,bkhd->hpd", key_one_hot, keys)
        assign_count = assign_count + key_one_hot.sum(axis=(0, 2))
    if source != CentroidEmaSource.KEYS:
        query_one_hot = jax.nn.one_hot(jnp.argmax(routing.gate_logits, axis=-1), n_partitions, dtype=jnp.float32)
        assign_sum = assign_sum + jnp.einsum("bhqp,bqhgd->hpd", query_one_hot, queries)
        assign_count = assign_count + groups * query_one_hot.sum(axis=(0, 2))
    if source == CentroidEmaSource.QUERIES:
        sample = rearrange(queries[0], "q h g d -> h (q g) d")
    else:
        sample = rearrange(keys[0], "k h d -> h k d")
    return CentroidEmaStats(assign_sum=assign_sum, assign_count=assign_count, sample=sample)


def _routed_partition_attention_math(
    q_content: Float[Array, "B Q Hq D"],
    k_content: Float[Array, "B K Hkv D"],
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    centroids: Float[Array, "Hkv P D"],
    mask: AttentionMask | jax.Array,
    *,
    top_k: int,
    local_window: int,
    compute_distill: bool,
    cosine_temp: float | None,
    router_bias: bool,
    ema_source: CentroidEmaSource | None,
    query_chunk: int | None,
    attend: bool,
) -> tuple[Float[Array, "B Q Hq D"] | None, RoutingStats]:
    batch, seq_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    groups = num_q_heads // num_kv_heads
    n_partitions = centroids.shape[1]

    allowed = mask.materialize_mask(seq_len, seq_len) if isinstance(mask, AttentionMask) else mask
    if allowed is None:
        allowed = jnp.ones((seq_len, seq_len), dtype=jnp.bool_)
    if allowed.dtype != jnp.bool_:
        raise ValueError("routed partition attention needs a boolean mask, not an additive bias")
    if allowed.ndim == 2:
        allowed = allowed[None]

    routing = partition_routing(q_content, k_content, centroids, top_k=top_k, cosine_temp=cosine_temp)
    key_one_hot = jax.nn.one_hot(routing.key_partition, n_partitions, dtype=jnp.float32)

    def rows(
        q: jax.Array,
        allowed: jax.Array,
        selected: jax.Array,
        log_gates: jax.Array,
        gate_logits: jax.Array,
        positions: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        num_queries = q.shape[1]
        # The per-query router arrays come in as [B, Q, Hkv, P] so that the query axis is axis 1.
        selected, log_gates, gate_logits = (jnp.moveaxis(x, 1, 2) for x in (selected, log_gates, gate_logits))
        allowed = jnp.broadcast_to(allowed, (batch, num_queries, seq_len))[:, None, :, :]
        key_selected = jnp.einsum("bhqp,bhkp->bhqk", selected.astype(jnp.float32), key_one_hot) > 0
        key_log_gate = jnp.einsum("bhqp,bhkp->bhqk", log_gates, key_one_hot)

        local = (positions[0][:, None] - jnp.arange(seq_len)[None, :]) < local_window
        keep = jnp.logical_and(allowed, jnp.logical_or(key_selected, local))

        q = q.reshape(batch, num_queries, num_kv_heads, groups, head_dim) * (1.0 / math.sqrt(head_dim))
        logits = jnp.einsum("bqhgd,bkhd->bhgqk", q, k, preferred_element_type=jnp.float32)
        if router_bias:
            # Gated softmax: a routed key's logit gets log(top_k · g_e(q)) + log(P · π_j[e]). The constants center
            # the bias at 0 for uniform routing, so routed and local keys start on equal footing and full, uniform
            # routing is exactly dense attention. Local-window keys get no bias, even when their partition is
            # selected: they are read whatever the router does, so routing neither raises nor lowers them. The
            # router's language-modeling gradient comes from the routed keys.
            routed_bias = math.log(top_k) + key_log_gate + math.log(n_partitions) + routing.key_log_prob[:, :, None, :]
            bias = jnp.where(local, 0.0, routed_bias)
            logits = logits + bias[:, :, None]
        routed_logits = jnp.where(keep[:, :, None], logits, _MASKED_LOGIT)
        weights = jax.nn.softmax(routed_logits, axis=-1).astype(v.dtype)
        out = jnp.einsum("bhgqk,bkhd->bqhgd", weights, v)
        out = out.reshape(batch, num_queries, num_q_heads, head_dim).astype(v.dtype)

        if compute_distill:
            # Target: how dense attention spreads its mass over partitions, among the keys outside the local window.
            # The gate is trained as a softmax over all partitions so that the top-k choice itself moves toward that
            # mass.
            dense = jax.nn.softmax(jnp.where(allowed[:, :, None], logits, _MASKED_LOGIT), axis=-1).mean(axis=2)
            dense = jax.lax.stop_gradient(jnp.where(local, 0.0, dense))
            mass = jnp.einsum("bhqk,bhkp->bhqp", dense, key_one_hot)
            total = mass.sum(axis=-1, keepdims=True)
            has_routed_keys = total[..., 0] > 1e-6
            target = mass / jnp.maximum(total, 1e-6)
            log_target = jnp.log(jnp.where(target > 0, target, 1.0))
            kl = jnp.sum(target * (log_target - jax.nn.log_softmax(gate_logits, axis=-1)), axis=-1)
        else:
            kl = jnp.zeros(keep.shape[:-1], dtype=jnp.float32)
            has_routed_keys = jnp.zeros(keep.shape[:-1], dtype=jnp.bool_)
        keys_read = keep.sum(axis=-1).astype(jnp.float32)
        keys_allowed = jnp.broadcast_to(allowed, keep.shape).sum(axis=-1).astype(jnp.float32)
        # Per-query stats go out as [B, Q, Hkv], query axis 1.
        return out, tuple(jnp.moveaxis(x, 2, 1) for x in (keys_read, keys_allowed, kl, has_routed_keys))

    if attend:
        per_query = tuple(jnp.moveaxis(x, 2, 1) for x in (routing.selected, routing.log_gates, routing.gate_logits))
        # Positions carry a size-1 batch axis so that their query axis is axis 1, like the other row arguments.
        out, row_stats = map_query_chunks(rows, query_chunk, q, allowed, *per_query, jnp.arange(seq_len)[None])
        keys_read, keys_allowed, kl, has_routed_keys = (jnp.moveaxis(x, 1, 2) for x in row_stats)
        distill_loss = jnp.sum(jnp.where(has_routed_keys, kl, 0.0)) / jnp.maximum(has_routed_keys.sum(), 1)
    else:
        # The dense warmup reads every allowed key and has no distillation loss.
        out = None
        keys_allowed = jnp.broadcast_to(allowed[:, None], (batch, num_kv_heads, seq_len, seq_len))
        keys_allowed = keys_allowed.sum(axis=-1).astype(jnp.float32)
        keys_read = keys_allowed
        distill_loss = jnp.zeros((), dtype=jnp.float32)

    ema = None
    if ema_source is not None:
        ema = centroid_ema_stats(q_content, k_content, routing, source=ema_source, cosine=cosine_temp is not None)

    fraction = key_one_hot.mean(axis=(0, 2))
    stats = RoutingStats(
        load_balancing_loss=load_balancing_loss(routing.key_partition, routing.key_probs),
        distill_loss=distill_loss,
        max_partition_fraction=jnp.mean(fraction.max(axis=-1)),
        partition_entropy=jnp.mean(-jnp.sum(fraction * jnp.log(jnp.where(fraction > 0, fraction, 1.0)), axis=-1)),
        keys_per_query=jnp.mean(keys_read),
        keys_fraction=jnp.mean(keys_read / jnp.maximum(keys_allowed, 1.0)),
        ema=ema,
    )
    return out, stats


def routed_partition_attention(
    q_content: Float[Array, "B Q Hq D"],
    k_content: Float[Array, "B K Hkv D"],
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    centroids: Float[Array, "Hkv P D"],
    mask: AttentionMask | jax.Array,
    *,
    top_k: int,
    local_window: int,
    compute_distill: bool = False,
    cosine_temp: float | None = None,
    router_bias: bool = True,
    ema_source: CentroidEmaSource | None = None,
    query_chunk: int | None = None,
    attend: bool = True,
) -> tuple[Float[Array, "B Q Hq D"] | None, RoutingStats]:
    """Causal attention where each query reads its local window plus the keys of its `top_k` partitions.

    `q_content` and `k_content` are the vectors the router reads (the pre-RoPE projections); `q` and `k` are the ones
    the attention logits use. With `ema_source`, the stats carry the batch's vectors per partition for the EMA
    centroid step. This materializes the [Q, K] logits, so it costs as much as dense reference attention. The
    sparsity is in the math only; saving compute and KV reads needs a gather or block-sparse kernel. `query_chunk`
    builds the logits that many queries at a time (see `map_query_chunks`), which bounds the memory and changes no
    value. With `attend=False` only the routing runs: the output is None and the stats count every allowed key, as
    the dense warmup reads them.
    """
    if q.shape[1] != k.shape[1]:
        raise ValueError("routed partition attention is self-attention: q and k need the same sequence length")
    fn = functools.partial(
        _routed_partition_attention_math,
        top_k=top_k,
        local_window=local_window,
        compute_distill=compute_distill,
        cosine_temp=cosine_temp,
        router_bias=router_bias,
        ema_source=ema_source,
        query_chunk=query_chunk,
        attend=attend,
    )
    out_sharding = named_sharding_of(q)
    if out_sharding is None:
        return fn(q_content, k_content, q, k, v, centroids, mask)
    # As in reference attention: explicit axes cannot infer every contraction layout, so run under Auto axes
    # and pin the output layout. The stats are replicated.
    stats_sharding = NamedSharding(out_sharding.mesh, P())
    if not attend:
        # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
        routing_only: Callable[..., RoutingStats] = auto_axes(lambda *args: fn(*args)[1], out_sharding=stats_sharding)
        return None, routing_only(q_content, k_content, q, k, v, centroids, mask)
    # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
    wrapped: Callable[..., tuple[Float[Array, "B Q Hq D"], RoutingStats]] = auto_axes(
        fn, out_sharding=(out_sharding, stats_sharding)
    )
    return wrapped(q_content, k_content, q, k, v, centroids, mask)


class MLP(eqx.Module):
    mlp_up: jax.Array
    mlp_down: jax.Array

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "MLP":
        k_up, k_down = random.split(key, 2)
        d_model, d_ff = cfg.hidden_dim, cfg.intermediate_dim
        return MLP(
            mlp_up=reshard(_init_weight(k_up, (d_model, d_ff), cfg.initializer_std), P("data", "model")),
            mlp_down=reshard(_init_weight(k_down, (d_ff, d_model), cfg.initializer_std), P("model", "data")),
        )

    @trace_grads
    @named_call
    def __call__(self, x: Float[Array, "B S D"]) -> Float[Array, "B S D"]:
        up = jnp.einsum("bsh,hm->bsm", x, self.mlp_up)
        activated = jax.nn.relu(up)
        return jnp.einsum("bsm,mh->bsh", activated, self.mlp_down, out_sharding=Pbatch)


class RMSNorm(eqx.Module):
    weight: jax.Array
    eps: float = eqx.field(static=True)

    @staticmethod
    def init(dim: int, eps: float) -> "RMSNorm":
        return RMSNorm(weight=jnp.ones((dim,), dtype=jnp.float32), eps=eps)

    @named_call
    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        weight = unshard(self.weight)
        dtype = x.dtype
        x = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
        normed = x * jax.lax.rsqrt(variance + self.eps)
        return (normed * weight).astype(dtype)


class Block(eqx.Module):
    rms_attn: RMSNorm
    attn: CausalSelfAttention
    rms_mlp: RMSNorm
    mlp: MLP

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray, layer_index: int) -> "Block":
        attn_key, mlp_key = random.split(key, 2)
        return Block(
            rms_attn=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            attn=CausalSelfAttention.init(cfg, key=attn_key, layer_index=layer_index),
            rms_mlp=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            mlp=MLP.init(cfg, key=mlp_key),
        )

    @named_call
    def __call__(
        self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array, dense_attention: jax.Array | bool = False
    ) -> tuple[Float[Array, "B S D"], RoutingStats | None]:
        x = trace_backward_activation(x, "resid_in")
        attn_out, stats = self.attn(self.rms_attn(x), mask, dense_attention)
        x = x + attn_out
        x = trace_backward_activation(x, "resid_post_attn")
        x = x + self.mlp(self.rms_mlp(x))
        return trace_backward_activation(x, "resid_out"), stats


class Transformer(eqx.Module):
    token_embed: jax.Array
    output_proj: jax.Array
    blocks: tuple[Block, ...]
    final_norm: RMSNorm
    config: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "Transformer":
        embed_key, out_key, *block_keys = random.split(key, cfg.num_layers + 2)
        token_embed = reshard(
            _init_weight(embed_key, (cfg.vocab_size, cfg.hidden_dim), cfg.initializer_std), Pembed_vocab
        )
        output_proj = reshard(_init_weight(out_key, (cfg.hidden_dim, cfg.vocab_size), cfg.initializer_std), Plm_head)
        blocks = tuple(Block.init(cfg, key=layer_key, layer_index=i) for i, layer_key in enumerate(block_keys))
        final_norm = RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps)
        return Transformer(
            token_embed=token_embed,
            output_proj=output_proj,
            blocks=blocks,
            final_norm=final_norm,
            config=cfg,
        )

    @named_call
    def __call__(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
        dense_attention: jax.Array | bool = False,
    ) -> tuple[Float[Array, "B S D"], RoutingStats | None]:
        """Return the final hidden states and the router stats stacked over the sparse layers (None without any)."""
        if mask is None:
            mask = AttentionMask.causal()

        with jax.named_scope("token_embed"):
            hidden = self.token_embed.at[token_ids].get(out_sharding=Pbatch)
            hidden = log_backward_activation(hidden)
        layer_stats = []
        for i, block in enumerate(self.blocks):
            with jax.named_scope(f"block_{i}"):
                block_fn = block if is_backward_flow_active() else eqx.filter_checkpoint(block)
                hidden, stats = block_fn(hidden, mask, dense_attention)
                if stats is not None:
                    layer_stats.append(stats)
        with jax.named_scope("final_norm"):
            hidden = self.final_norm(hidden)
            hidden = log_backward_activation(hidden)
        if not layer_stats:
            return hidden, None
        return hidden, jax.tree.map(lambda *values: jnp.stack(values), *layer_stats)

    @named_call
    def logits(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
    ) -> Float[Array, "B S V"]:
        hidden, _ = self(token_ids, mask=mask)
        return jnp.einsum("bsh,hd->bsd", hidden, self.output_proj, out_sharding=Plogits)

    def next_token_loss(
        self,
        token_ids: Int[Array, "B S"],
        loss_weight: Float[Array, "B S"] | None,
        *,
        mask: AttentionMask | jax.Array | None = None,
        reduction: str = "mean",
        logsumexp_weight: float | None = None,
        loss_dtype: jnp.dtype = jnp.float32,
        loss_implementation: str | tuple[str, ...] | None = None,
        return_router_metrics: bool = False,
        dense_attention: jax.Array | bool = False,
    ) -> jax.Array | tuple[jax.Array, tuple[dict[str, jax.Array], RoutingStats | None]]:
        """Compute next-token cross-entropy plus the router losses for a batch.

        The router losses are added to reduced losses only; `reduction="none"` returns per-position cross-entropy.
        With `return_router_metrics`, also return the router metrics and the stacked stats the EMA centroid step
        reads. `dense_attention` is the dense warmup, which also turns the router losses off.
        """
        hidden, stats = self(token_ids, mask=mask, dense_attention=dense_attention)
        labels = jnp.pad(token_ids[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)
        if loss_weight is not None:
            loss_weight = loss_weight.astype(loss_dtype)

        cross_entropy_loss = fused_linear_softmax_cross_entropy_loss(
            hidden,
            self.output_proj,
            labels,
            weight=loss_weight,
            reduction=reduction,
            logsumexp_weight=logsumexp_weight,
            dtype=loss_dtype,
            implementation=loss_implementation,
        )
        aux_loss = jnp.zeros((), dtype=jnp.float32)
        if stats is not None:
            aux_loss = self.config.router_aux_weight * jnp.mean(stats.load_balancing_loss)
            aux_loss = aux_loss + self.config.router_distill_weight * jnp.mean(stats.distill_loss)
            # The dense warmup trains as the dense arm does: cross-entropy only.
            if dense_attention is not False:
                aux_loss = jnp.where(dense_attention, 0.0, aux_loss)
        loss = cross_entropy_loss + aux_loss if reduction != "none" else cross_entropy_loss
        if not return_router_metrics:
            return loss
        metrics = _router_metrics(
            stats, self.config.sparse_layers, cross_entropy_loss=cross_entropy_loss, aux_loss=aux_loss
        )
        return loss, (metrics, stats)


def _router_metrics(
    stats: RoutingStats | None,
    sparse_layers: tuple[int, ...],
    *,
    cross_entropy_loss: jax.Array,
    aux_loss: jax.Array,
) -> dict[str, jax.Array]:
    metrics = {"train/cross_entropy_loss": cross_entropy_loss, "train/router/aux_loss_weighted": aux_loss}
    if stats is None:
        return metrics
    metrics |= {
        "train/router/load_balancing_loss": jnp.mean(stats.load_balancing_loss),
        "train/router/distill_loss": jnp.mean(stats.distill_loss),
        "train/router/keys_per_query": jnp.mean(stats.keys_per_query),
        "train/router/keys_fraction": jnp.mean(stats.keys_fraction),
    }
    for name in _SCALAR_STATS:
        values = getattr(stats, name)
        for row, layer in enumerate(sparse_layers):
            metrics[f"train/router/layer_{layer}/{name}"] = values[row]
    return metrics


def update_centroids(
    model: Transformer, previous: Transformer, stats: RoutingStats | None, *, step: jax.Array
) -> Transformer:
    """Set the centroids after an optimizer step from `previous` (the params before it) and this batch's stats.

    Gradient-trained centroids keep the optimizer's update. Frozen and EMA centroids get no gradient, but weight
    decay would still move them, so they restart from `previous`. An EMA centroid then moves to
    `decay * c + (1 - decay) * mean(assigned vectors)`, a running k-means step; a partition assigned fewer than
    `centroid_reseed_fraction` of its uniform share is re-seeded with a random vector of the batch. Only the training
    step calls this, on training batches, so evaluation never moves the centroids.
    """
    cfg = model.config
    if cfg.centroid_update == CentroidUpdate.GRADIENT:
        return model
    blocks = list(model.blocks)
    for row, layer in enumerate(cfg.sparse_layers):
        centroids = previous.blocks[layer].attn.centroids
        assert centroids is not None
        if cfg.centroid_update == CentroidUpdate.EMA:
            assert stats is not None and stats.ema is not None
            old = centroids.astype(jnp.float32)
            count = stats.ema.assign_count[row]
            mean = stats.ema.assign_sum[row] / jnp.maximum(count, 1.0)[..., None]
            decay = cfg.centroid_ema_decay
            new = jnp.where(count[..., None] > 0, decay * old + (1 - decay) * mean, old)
            sample = stats.ema.sample[row]
            key = random.fold_in(random.fold_in(random.key(_CENTROID_RESEED_SEED), step), layer)
            index = random.randint(key, old.shape[:2], 0, sample.shape[1])
            reseed = jnp.take_along_axis(sample, index[..., None], axis=1)
            dead = count < cfg.centroid_reseed_fraction * count.sum(axis=-1, keepdims=True) / old.shape[1]
            new = jnp.where(dead[..., None], reseed, new)
            if cfg.router_cosine_temp is not None:
                new = _unit(new)
            centroids = new.astype(centroids.dtype)
        blocks[layer] = eqx.tree_at(lambda block: block.attn.centroids, blocks[layer], centroids)
    return eqx.tree_at(lambda m: m.blocks, model, tuple(blocks))


def _init_weight(key: PRNGKeyArray, shape: tuple[int, ...], std: float) -> Float[Array, "..."]:
    return std * random.truncated_normal(key, -3, 3, shape)


def debug_mesh_and_token_pspec(num_devices: int, model_axis_size: int = 1) -> tuple[jax.sharding.AbstractMesh, P]:
    """Return a small abstract mesh and token sharding for lowering contract tests."""
    if num_devices <= 0:
        raise ValueError(f"num_devices must be positive, got {num_devices}")
    if model_axis_size <= 0:
        raise ValueError(f"model_axis_size must be positive, got {model_axis_size}")
    if num_devices % model_axis_size != 0:
        raise ValueError(f"num_devices ({num_devices}) must be divisible by model_axis_size ({model_axis_size})")
    data_axis_size = num_devices // model_axis_size
    mesh = jax.sharding.AbstractMesh(
        axis_sizes=(1, data_axis_size, model_axis_size),
        axis_names=("replica_dcn", "data", "model"),
        axis_types=(
            jax.sharding.AxisType.Explicit,
            jax.sharding.AxisType.Explicit,
            jax.sharding.AxisType.Explicit,
        ),
    )
    return mesh, P(("replica_dcn", "data"), None)


__all__ = [
    "MLP",
    "Block",
    "CausalSelfAttention",
    "CentroidEmaSource",
    "CentroidEmaStats",
    "CentroidUpdate",
    "GrugModelConfig",
    "LayerMode",
    "PartitionRouting",
    "RMSNorm",
    "RoutingStats",
    "Transformer",
    "centroid_ema_stats",
    "debug_mesh_and_token_pspec",
    "dense_warmup_switch",
    "load_balancing_loss",
    "map_query_chunks",
    "partition_routing",
    "pin_like",
    "routed_partition_attention",
    "sliding_window_mask",
    "update_centroids",
]
