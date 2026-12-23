# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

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
from levanter.grug.attention import AttentionMask, RotaryConfig, apply_rotary_embedding
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import Pbatch, Pembed_vocab, Plm_head, Plogits, unshard
from levanter.kernels.pallas.autotune_utils import named_sharding_of

# Fill for masked attention logits; finite so a fully masked (padding) row still softmaxes without NaNs.
_MASKED_LOGIT = -1e9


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
    # Routed partitions: every KV head has `n_partitions` learned centroids. Each key joins the partition of its
    # nearest centroid; each query reads the keys of its `partition_top_k` best partitions plus the last
    # `local_window` keys. With partition_top_k == n_partitions and uniform routing this is dense causal attention.
    n_partitions: int = 16
    partition_top_k: int = 2
    local_window: int = 128
    # Weight of the Switch-style load-balancing loss on key assignments, averaged over layers.
    router_aux_weight: float = 1e-2
    # Weight of a KL from the dense attention mass per partition to the query gate; 0 turns it off.
    router_distill_weight: float = 0.0

    def __post_init__(self) -> None:
        _ = self.inferred_head_dim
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


class RoutingStats(NamedTuple):
    """Per-layer router diagnostics. `load_balancing_loss` and `distill_loss` also enter the training loss."""

    load_balancing_loss: jax.Array
    distill_loss: jax.Array
    max_partition_fraction: jax.Array
    partition_entropy: jax.Array
    keys_per_query: jax.Array
    keys_fraction: jax.Array


class CausalSelfAttention(eqx.Module):
    w_q: jax.Array
    w_k: jax.Array
    w_v: jax.Array
    w_o: jax.Array
    centroids: jax.Array
    cfg: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "CausalSelfAttention":
        k_q, k_k, k_v, k_o, k_c = random.split(key, 5)
        d_model, n_heads, n_kv_heads, head_dim = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        return CausalSelfAttention(
            w_q=reshard(_init_weight(k_q, (d_model, n_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_k=reshard(_init_weight(k_k, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_v=reshard(_init_weight(k_v, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_o=reshard(_init_weight(k_o, (n_heads * head_dim, d_model), cfg.initializer_std), P("model", "data")),
            centroids=reshard(
                _init_weight(k_c, (n_kv_heads, cfg.n_partitions, head_dim), cfg.initializer_std), P(None, None, None)
            ),
            cfg=cfg,
        )

    @named_call
    def __call__(
        self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array
    ) -> tuple[Float[Array, "B S D"], RoutingStats]:
        # The backward-flow probes of `trace_grads`, written out because this call also returns router stats.
        x = log_backward_activation(x, site=ACT_IN)
        head_dim = self.cfg.inferred_head_dim
        seq_len = x.shape[1]

        q_content = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_q), "... (n d) -> ... n d", d=head_dim)
        k_content = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_k), "... (m d) -> ... m d", d=head_dim)
        v = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_v), "... (m d) -> ... m d", d=head_dim)
        q, k = apply_rotary_embedding(q_content, k_content, seq_len=seq_len, head_dim=head_dim, rope=self.cfg.rope)
        attn_out, stats = routed_partition_attention(
            q_content,
            k_content,
            q,
            k,
            v,
            self.centroids,
            mask,
            top_k=self.cfg.partition_top_k,
            local_window=self.cfg.local_window,
            compute_distill=self.cfg.router_distill_weight > 0,
        )
        attn_out = rearrange(attn_out, "... n d -> ... (n d)")
        out = jnp.einsum("bsh,hd->bsd", attn_out, self.w_o, out_sharding=Pbatch)
        return log_backward_activation(out), stats


def partition_routing(
    q_content: Float[Array, "B Q Hq D"],
    k_content: Float[Array, "B K Hkv D"],
    centroids: Float[Array, "Hkv P D"],
    *,
    top_k: int,
) -> PartitionRouting:
    """Assign keys to partitions and pick each query's `top_k` partitions, the way an MoE router picks experts.

    Routing reads the pre-RoPE q and k, so a key's partition depends on its content only, not on its position.
    Membership is `π_j = softmax(k_j · C / sqrt(D))` and a key's partition is the argmax. A key's partition depends
    on that key alone, so routing cannot carry information from later positions. The query heads of a KV group sum
    their gate logits `q · C / sqrt(D)` and share one selection, so the group reads one set of keys. The gate is a
    softmax over the selected logits only. Everything except the argmax and the top-k choice is differentiable, so
    the centroids and the q and k projections learn through the attention bias built from these.
    """
    batch, seq_len, num_kv_heads, head_dim = k_content.shape
    groups = q_content.shape[2] // num_kv_heads
    n_partitions = centroids.shape[1]
    scale = 1.0 / math.sqrt(head_dim)

    centroids = centroids.astype(jnp.float32)
    k_content = k_content.astype(jnp.float32)
    q_content = q_content.astype(jnp.float32).reshape(batch, seq_len, num_kv_heads, groups, head_dim)

    key_logits = jnp.einsum("bkhd,hpd->bhkp", k_content, centroids) * scale
    key_log_probs = jax.nn.log_softmax(key_logits, axis=-1)
    key_partition = jnp.argmax(key_logits, axis=-1)
    key_log_prob = jnp.take_along_axis(key_log_probs, key_partition[..., None], axis=-1)[..., 0]

    gate_logits = jnp.einsum("bqhgd,hpd->bhqp", q_content, centroids) * scale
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
) -> tuple[Float[Array, "B Q Hq D"], RoutingStats]:
    batch, seq_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    groups = num_q_heads // num_kv_heads
    n_partitions = centroids.shape[1]

    allowed = mask.materialize_mask(seq_len, seq_len) if isinstance(mask, AttentionMask) else mask
    if allowed is None:
        allowed = jnp.ones((seq_len, seq_len), dtype=jnp.bool_)
    if allowed.dtype != jnp.bool_:
        raise ValueError("routed partition attention needs a boolean mask, not an additive bias")
    allowed = jnp.broadcast_to(allowed, (batch, seq_len, seq_len))[:, None, :, :]

    routing = partition_routing(q_content, k_content, centroids, top_k=top_k)
    key_one_hot = jax.nn.one_hot(routing.key_partition, n_partitions, dtype=jnp.float32)
    key_selected = jnp.einsum("bhqp,bhkp->bhqk", routing.selected.astype(jnp.float32), key_one_hot) > 0
    key_log_gate = jnp.einsum("bhqp,bhkp->bhqk", routing.log_gates, key_one_hot)

    positions = jnp.arange(seq_len)
    local = (positions[:, None] - positions[None, :]) < local_window
    keep = jnp.logical_and(allowed, jnp.logical_or(key_selected, local))

    # Gated softmax: a routed key's logit gets log(top_k · g_e(q)) + log(P · π_j[e]). The constants center the bias
    # at 0 for uniform routing, so routed and local keys start on equal footing and full, uniform routing is exactly
    # dense attention. Local-window keys get no bias, even when their partition is selected: they are read whatever
    # the router does, so routing neither raises nor lowers them. The router's language-modeling gradient comes
    # from the routed keys.
    routed_bias = math.log(top_k) + key_log_gate + math.log(n_partitions) + routing.key_log_prob[:, :, None, :]
    bias = jnp.where(local, 0.0, routed_bias)

    q = q.reshape(batch, seq_len, num_kv_heads, groups, head_dim) * (1.0 / math.sqrt(head_dim))
    logits = jnp.einsum("bqhgd,bkhd->bhgqk", q, k, preferred_element_type=jnp.float32)
    routed_logits = jnp.where(keep[:, :, None], logits + bias[:, :, None], _MASKED_LOGIT)
    weights = jax.nn.softmax(routed_logits, axis=-1).astype(v.dtype)
    out = jnp.einsum("bhgqk,bkhd->bqhgd", weights, v)
    out = out.reshape(batch, seq_len, num_q_heads, head_dim).astype(v.dtype)

    if compute_distill:
        # Target: how dense attention spreads its mass over partitions, among the keys outside the local window. The
        # gate is trained as a softmax over all partitions so that the top-k choice itself moves toward that mass.
        dense = jax.nn.softmax(jnp.where(allowed[:, :, None], logits, _MASKED_LOGIT), axis=-1).mean(axis=2)
        dense = jax.lax.stop_gradient(jnp.where(local, 0.0, dense))
        mass = jnp.einsum("bhqk,bhkp->bhqp", dense, key_one_hot)
        total = mass.sum(axis=-1, keepdims=True)
        has_routed_keys = total[..., 0] > 1e-6
        target = mass / jnp.maximum(total, 1e-6)
        log_target = jnp.log(jnp.where(target > 0, target, 1.0))
        kl = jnp.sum(target * (log_target - jax.nn.log_softmax(routing.gate_logits, axis=-1)), axis=-1)
        distill_loss = jnp.sum(jnp.where(has_routed_keys, kl, 0.0)) / jnp.maximum(has_routed_keys.sum(), 1)
    else:
        distill_loss = jnp.zeros((), dtype=jnp.float32)

    fraction = key_one_hot.mean(axis=(0, 2))
    keys_read = keep.sum(axis=-1).astype(jnp.float32)
    keys_allowed = jnp.broadcast_to(allowed, keep.shape).sum(axis=-1).astype(jnp.float32)
    stats = RoutingStats(
        load_balancing_loss=load_balancing_loss(routing.key_partition, routing.key_probs),
        distill_loss=distill_loss,
        max_partition_fraction=jnp.mean(fraction.max(axis=-1)),
        partition_entropy=jnp.mean(-jnp.sum(fraction * jnp.log(jnp.where(fraction > 0, fraction, 1.0)), axis=-1)),
        keys_per_query=jnp.mean(keys_read),
        keys_fraction=jnp.mean(keys_read / jnp.maximum(keys_allowed, 1.0)),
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
) -> tuple[Float[Array, "B Q Hq D"], RoutingStats]:
    """Causal attention where each query reads its local window plus the keys of its `top_k` partitions.

    `q_content` and `k_content` are the pre-RoPE projections the router reads; `q` and `k` are the RoPE'd ones the
    attention logits use. This materializes the full [Q, K] logits, so it costs as much as dense reference
    attention. The sparsity is in the math only; saving compute and KV reads needs a gather or block-sparse kernel.
    """
    if q.shape[1] != k.shape[1]:
        raise ValueError("routed partition attention is self-attention: q and k need the same sequence length")
    fn = functools.partial(
        _routed_partition_attention_math, top_k=top_k, local_window=local_window, compute_distill=compute_distill
    )
    out_sharding = named_sharding_of(q)
    if out_sharding is None:
        return fn(q_content, k_content, q, k, v, centroids, mask)
    # As in reference attention: explicit axes cannot infer every contraction layout, so run under Auto axes
    # and pin the output layout. The stats are replicated scalars.
    scalar_sharding = NamedSharding(out_sharding.mesh, P())
    stats_sharding = RoutingStats(*([scalar_sharding] * len(RoutingStats._fields)))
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
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "Block":
        attn_key, mlp_key = random.split(key, 2)
        return Block(
            rms_attn=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            attn=CausalSelfAttention.init(cfg, key=attn_key),
            rms_mlp=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            mlp=MLP.init(cfg, key=mlp_key),
        )

    @named_call
    def __call__(
        self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array
    ) -> tuple[Float[Array, "B S D"], RoutingStats]:
        x = trace_backward_activation(x, "resid_in")
        attn_out, stats = self.attn(self.rms_attn(x), mask)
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
        blocks = tuple(Block.init(cfg, key=layer_key) for layer_key in block_keys)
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
    ) -> tuple[Float[Array, "B S D"], RoutingStats]:
        """Return the final hidden states and the router stats, stacked over layers."""
        if mask is None:
            mask = AttentionMask.causal()

        with jax.named_scope("token_embed"):
            hidden = self.token_embed.at[token_ids].get(out_sharding=Pbatch)
            hidden = log_backward_activation(hidden)
        layer_stats = []
        for i, block in enumerate(self.blocks):
            with jax.named_scope(f"block_{i}"):
                block_fn = block if is_backward_flow_active() else eqx.filter_checkpoint(block)
                hidden, stats = block_fn(hidden, mask)
                layer_stats.append(stats)
        with jax.named_scope("final_norm"):
            hidden = self.final_norm(hidden)
            hidden = log_backward_activation(hidden)
        return hidden, RoutingStats(*(jnp.stack(values) for values in zip(*layer_stats, strict=True)))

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
    ) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
        """Compute next-token cross-entropy plus the router losses for a batch.

        The router losses are added to reduced losses only; `reduction="none"` returns per-position cross-entropy.
        """
        hidden, stats = self(token_ids, mask=mask)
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
        aux_loss = self.config.router_aux_weight * jnp.mean(stats.load_balancing_loss)
        aux_loss = aux_loss + self.config.router_distill_weight * jnp.mean(stats.distill_loss)
        loss = cross_entropy_loss + aux_loss if reduction != "none" else cross_entropy_loss
        if not return_router_metrics:
            return loss
        return loss, _router_metrics(stats, cross_entropy_loss=cross_entropy_loss, aux_loss=aux_loss)


def _router_metrics(stats: RoutingStats, *, cross_entropy_loss: jax.Array, aux_loss: jax.Array) -> dict[str, jax.Array]:
    metrics = {
        "train/cross_entropy_loss": cross_entropy_loss,
        "train/router/aux_loss_weighted": aux_loss,
        "train/router/load_balancing_loss": jnp.mean(stats.load_balancing_loss),
        "train/router/distill_loss": jnp.mean(stats.distill_loss),
        "train/router/keys_per_query": jnp.mean(stats.keys_per_query),
        "train/router/keys_fraction": jnp.mean(stats.keys_fraction),
    }
    for name, values in stats._asdict().items():
        for i in range(values.shape[0]):
            metrics[f"train/router/layer_{i}/{name}"] = values[i]
    return metrics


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
    "GrugModelConfig",
    "PartitionRouting",
    "RMSNorm",
    "RoutingStats",
    "Transformer",
    "debug_mesh_and_token_pspec",
    "load_balancing_loss",
    "partition_routing",
    "routed_partition_attention",
]
