# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from haliax.jax_utils import named_call
from jax import random
from jax.sharding import PartitionSpec as P
from jax.sharding import auto_axes, reshard
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from levanter.analysis.backward_flow import (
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


class LayerMode(StrEnum):
    """The attention a layer runs."""

    SPARSE = "sparse"
    """Routed KV attention."""
    DENSE = "dense"
    SLIDING_WINDOW = "sliding_window"


class BlockSelection(StrEnum):
    """Which query heads share one routed set of KV blocks."""

    KV_GROUP = "kv_group"
    """The query heads of a GQA group sum their block scores and share one selection."""
    QUERY_HEAD = "query_head"
    """Every query head selects its own blocks, as MoBA does."""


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
    # Routed KV: the key sequence is cut into blocks of `kv_block_size` tokens, and each query attends only to the
    # `kv_top_k` blocks its router picks (its own block always among them). With kv_top_k * kv_block_size >= the
    # sequence length this is exactly dense causal attention. `kv_block_selection` sets whether the query heads of a
    # GQA group share one selection or, as in MoBA, each query head selects its own blocks.
    kv_block_size: int = 128
    kv_top_k: int = 4
    kv_block_selection: BlockSelection = BlockSelection.KV_GROUP
    # Training steps at the start during which routed layers run dense causal attention, the same `attention` call
    # as a dense G layer, on the same q, k and v. Only the training step applies it; evaluation always routes.
    dense_warmup_steps: int = 0
    # Routed layers build their [Q, K] logits for this many queries at a time, under remat, to bound activation
    # memory; None builds them for the whole sequence at once. The output is the same either way.
    attention_query_chunk: int | None = None
    # Interleaved local and global layers, one letter per layer. "L": RoPE and causal attention over the last
    # `sliding_window` keys. "G": no positional encoding (NoPE) and routed KV attention over the whole prefix, or
    # dense causal attention if not `route_global`. None makes every layer a RoPE routed KV layer.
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
        if self.kv_block_size <= 0:
            raise ValueError(f"kv_block_size must be positive, got {self.kv_block_size}")
        if self.kv_top_k <= 0:
            raise ValueError(f"kv_top_k must be positive, got {self.kv_top_k}")
        if self.dense_warmup_steps < 0:
            raise ValueError(f"dense_warmup_steps must be non-negative, got {self.dense_warmup_steps}")
        if self.attention_query_chunk is not None and self.attention_query_chunk <= 0:
            raise ValueError(f"attention_query_chunk must be positive, got {self.attention_query_chunk}")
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


class CausalSelfAttention(eqx.Module):
    w_q: jax.Array
    w_k: jax.Array
    w_v: jax.Array
    w_o: jax.Array
    cfg: GrugModelConfig = eqx.field(static=True)
    layer_index: int = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray, layer_index: int) -> "CausalSelfAttention":
        k_q, k_k, k_v, k_o = random.split(key, 4)
        d_model, n_heads, n_kv_heads, head_dim = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        return CausalSelfAttention(
            w_q=reshard(_init_weight(k_q, (d_model, n_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_k=reshard(_init_weight(k_k, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_v=reshard(_init_weight(k_v, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_o=reshard(_init_weight(k_o, (n_heads * head_dim, d_model), cfg.initializer_std), P("model", "data")),
            cfg=cfg,
            layer_index=layer_index,
        )

    @trace_grads
    @named_call
    def __call__(
        self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array, dense_attention: jax.Array | bool = False
    ) -> Float[Array, "B S D"]:
        """`dense_attention` (the dense warmup) makes a routed layer run dense causal attention instead."""
        cfg = self.cfg
        head_dim = cfg.inferred_head_dim
        seq_len = x.shape[1]
        mode = cfg.layer_mode(self.layer_index)

        q = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_q), "... (n d) -> ... n d", d=head_dim)
        k = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_k), "... (m d) -> ... m d", d=head_dim)
        v = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_v), "... (m d) -> ... m d", d=head_dim)
        if cfg.uses_rope(self.layer_index):
            q, k = apply_rotary_embedding(q, k, seq_len=seq_len, head_dim=head_dim, rope=cfg.rope)
        if mode == LayerMode.SLIDING_WINDOW:
            attn_out = attention(q, k, v, sliding_window_mask(mask, cfg.sliding_window))
        elif mode == LayerMode.DENSE:
            attn_out = attention(q, k, v, mask)
        else:
            attn_out = dense_warmup_switch(
                dense_attention,
                lambda: pin_like(attention(q, k, v, mask), q),
                lambda: routed_kv_attention(
                    q,
                    k,
                    v,
                    mask,
                    block_size=cfg.kv_block_size,
                    top_k=cfg.kv_top_k,
                    selection=cfg.kv_block_selection,
                    query_chunk=cfg.attention_query_chunk,
                ),
            )
        attn_out = rearrange(attn_out, "... n d -> ... (n d)")
        return jnp.einsum("bsh,hd->bsd", attn_out, self.w_o, out_sharding=Pbatch)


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


def routed_block_selection(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    allowed: Bool[Array, "B Q K"],
    *,
    block_size: int,
    top_k: int,
    selection: BlockSelection,
    query_positions: Int[Array, " Q"] | None = None,
) -> Bool[Array, "B Hkv G Q N"]:
    """Route each query to its `top_k` KV blocks, like an MoE router picks experts.

    A block's router score for a query is `q . mean(k over the block)`, which is the mean attention logit over the
    block. Scoring with the RoPE'd q and k keeps relative position in the score. The query's own block is always
    selected, and blocks with no key `allowed` for the query (future blocks, other documents) are never selected.
    With `BlockSelection.KV_GROUP` the query heads of a KV group sum their scores and share one selection (G is 1),
    so one set of KV blocks is read for the group; with `BlockSelection.QUERY_HEAD` each query head selects on its
    own (G is the group size). The selection is a hard top-k with no gradient; q and k still learn from the
    language-modeling loss through the attention over the selected blocks. `query_positions` are the positions of
    the rows of `q` and `allowed`, all positions by default.
    """
    batch, seq_len, num_kv_heads, head_dim = k.shape
    num_queries = q.shape[1]
    groups = q.shape[2] // num_kv_heads
    if query_positions is None:
        query_positions = jnp.arange(num_queries)
    num_blocks = -(-seq_len // block_size)
    pad = num_blocks * block_size - seq_len

    q = jax.lax.stop_gradient(q).astype(jnp.float32).reshape(batch, num_queries, num_kv_heads, groups, head_dim)
    k = jax.lax.stop_gradient(k).astype(jnp.float32)
    block_sums = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0))).reshape(
        batch, num_blocks, block_size, num_kv_heads, head_dim
    )
    block_sizes = jnp.minimum(seq_len - jnp.arange(num_blocks) * block_size, block_size)
    block_keys = block_sums.sum(axis=2) / block_sizes[None, :, None, None]
    scores = jnp.einsum("bqhgd,bnhd->bhgqn", q, block_keys)
    if selection == BlockSelection.KV_GROUP:
        scores = scores.sum(axis=2, keepdims=True)

    block_allowed = jnp.pad(allowed, ((0, 0), (0, 0), (0, pad))).reshape(batch, num_queries, num_blocks, block_size)
    block_allowed = block_allowed.any(axis=-1)[:, None, None, :, :]
    # The own block's mean key includes keys after the query. Forcing its selection keeps that future
    # information out of the ranking of the other blocks.
    own_block = (query_positions // block_size)[:, None] == jnp.arange(num_blocks)[None, :]
    scores = jnp.where(own_block, jnp.inf, scores)
    scores = jnp.where(block_allowed, scores, -jnp.inf)

    # Select by index, so ties still give exactly top_k blocks. A query with fewer than top_k allowed blocks also
    # draws disallowed ones here; the `block_allowed` mask drops them.
    top_blocks = jax.lax.top_k(scores, min(top_k, num_blocks))[1]
    selected = (top_blocks[..., None] == jnp.arange(num_blocks)).any(axis=-2)
    return jnp.logical_and(selected, block_allowed)


def _routed_kv_attention_math(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | jax.Array,
    *,
    block_size: int,
    top_k: int,
    selection: BlockSelection,
    query_chunk: int | None,
) -> Float[Array, "B Q Hq D"]:
    batch, seq_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    groups = num_q_heads // num_kv_heads

    allowed = mask.materialize_mask(seq_len, seq_len) if isinstance(mask, AttentionMask) else mask
    if allowed is None:
        allowed = jnp.ones((seq_len, seq_len), dtype=jnp.bool_)
    if allowed.dtype != jnp.bool_:
        raise ValueError("routed KV attention needs a boolean mask, not an additive bias")
    if allowed.ndim == 2:
        allowed = allowed[None]

    def rows(q: jax.Array, allowed: jax.Array, positions: jax.Array) -> jax.Array:
        num_queries = q.shape[1]
        allowed = jnp.broadcast_to(allowed, (batch, num_queries, seq_len))
        selected = routed_block_selection(
            q, k, allowed, block_size=block_size, top_k=top_k, selection=selection, query_positions=positions[0]
        )
        selected_keys = jnp.repeat(selected, block_size, axis=-1)[..., :seq_len]
        keep = jnp.logical_and(allowed[:, None, None, :, :], selected_keys)

        # One softmax over the union of the selected keys. MoBA computes the own block and the routed blocks
        # separately and merges them with an online softmax, which is the same result.
        q = q.reshape(batch, num_queries, num_kv_heads, groups, head_dim) * (1.0 / math.sqrt(head_dim))
        logits = jnp.einsum("bqhgd,bkhd->bhgqk", q, k, preferred_element_type=jnp.float32)
        logits = jnp.where(keep, logits, _MASKED_LOGIT)
        weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
        out = jnp.einsum("bhgqk,bkhd->bqhgd", weights, v)
        return out.reshape(batch, num_queries, num_q_heads, head_dim).astype(v.dtype)

    # Positions carry a size-1 batch axis so that their query axis is axis 1, like the other row arguments.
    return map_query_chunks(rows, query_chunk, q, allowed, jnp.arange(seq_len)[None])


def routed_kv_attention(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | jax.Array,
    *,
    block_size: int,
    top_k: int,
    selection: BlockSelection,
    query_chunk: int | None = None,
) -> Float[Array, "B Q Hq D"]:
    """Causal attention where each query sees only the KV blocks it is routed to.

    This materializes the [Q, K] logits, so it costs as much as dense reference attention. The sparsity is in the
    math only; turning it into a compute and KV-read saving needs a block-sparse kernel. `query_chunk` builds the
    logits that many queries at a time (see `map_query_chunks`), which bounds the memory and changes no value.
    """
    if q.shape[1] != k.shape[1]:
        raise ValueError("routed KV attention is self-attention: q and k need the same sequence length")
    fn = functools.partial(
        _routed_kv_attention_math, block_size=block_size, top_k=top_k, selection=selection, query_chunk=query_chunk
    )
    out_sharding = named_sharding_of(q)
    if out_sharding is None:
        return fn(q, k, v, mask)
    # As in reference attention: explicit axes cannot infer every contraction layout, so run under Auto axes
    # and pin the output layout.
    # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
    wrapped: Callable[..., Float[Array, "B Q Hq D"]] = auto_axes(fn, out_sharding=out_sharding)
    return wrapped(q, k, v, mask)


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
    ) -> Float[Array, "B S D"]:
        x = trace_backward_activation(x, "resid_in")
        x = x + self.attn(self.rms_attn(x), mask, dense_attention)
        x = trace_backward_activation(x, "resid_post_attn")
        x = x + self.mlp(self.rms_mlp(x))
        return trace_backward_activation(x, "resid_out")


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
    ) -> Float[Array, "B S D"]:
        """Return the final hidden states. `dense_attention` is the dense warmup of the routed layers."""
        if mask is None:
            mask = AttentionMask.causal()

        with jax.named_scope("token_embed"):
            hidden = self.token_embed.at[token_ids].get(out_sharding=Pbatch)
            hidden = log_backward_activation(hidden)
        for i, block in enumerate(self.blocks):
            with jax.named_scope(f"block_{i}"):
                block_fn = block if is_backward_flow_active() else eqx.filter_checkpoint(block)
                hidden = block_fn(hidden, mask, dense_attention)
        with jax.named_scope("final_norm"):
            hidden = self.final_norm(hidden)
            return log_backward_activation(hidden)

    @named_call
    def logits(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
    ) -> Float[Array, "B S V"]:
        hidden = self(token_ids, mask=mask)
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
        dense_attention: jax.Array | bool = False,
    ) -> jax.Array:
        """Compute next-token cross-entropy loss for a batch. `dense_attention` is the dense warmup."""
        hidden = self(token_ids, mask=mask, dense_attention=dense_attention)
        labels = jnp.pad(token_ids[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)
        if loss_weight is not None:
            loss_weight = loss_weight.astype(loss_dtype)

        return fused_linear_softmax_cross_entropy_loss(
            hidden,
            self.output_proj,
            labels,
            weight=loss_weight,
            reduction=reduction,
            logsumexp_weight=logsumexp_weight,
            dtype=loss_dtype,
            implementation=loss_implementation,
        )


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
    "BlockSelection",
    "CausalSelfAttention",
    "GrugModelConfig",
    "LayerMode",
    "RMSNorm",
    "Transformer",
    "debug_mesh_and_token_pspec",
    "dense_warmup_switch",
    "map_query_chunks",
    "pin_like",
    "routed_block_selection",
    "routed_kv_attention",
    "sliding_window_mask",
]
