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
import numpy as np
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

# Fill for masked attention logits; finite so a fully masked row still softmaxes without NaNs.
_MASKED_LOGIT = -1e9
T = TypeVar("T")
# Branch order along the last axis of the gates.
_BRANCHES = ("cmp", "slc", "win")


class LayerMode(StrEnum):
    """The attention a layer runs."""

    SPARSE = "sparse"
    """Native Sparse Attention."""
    DENSE = "dense"
    SLIDING_WINDOW = "sliding_window"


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
    # Native Sparse Attention: each query mixes three branches through per-head sigmoid gates.
    # Compression: blocks of `compress_block` keys at stride `compress_stride` each become one key and one value.
    compress_block: int = 32
    compress_stride: int = 16
    # Selection: the sequence is cut into blocks of `select_block` keys and each query attends to `select_top_n` of
    # them, ranked by the compression branch's attention. The count includes the initial block and the query's
    # `select_local_blocks` most recent blocks (its own and the ones before it), which are always selected.
    select_block: int = 64
    select_top_n: int = 16
    select_local_blocks: int = 2
    # Sliding window: the last `window` keys, the query included.
    window: int = 512
    # Training steps at the start during which NSA layers run dense causal attention instead of the three gated
    # branches: the same `attention` call as a dense G layer, on q and the selection branch's k and v. The branch K/V
    # of compression and window, the compression maps and the gates then get no gradient. Only the training step
    # applies it; evaluation always runs NSA.
    dense_warmup_steps: int = 0
    # What the warmup runs. "dense": the dense G layer's `attention` on q and the selection K/V (the gates,
    # compression and window branches get no gradient). "dense_selection": all three gated branches, with the
    # selection branch reading every allowed key; only the block choice switches on after the warmup.
    dense_warmup_mode: str = "dense"
    # NSA layers build their [Q, K] and [Q, C] logits for this many queries at a time, under remat, to bound
    # activation memory; None builds them for the whole sequence at once. The output is the same either way.
    attention_query_chunk: int | None = None
    # False gives each branch its own K and V projections, as in the paper. True shares one K and V projection.
    shared_kv_branches: bool = False
    # Interleaved local and global layers, one letter per layer. "L": RoPE and causal attention over the last
    # `sliding_window` keys. "G": no positional encoding (NoPE) and NSA over the whole prefix, or dense causal
    # attention if not `route_global`. None makes every layer a RoPE NSA layer.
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
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads for grouped-query attention")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.inferred_head_dim % 2 != 0:
            raise ValueError("RoPE needs an even head_dim")
        for name in ("compress_block", "compress_stride", "select_block", "select_top_n", "window"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.compress_stride > self.compress_block:
            raise ValueError(
                f"compress_stride ({self.compress_stride}) must be at most compress_block ({self.compress_block}),"
                " or keys between compression blocks are skipped"
            )
        if self.compress_block % self.compress_stride != 0 or self.select_block % self.compress_stride != 0:
            raise ValueError(
                f"compress_block ({self.compress_block}) and select_block ({self.select_block}) must be multiples of"
                f" compress_stride ({self.compress_stride}) so compression blocks tile selection blocks"
            )
        if self.dense_warmup_steps < 0:
            raise ValueError(f"dense_warmup_steps must be non-negative, got {self.dense_warmup_steps}")
        if self.dense_warmup_mode not in ("dense", "dense_selection"):
            raise ValueError(f"dense_warmup_mode must be 'dense' or 'dense_selection', got {self.dense_warmup_mode!r}")
        if self.attention_query_chunk is not None and self.attention_query_chunk <= 0:
            raise ValueError(f"attention_query_chunk must be positive, got {self.attention_query_chunk}")
        if self.select_local_blocks <= 0:
            raise ValueError(f"select_local_blocks must be positive, got {self.select_local_blocks}")
        if self.select_top_n < 1 + self.select_local_blocks:
            raise ValueError(
                f"select_top_n ({self.select_top_n}) must cover the initial block and the"
                f" {self.select_local_blocks} local blocks"
            )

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
    # Selection-branch K and V. With shared_kv_branches they feed all three branches.
    w_k: jax.Array
    w_v: jax.Array
    # The rest are NSA-layer weights, None in dense and sliding-window layers.
    # Compression- and window-branch K and V; None with shared_kv_branches.
    w_k_cmp: jax.Array | None
    w_v_cmp: jax.Array | None
    w_k_win: jax.Array | None
    w_v_win: jax.Array | None
    # Compression map: per-position, per-channel pooling weights [block, Hkv, D], then a per-head [Hkv, D, D] linear.
    cmp_pool_k: jax.Array | None
    cmp_pool_v: jax.Array | None
    cmp_proj_k: jax.Array | None
    cmp_proj_v: jax.Array | None
    # Per-head branch gates from the block input: [d_model, Hq * 3], ordered as _BRANCHES.
    w_gate: jax.Array | None
    w_o: jax.Array
    cfg: GrugModelConfig = eqx.field(static=True)
    layer_index: int = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray, layer_index: int) -> "CausalSelfAttention":
        k_q, k_k, k_v, k_kc, k_vc, k_kw, k_vw, k_g, k_o = random.split(key, 9)
        d_model, n_heads, n_kv_heads, head_dim = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        std = cfg.initializer_std

        def kv_weight(k: PRNGKeyArray) -> jax.Array:
            return reshard(_init_weight(k, (d_model, n_kv_heads * head_dim), std), P("data", "model"))

        sparse = cfg.layer_mode(layer_index) == LayerMode.SPARSE
        independent = sparse and not cfg.shared_kv_branches

        # The compression map starts as mean pooling, so compressed keys start as MoBA-style block-mean keys. Each
        # weight gets its own buffer: the train step donates the state, and a buffer shared by two leaves cannot be
        # donated twice.
        def pool() -> jax.Array:
            return jnp.full((cfg.compress_block, n_kv_heads, head_dim), 1.0 / cfg.compress_block, dtype=jnp.float32)

        def proj() -> jax.Array:
            return jnp.broadcast_to(jnp.eye(head_dim, dtype=jnp.float32), (n_kv_heads, head_dim, head_dim))

        return CausalSelfAttention(
            w_q=reshard(_init_weight(k_q, (d_model, n_heads * head_dim), std), P("data", "model")),
            w_k=kv_weight(k_k),
            w_v=kv_weight(k_v),
            w_k_cmp=kv_weight(k_kc) if independent else None,
            w_v_cmp=kv_weight(k_vc) if independent else None,
            w_k_win=kv_weight(k_kw) if independent else None,
            w_v_win=kv_weight(k_vw) if independent else None,
            cmp_pool_k=pool() if sparse else None,
            cmp_pool_v=pool() if sparse else None,
            cmp_proj_k=proj() if sparse else None,
            cmp_proj_v=proj() if sparse else None,
            w_gate=(
                reshard(_init_weight(k_g, (d_model, n_heads * len(_BRANCHES)), std), P("data", None)) if sparse else None
            ),
            w_o=reshard(_init_weight(k_o, (n_heads * head_dim, d_model), std), P("model", "data")),
            cfg=cfg,
            layer_index=layer_index,
        )

    @trace_grads
    @named_call
    def __call__(
        self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array, dense_attention: jax.Array | bool = False
    ) -> Float[Array, "B S D"]:
        """`dense_attention` (the dense warmup) makes an NSA layer run dense causal attention instead."""
        cfg = self.cfg
        head_dim = cfg.inferred_head_dim
        seq_len = x.shape[1]
        mode = cfg.layer_mode(self.layer_index)
        rope = cfg.rope if cfg.uses_rope(self.layer_index) else None

        def heads(w: jax.Array) -> jax.Array:
            return rearrange(jnp.einsum("bsh,hd->bsd", x, w), "... (n d) -> ... n d", d=head_dim)

        q, k_slc, v_slc = heads(self.w_q), heads(self.w_k), heads(self.w_v)
        if mode != LayerMode.SPARSE:
            if rope is not None:
                q, k_slc = apply_rotary_embedding(q, k_slc, seq_len=seq_len, head_dim=head_dim, rope=rope)
            layer_mask = sliding_window_mask(mask, cfg.sliding_window) if mode == LayerMode.SLIDING_WINDOW else mask
            attn_out = rearrange(attention(q, k_slc, v_slc, layer_mask), "... n d -> ... (n d)")
            return jnp.einsum("bsh,hd->bsd", attn_out, self.w_o, out_sharding=Pbatch)

        # The selection branch's q and k with RoPE, if any: the warmup's dense attention reads them too.
        q_rope, k_slc_rope = q, k_slc
        if rope is not None:
            q_rope, k_slc_rope = apply_rotary_embedding(q, k_slc, seq_len=seq_len, head_dim=head_dim, rope=rope)

        def sparse(dense_selection: bool = False) -> jax.Array:
            assert self.cmp_pool_k is not None and self.cmp_pool_v is not None and self.w_gate is not None
            assert self.cmp_proj_k is not None and self.cmp_proj_v is not None
            if cfg.shared_kv_branches:
                k_cmp, v_cmp, k_win, v_win = k_slc, v_slc, k_slc_rope, v_slc
            else:
                assert self.w_k_cmp is not None and self.w_v_cmp is not None
                assert self.w_k_win is not None and self.w_v_win is not None
                k_cmp, v_cmp = heads(self.w_k_cmp), heads(self.w_v_cmp)
                k_win, v_win = heads(self.w_k_win), heads(self.w_v_win)
                if rope is not None:
                    k_win, _ = apply_rotary_embedding(k_win, k_win, seq_len=seq_len, head_dim=head_dim, rope=rope)

            # Compression reads the keys before RoPE; the compressed key then gets RoPE at its block's last position.
            k_cmp, v_cmp = compress_kv(
                k_cmp,
                v_cmp,
                self.cmp_pool_k,
                self.cmp_pool_v,
                self.cmp_proj_k,
                self.cmp_proj_v,
                compress_stride=cfg.compress_stride,
                rope=rope,
            )
            gates = jax.nn.sigmoid(jnp.einsum("bsh,hg->bsg", x, self.w_gate).astype(jnp.float32))
            gates = rearrange(gates, "... (n c) -> ... n c", c=len(_BRANCHES))
            return nsa_attention(
                q_rope,
                k_cmp,
                v_cmp,
                k_slc_rope,
                v_slc,
                k_win,
                v_win,
                gates,
                mask,
                compress_block=cfg.compress_block,
                compress_stride=cfg.compress_stride,
                select_block=cfg.select_block,
                select_top_n=cfg.select_top_n,
                select_local_blocks=cfg.select_local_blocks,
                window=cfg.window,
                query_chunk=cfg.attention_query_chunk,
                dense_selection=dense_selection,
            )

        if cfg.dense_warmup_mode == "dense_selection":
            warm = lambda: sparse(dense_selection=True)  # noqa: E731
        else:
            warm = lambda: pin_like(attention(q_rope, k_slc_rope, v_slc, mask), q)  # noqa: E731
        attn_out = dense_warmup_switch(dense_attention, warm, sparse)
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


def _compression_starts(seq_len: int, *, compress_block: int, compress_stride: int) -> np.ndarray:
    """Start positions of the compression blocks that fit entirely in the sequence."""
    if seq_len < compress_block:
        return np.zeros((0,), dtype=np.int32)
    return np.arange(0, seq_len - compress_block + 1, compress_stride, dtype=np.int32)


def _compression_index(seq_len: int, *, compress_block: int, compress_stride: int) -> np.ndarray:
    """[C, compress_block] positions of the keys each compression block reads."""
    starts = _compression_starts(seq_len, compress_block=compress_block, compress_stride=compress_stride)
    return starts[:, None] + np.arange(compress_block, dtype=np.int32)[None, :]


def _compress_kv_math(
    k: Float[Array, "B S Hkv D"],
    v: Float[Array, "B S Hkv D"],
    pool_k: Float[Array, "L Hkv D"],
    pool_v: Float[Array, "L Hkv D"],
    proj_k: Float[Array, "Hkv D D"],
    proj_v: Float[Array, "Hkv D D"],
    *,
    compress_stride: int,
    rope: RotaryConfig | None,
) -> tuple[Float[Array, "B C Hkv D"], Float[Array, "B C Hkv D"]]:
    seq_len, head_dim = k.shape[1], k.shape[-1]
    compress_block = pool_k.shape[0]
    index = _compression_index(seq_len, compress_block=compress_block, compress_stride=compress_stride)

    def compress(x: jax.Array, pool: jax.Array, proj: jax.Array) -> jax.Array:
        blocks = jnp.take(x, jnp.asarray(index), axis=1)  # B C L Hkv D
        # The per-position pooling weights are the intra-block position encoding: each offset in the block has
        # its own channel weights, so the compressed token can tell where in the block a key sat.
        pooled = jnp.einsum("bclhd,lhd->bchd", blocks, pool.astype(x.dtype))
        return jnp.einsum("bchd,hde->bche", pooled, proj.astype(x.dtype))

    k_cmp, v_cmp = compress(k, pool_k, proj_k), compress(v, pool_v, proj_v)
    if rope is None:
        return k_cmp, v_cmp
    # RoPE at the block's last position: the query-key score then sees the distance back to the newest key the
    # compressed token summarizes.
    block_end = jnp.asarray(index[:, -1] if index.shape[0] else np.zeros((0,), np.int32))
    k_cmp, _ = apply_rotary_embedding(
        k_cmp, k_cmp, seq_len=index.shape[0], head_dim=head_dim, rope=rope, position_ids=block_end
    )
    return k_cmp, v_cmp


def compress_kv(
    k: Float[Array, "B S Hkv D"],
    v: Float[Array, "B S Hkv D"],
    pool_k: Float[Array, "L Hkv D"],
    pool_v: Float[Array, "L Hkv D"],
    proj_k: Float[Array, "Hkv D D"],
    proj_v: Float[Array, "Hkv D D"],
    *,
    compress_stride: int,
    rope: RotaryConfig | None,
) -> tuple[Float[Array, "B C Hkv D"], Float[Array, "B C Hkv D"]]:
    """Map each block of `L` keys (and values) at stride `compress_stride` to one compressed key (and value).

    The map is a learned per-position, per-channel weighted sum over the block followed by a per-head linear layer.
    Only blocks that fit entirely in the sequence are compressed, so there are `(S - L) // stride + 1` of them.
    The compressed keys get `rope` at their block's last position; None leaves them without positional encoding.
    """
    fn = functools.partial(_compress_kv_math, compress_stride=compress_stride, rope=rope)
    out_sharding = named_sharding_of(k)
    if out_sharding is None:
        return fn(k, v, pool_k, pool_v, proj_k, proj_v)
    # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
    wrapped: Callable[..., tuple[jax.Array, jax.Array]] = auto_axes(fn, out_sharding=(out_sharding, out_sharding))
    return wrapped(k, v, pool_k, pool_v, proj_k, proj_v)


def _materialize_allowed(mask: AttentionMask | jax.Array, batch: int, seq_len: int) -> Bool[Array, "B Q K"]:
    allowed = mask.materialize_mask(seq_len, seq_len) if isinstance(mask, AttentionMask) else mask
    if allowed is None:
        allowed = jnp.ones((seq_len, seq_len), dtype=jnp.bool_)
    if allowed.dtype != jnp.bool_:
        raise ValueError("NSA attention needs a boolean mask, not an additive bias")
    return jnp.broadcast_to(allowed, (batch, seq_len, seq_len))


def compressed_token_allowed(
    allowed: Bool[Array, "B Q K"], *, compress_block: int, compress_stride: int
) -> Bool[Array, "B Q C"]:
    """A query may read a compressed token only if it may read every key of the token's block.

    Under the causal mask this means the block ends at or before the query, so a block that straddles the query
    position never leaks the keys after it. It also keeps blocks that straddle a document boundary out.
    """
    index = _compression_index(allowed.shape[-1], compress_block=compress_block, compress_stride=compress_stride)
    return jnp.take(allowed, jnp.asarray(index), axis=2).all(axis=-1)


def _selection_overlap(seq_len: int, *, compress_block: int, compress_stride: int, select_block: int) -> np.ndarray:
    """[C, N] number of keys compression block c shares with selection block n."""
    starts = _compression_starts(seq_len, compress_block=compress_block, compress_stride=compress_stride)
    num_blocks = -(-seq_len // select_block)
    sel_starts = np.arange(num_blocks) * select_block
    lo = np.maximum(starts[:, None], sel_starts[None, :])
    hi = np.minimum(starts[:, None] + compress_block, sel_starts[None, :] + select_block)
    return np.maximum(hi - lo, 0).astype(np.float32)


def _masked_attention(
    q: Float[Array, "B Q Hkv G D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    keep: Bool[Array, "B H Q K"],  # H is Hkv or 1
) -> tuple[Float[Array, "B Q Hkv G D"], Float[Array, "B Hkv G Q K"]]:
    """Softmax attention over the kept keys; a query with no kept key gets zero output and zero weights."""
    logits = jnp.einsum("bqhgd,bkhd->bhgqk", q, k, preferred_element_type=jnp.float32)
    keep = keep[:, :, None, :, :]
    logits = jnp.where(keep, logits, _MASKED_LOGIT)
    weights = jnp.where(keep.any(axis=-1, keepdims=True), jax.nn.softmax(logits, axis=-1), 0.0)
    out = jnp.einsum("bhgqk,bkhd->bqhgd", weights.astype(v.dtype), v)
    return out, weights


def nsa_block_selection(
    q: Float[Array, "B Q Hq D"],
    k_cmp: Float[Array, "B C Hkv D"],
    allowed: Bool[Array, "B Q K"],
    *,
    compress_block: int,
    compress_stride: int,
    select_block: int,
    select_top_n: int,
    select_local_blocks: int,
    query_positions: Int[Array, " Q"] | None = None,
) -> Bool[Array, "B Hkv Q N"]:
    """Pick each query's `select_top_n` selection blocks from the compression branch's attention.

    A selection block's importance is the compression branch's attention probability summed over the compressed
    tokens whose blocks overlap it, each weighted by the number of keys the two blocks share. The query heads of a
    GQA group sum their importances, so the group shares one selection and reads one set of KV blocks. The initial
    block and the query's `select_local_blocks` most recent blocks are always selected; blocks with no key the
    base mask allows (future blocks, other documents) never are. The top-n choice carries no gradient: the
    compression branch learns its keys from the language-modeling loss through its own output, and the selection
    follows. `query_positions` are the positions of the rows of `q` and `allowed`, all positions by default.
    """
    batch, num_queries, num_q_heads, head_dim = q.shape
    seq_len = allowed.shape[-1]
    num_kv_heads = k_cmp.shape[2]
    groups = num_q_heads // num_kv_heads
    num_blocks = -(-seq_len // select_block)
    pad = num_blocks * select_block - seq_len
    if query_positions is None:
        query_positions = jnp.arange(num_queries)

    q = jax.lax.stop_gradient(q).reshape(batch, num_queries, num_kv_heads, groups, head_dim)
    q = q * (1.0 / math.sqrt(head_dim))
    k_cmp = jax.lax.stop_gradient(k_cmp)
    cmp_allowed = compressed_token_allowed(allowed, compress_block=compress_block, compress_stride=compress_stride)
    _, p_cmp = _masked_attention(q, k_cmp, k_cmp, cmp_allowed[:, None])
    overlap = _selection_overlap(
        seq_len, compress_block=compress_block, compress_stride=compress_stride, select_block=select_block
    )
    scores = jnp.einsum("bhgqc,cn->bhqn", p_cmp, jnp.asarray(overlap))

    block_allowed = jnp.pad(allowed, ((0, 0), (0, 0), (0, pad))).reshape(batch, num_queries, num_blocks, select_block)
    block_allowed = block_allowed.any(axis=-1)[:, None, :, :]
    own_block = (query_positions // select_block)[:, None]
    blocks = jnp.arange(num_blocks)[None, :]
    forced = (blocks == 0) | ((blocks <= own_block) & (blocks > own_block - select_local_blocks))
    scores = jnp.where(forced, jnp.inf, scores)
    scores = jnp.where(block_allowed, scores, -jnp.inf)

    # Take indices rather than thresholding at the k-th score so ties never select more than top-n blocks.
    top = jax.lax.top_k(scores, min(select_top_n, num_blocks))[1]
    selected = jax.nn.one_hot(top, num_blocks, dtype=jnp.bool_).any(axis=-2)
    return jnp.logical_and(selected, block_allowed)


def _nsa_attention_math(
    q: Float[Array, "B Q Hq D"],
    k_cmp: Float[Array, "B C Hkv D"],
    v_cmp: Float[Array, "B C Hkv D"],
    k_slc: Float[Array, "B K Hkv D"],
    v_slc: Float[Array, "B K Hkv D"],
    k_win: Float[Array, "B K Hkv D"],
    v_win: Float[Array, "B K Hkv D"],
    gates: Float[Array, "B Q Hq 3"],
    mask: AttentionMask | jax.Array,
    *,
    compress_block: int,
    compress_stride: int,
    select_block: int,
    select_top_n: int,
    select_local_blocks: int,
    window: int,
    query_chunk: int | None,
    dense_selection: bool = False,
) -> Float[Array, "B Q Hq D"]:
    batch, seq_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k_slc.shape[2]
    groups = num_q_heads // num_kv_heads
    allowed = _materialize_allowed(mask, batch, seq_len)

    def rows(q: jax.Array, allowed: jax.Array, gates: jax.Array, positions: jax.Array) -> jax.Array:
        num_queries = q.shape[1]
        q_grouped = q.reshape(batch, num_queries, num_kv_heads, groups, head_dim) * (1.0 / math.sqrt(head_dim))
        cmp_allowed = compressed_token_allowed(allowed, compress_block=compress_block, compress_stride=compress_stride)
        out_cmp, _ = _masked_attention(q_grouped, k_cmp, v_cmp, cmp_allowed[:, None])

        selected = nsa_block_selection(
            q,
            k_cmp,
            allowed,
            compress_block=compress_block,
            compress_stride=compress_stride,
            select_block=select_block,
            select_top_n=select_top_n,
            select_local_blocks=select_local_blocks,
            query_positions=positions[0],
        )
        selected_keys = jnp.repeat(selected, select_block, axis=-1)[..., :seq_len]
        if dense_selection:
            selected_keys = jnp.ones_like(selected_keys)
        out_slc, _ = _masked_attention(q_grouped, k_slc, v_slc, jnp.logical_and(allowed[:, None], selected_keys))

        distance = positions[0][:, None] - jnp.arange(seq_len)[None, :]
        in_window = distance < window
        out_win, _ = _masked_attention(q_grouped, k_win, v_win, jnp.logical_and(allowed, in_window)[:, None])

        gates = gates.reshape(batch, num_queries, num_kv_heads, groups, len(_BRANCHES)).astype(jnp.float32)
        out = gates[..., 0:1] * out_cmp + gates[..., 1:2] * out_slc + gates[..., 2:3] * out_win
        return out.reshape(batch, num_queries, num_q_heads, head_dim).astype(v_slc.dtype)

    # Positions carry a size-1 batch axis so that their query axis is axis 1, like the other row arguments.
    return map_query_chunks(rows, query_chunk, q, allowed, gates, jnp.arange(seq_len)[None])


def nsa_attention(
    q: Float[Array, "B Q Hq D"],
    k_cmp: Float[Array, "B C Hkv D"],
    v_cmp: Float[Array, "B C Hkv D"],
    k_slc: Float[Array, "B K Hkv D"],
    v_slc: Float[Array, "B K Hkv D"],
    k_win: Float[Array, "B K Hkv D"],
    v_win: Float[Array, "B K Hkv D"],
    gates: Float[Array, "B Q Hq 3"],
    mask: AttentionMask | jax.Array,
    *,
    compress_block: int,
    compress_stride: int,
    select_block: int,
    select_top_n: int,
    select_local_blocks: int,
    window: int,
    query_chunk: int | None = None,
    dense_selection: bool = False,
) -> Float[Array, "B Q Hq D"]:
    """Native Sparse Attention: `sum_c gates[..., c] * Attn_c` over the compression, selection and window branches.

    In RoPE layers `q`, `k_slc` and `k_win` carry RoPE; `k_cmp` and `v_cmp` come from `compress_kv`. The selection
    and window branches each materialize the `[Q, K]` logits and mask them, so this costs more than dense reference
    attention; the sparsity is in the math only. `query_chunk` builds the logits that many queries at a time (see
    `map_query_chunks`), which bounds the memory and changes no value.
    """
    if q.shape[1] != k_slc.shape[1]:
        raise ValueError("NSA attention is self-attention: q and k need the same sequence length")
    fn = functools.partial(
        _nsa_attention_math,
        compress_block=compress_block,
        compress_stride=compress_stride,
        select_block=select_block,
        select_top_n=select_top_n,
        select_local_blocks=select_local_blocks,
        window=window,
        query_chunk=query_chunk,
        dense_selection=dense_selection,
    )
    out_sharding = named_sharding_of(q)
    if out_sharding is None:
        return fn(q, k_cmp, v_cmp, k_slc, v_slc, k_win, v_win, gates, mask)
    # As in reference attention: explicit axes cannot infer every contraction layout, so run under Auto axes
    # and pin the output layout.
    # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
    wrapped: Callable[..., Float[Array, "B Q Hq D"]] = auto_axes(fn, out_sharding=out_sharding)
    return wrapped(q, k_cmp, v_cmp, k_slc, v_slc, k_win, v_win, gates, mask)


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
        """Return the final hidden states. `dense_attention` is the dense warmup of the NSA layers."""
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
    "CausalSelfAttention",
    "GrugModelConfig",
    "LayerMode",
    "RMSNorm",
    "Transformer",
    "compress_kv",
    "compressed_token_allowed",
    "debug_mesh_and_token_pspec",
    "dense_warmup_switch",
    "map_query_chunks",
    "nsa_attention",
    "nsa_block_selection",
    "pin_like",
    "sliding_window_mask",
]
