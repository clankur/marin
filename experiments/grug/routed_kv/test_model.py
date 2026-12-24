# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from levanter.grug.attention import AttentionMask, reference_attention
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.routed_kv.model import (
    GrugModelConfig,
    Transformer,
    routed_block_selection,
    routed_kv_attention,
)

BATCH = 2
SEQ_LEN = 16
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 8


def _qkv(seed: int = 0) -> tuple[jax.Array, jax.Array, jax.Array]:
    k_q, k_k, k_v = jax.random.split(jax.random.key(seed), 3)
    q = jax.random.normal(k_q, (BATCH, SEQ_LEN, NUM_Q_HEADS, HEAD_DIM), dtype=jnp.float32)
    k = jax.random.normal(k_k, (BATCH, SEQ_LEN, NUM_KV_HEADS, HEAD_DIM), dtype=jnp.float32)
    v = jax.random.normal(k_v, (BATCH, SEQ_LEN, NUM_KV_HEADS, HEAD_DIM), dtype=jnp.float32)
    return q, k, v


def _causal_allowed() -> jax.Array:
    return jnp.broadcast_to(jnp.tril(jnp.ones((SEQ_LEN, SEQ_LEN), dtype=jnp.bool_)), (BATCH, SEQ_LEN, SEQ_LEN))


def test_enough_blocks_is_dense_causal_attention():
    q, k, v = _qkv()
    segment_ids = jnp.array([[0] * 6 + [1] * 10, [0] * 11 + [1] * 5], dtype=jnp.int32)
    for mask in (AttentionMask.causal(), AttentionMask.causal().with_segment_ids(segment_ids)):
        # Blocks of 3 leave a partial trailing block of one key; a single block of 16 is the whole sequence.
        for block_size, top_k in ((4, 4), (3, 6), (16, 1)):
            routed = routed_kv_attention(q, k, v, mask, block_size=block_size, top_k=top_k)
            dense = reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
            np.testing.assert_allclose(routed, dense, rtol=1e-5, atol=1e-5)


def test_selection_keeps_own_block_and_top_k_past_blocks():
    q, k, _ = _qkv()
    block_size, top_k = 2, 3
    selected = routed_block_selection(q, k, _causal_allowed(), block_size=block_size, top_k=top_k)
    num_blocks = SEQ_LEN // block_size
    assert selected.shape == (BATCH, NUM_KV_HEADS, SEQ_LEN, num_blocks)

    own_block = jnp.arange(SEQ_LEN) // block_size
    blocks = jnp.arange(num_blocks)
    np.testing.assert_array_equal(selected[..., jnp.arange(SEQ_LEN), own_block], True)
    np.testing.assert_array_equal(jnp.where(blocks[None, :] > own_block[:, None], selected, False), False)
    expected_count = jnp.broadcast_to(jnp.minimum(own_block + 1, top_k), selected.shape[:-1])
    np.testing.assert_array_equal(selected.sum(-1), expected_count)


def test_selection_ranks_past_blocks_by_mean_logit():
    # One KV head, one query head. The query points along the first axis; block 1 has the largest mean key on
    # that axis, so it is the block picked besides the query's own block.
    block_size = 2
    q = jnp.zeros((1, 8, 1, 2)).at[..., 0].set(1.0)
    k = jnp.zeros((1, 8, 1, 2)).at[0, :, 0, 0].set(jnp.array([0.0, 0.0, 3.0, 1.0, -1.0, 0.0, 9.0, 9.0]))
    allowed = jnp.tril(jnp.ones((8, 8), dtype=jnp.bool_))[None]
    selected = routed_block_selection(q, k, allowed, block_size=block_size, top_k=2)
    np.testing.assert_array_equal(selected[0, 0, 7], [False, True, False, True])
    np.testing.assert_array_equal(selected[0, 0, 5], [False, True, True, False])


def test_routing_reads_no_future_and_no_unselected_keys():
    q, k, v = _qkv()
    block_size, top_k = 2, 2
    mask = AttentionMask.causal()
    out = routed_kv_attention(q, k, v, mask, block_size=block_size, top_k=top_k)

    # Keys and values after position 6 must not change outputs up to position 6, including through the router
    # (the query's own block mean contains position 7).
    noise = jax.random.normal(jax.random.key(1), k.shape)
    future = (jnp.arange(SEQ_LEN) > 6)[None, :, None, None]
    out_future = routed_kv_attention(
        q, jnp.where(future, k + 10 * noise, k), jnp.where(future, v + noise, v), mask, block_size=2, top_k=2
    )
    np.testing.assert_allclose(out_future[:, :7], out[:, :7], rtol=1e-6, atol=1e-6)

    # Values in blocks a query was not routed to do not reach that query.
    selected = routed_block_selection(q, k, _causal_allowed(), block_size=block_size, top_k=top_k)
    query, kv_head = SEQ_LEN - 1, 0
    unselected = ~jnp.repeat(selected[0, kv_head, query], block_size)
    assert int(unselected.sum()) == SEQ_LEN - top_k * block_size
    v_other = v.at[0, :, kv_head].add(jnp.where(unselected[:, None], 100.0, 0.0))
    out_other = routed_kv_attention(q, k, v_other, mask, block_size=block_size, top_k=top_k)
    group = NUM_Q_HEADS // NUM_KV_HEADS
    np.testing.assert_allclose(
        out_other[0, query, kv_head * group : (kv_head + 1) * group],
        out[0, query, kv_head * group : (kv_head + 1) * group],
        rtol=1e-6,
        atol=1e-6,
    )


def test_routed_model_trains():
    config = GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=32,
        kv_block_size=4,
        kv_top_k=2,
    )
    # A repeating pattern that reaches back further than the routed window of 8 keys.
    tokens = jnp.tile(jnp.arange(1, 13, dtype=jnp.int32), 6)[: 2 * config.max_seq_len].reshape(2, -1)
    weights = jnp.ones_like(tokens, dtype=jnp.float32)
    optimizer = optax.adam(1e-2)

    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        @eqx.filter_jit
        def step(model, opt_state):
            loss, grads = eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weights))(model)
            updates, opt_state = optimizer.update(grads, opt_state, model)
            return eqx.apply_updates(model, updates), opt_state, loss, grads

        losses = []
        for i in range(30):
            model, opt_state, loss, grads = step(model, opt_state)
            if i == 0:
                assert float(jnp.abs(grads.blocks[0].attn.w_q).max()) > 0
                assert float(jnp.abs(grads.blocks[0].attn.w_k).max()) > 0
            losses.append(float(loss))

    assert np.all(np.isfinite(losses))
    assert losses[-1] < 0.5 * losses[0], losses


# Two layers: a local RoPE window layer, then a global NoPE routed layer.
_LAYERED_CONFIG = GrugModelConfig(
    vocab_size=64,
    hidden_dim=32,
    intermediate_dim=64,
    num_layers=2,
    num_heads=4,
    num_kv_heads=1,
    max_seq_len=32,
    kv_block_size=4,
    kv_top_k=2,
    layer_pattern="LG",
    sliding_window=4,
)


def test_dense_global_layer_is_causal_attention_without_rope():
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(dataclasses.replace(_LAYERED_CONFIG, route_global=False), key=jax.random.key(0))
    attn = model.blocks[1].attn
    x = jax.random.normal(jax.random.key(2), (2, 16, _LAYERED_CONFIG.hidden_dim))
    head_dim = _LAYERED_CONFIG.inferred_head_dim

    def heads(w):
        return (x @ np.asarray(w)).reshape(2, 16, -1, head_dim)

    expected = reference_attention(
        heads(attn.w_q), heads(attn.w_k), heads(attn.w_v), AttentionMask.causal(), logits_dtype=jnp.float32
    )
    with jax.set_mesh(compact_grug_mesh()):
        out = attn(x, AttentionMask.causal())
    np.testing.assert_allclose(out, expected.reshape(2, 16, -1) @ np.asarray(attn.w_o), rtol=1e-5, atol=1e-6)


def test_layered_model_does_not_read_future_tokens():
    tokens = jax.random.randint(jax.random.key(1), (2, 32), 0, _LAYERED_CONFIG.vocab_size)
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(_LAYERED_CONFIG, key=jax.random.key(0))
        logits = eqx.filter_jit(lambda m, t: m.logits(t))
        base = logits(model, tokens)
        for position in (0, 5, 17, 30):
            noise = jax.random.randint(jax.random.key(position), tokens.shape, 0, _LAYERED_CONFIG.vocab_size)
            perturbed = jnp.where(jnp.arange(32) > position, noise, tokens)
            out = logits(model, perturbed)
            np.testing.assert_array_equal(out[:, : position + 1], base[:, : position + 1])
            assert not np.array_equal(out[:, position + 1 :], base[:, position + 1 :])
