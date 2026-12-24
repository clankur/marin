# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pytest
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask, reference_attention
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.routed_kv.model import (
    BlockSelection,
    GrugModelConfig,
    Transformer,
    routed_block_selection,
    routed_kv_attention,
)
from experiments.grug.routed_kv.train import _make_train_step, initial_state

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
            routed = routed_kv_attention(
                q, k, v, mask, block_size=block_size, top_k=top_k, selection=BlockSelection.KV_GROUP
            )
            dense = reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
            np.testing.assert_allclose(routed, dense, rtol=1e-5, atol=1e-5)


def test_selection_keeps_own_block_and_top_k_past_blocks():
    q, k, _ = _qkv()
    block_size, top_k = 2, 3
    selected = routed_block_selection(
        q, k, _causal_allowed(), block_size=block_size, top_k=top_k, selection=BlockSelection.KV_GROUP
    )[:, :, 0]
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
    selected = routed_block_selection(q, k, allowed, block_size=block_size, top_k=2, selection=BlockSelection.KV_GROUP)
    np.testing.assert_array_equal(selected[0, 0, 0, 7], [False, True, False, True])
    np.testing.assert_array_equal(selected[0, 0, 0, 5], [False, True, True, False])


def test_routing_reads_no_future_and_no_unselected_keys():
    q, k, v = _qkv()
    block_size, top_k = 2, 2
    mask = AttentionMask.causal()
    group_selection = BlockSelection.KV_GROUP
    out = routed_kv_attention(q, k, v, mask, block_size=block_size, top_k=top_k, selection=group_selection)

    # Keys and values after position 6 must not change outputs up to position 6, including through the router
    # (the query's own block mean contains position 7).
    noise = jax.random.normal(jax.random.key(1), k.shape)
    future = (jnp.arange(SEQ_LEN) > 6)[None, :, None, None]
    out_future = routed_kv_attention(
        q,
        jnp.where(future, k + 10 * noise, k),
        jnp.where(future, v + noise, v),
        mask,
        block_size=2,
        top_k=2,
        selection=group_selection,
    )
    np.testing.assert_allclose(out_future[:, :7], out[:, :7], rtol=1e-6, atol=1e-6)

    # Values in blocks a query was not routed to do not reach that query.
    selected = routed_block_selection(
        q, k, _causal_allowed(), block_size=block_size, top_k=top_k, selection=group_selection
    )
    query, kv_head = SEQ_LEN - 1, 0
    unselected = ~jnp.repeat(selected[0, kv_head, 0, query], block_size)
    assert int(unselected.sum()) == SEQ_LEN - top_k * block_size
    v_other = v.at[0, :, kv_head].add(jnp.where(unselected[:, None], 100.0, 0.0))
    out_other = routed_kv_attention(q, k, v_other, mask, block_size=block_size, top_k=top_k, selection=group_selection)
    group = NUM_Q_HEADS // NUM_KV_HEADS
    np.testing.assert_allclose(
        out_other[0, query, kv_head * group : (kv_head + 1) * group],
        out[0, query, kv_head * group : (kv_head + 1) * group],
        rtol=1e-6,
        atol=1e-6,
    )


def _assert_trains(config: GrugModelConfig, *, routed_layer: int, steps: int) -> None:
    """Train on a repeating pattern; the routed layer's q and k get gradients and the loss at least halves."""
    # The pattern repeats every 12 tokens, further back than the 8 keys a routed query reads.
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
        for i in range(steps):
            model, opt_state, loss, grads = step(model, opt_state)
            if i == 0:
                assert float(jnp.abs(grads.blocks[routed_layer].attn.w_q).max()) > 0
                assert float(jnp.abs(grads.blocks[routed_layer].attn.w_k).max()) > 0
            losses.append(float(loss))

    assert np.all(np.isfinite(losses))
    assert losses[-1] < 0.5 * losses[0], losses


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
    _assert_trains(config, routed_layer=0, steps=30)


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


@pytest.mark.parametrize("query_chunk", [None, 8])
@pytest.mark.parametrize("selection", list(BlockSelection))
def test_layered_model_does_not_read_future_tokens(selection: BlockSelection, query_chunk: int | None):
    tokens = jax.random.randint(jax.random.key(1), (2, 32), 0, _LAYERED_CONFIG.vocab_size)
    config = dataclasses.replace(_LAYERED_CONFIG, kv_block_selection=selection, attention_query_chunk=query_chunk)
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        logits = eqx.filter_jit(lambda m, t: m.logits(t))
        base = logits(model, tokens)
        for position in (0, 5, 17, 30):
            noise = jax.random.randint(jax.random.key(position), tokens.shape, 0, _LAYERED_CONFIG.vocab_size)
            perturbed = jnp.where(jnp.arange(32) > position, noise, tokens)
            out = logits(model, perturbed)
            np.testing.assert_array_equal(out[:, : position + 1], base[:, : position + 1])
            assert not np.array_equal(out[:, position + 1 :], base[:, position + 1 :])


def _moba_keep(q: np.ndarray, k: np.ndarray, block_size: int, top_k: int) -> np.ndarray:
    """MoBA's key mask, [B, Hq, Q, K], built query by query from the rule in Lu et al. (2025), section 2.2.

    Each query head scores every block by `q . mean(k over the block)` against its group's KV head, as MoBA's
    reference repeats the KV heads to the query heads. The query takes its own block, causally masked, plus its
    `top_k - 1` best blocks that end at or before the start of its own block.
    """
    batch, seq_len, num_q_heads, _ = q.shape
    groups = num_q_heads // k.shape[2]
    num_blocks = -(-seq_len // block_size)
    keep = np.zeros((batch, num_q_heads, seq_len, seq_len), dtype=bool)
    for b in range(batch):
        for h in range(num_q_heads):
            keys = k[b, :, h // groups]
            block_means = np.stack([keys[i * block_size : (i + 1) * block_size].mean(0) for i in range(num_blocks)])
            for t in range(seq_len):
                own = t // block_size
                past_scores = block_means[:own] @ q[b, t, h]
                chosen = [own, *np.argsort(-past_scores, kind="stable")[: top_k - 1]]
                for i in chosen:
                    keep[b, h, t, i * block_size : min((i + 1) * block_size, t + 1)] = True
    return keep


def _masked_dense_attention(q: jax.Array, k: jax.Array, v: jax.Array, keep: np.ndarray) -> jax.Array:
    groups = q.shape[2] // k.shape[2]
    k = jnp.repeat(k, groups, axis=2)
    v = jnp.repeat(v, groups, axis=2)
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(q.shape[-1])
    weights = jax.nn.softmax(jnp.where(keep, logits, -jnp.inf), axis=-1)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, v)


def _moba_qkv(seq_len: int, num_kv_heads: int, seed: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    # numpy draws, so a new shape costs no extra compile.
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((BATCH, seq_len, NUM_Q_HEADS, HEAD_DIM), dtype=np.float32)
    k, v = rng.standard_normal((2, BATCH, seq_len, num_kv_heads, HEAD_DIM), dtype=np.float32)
    return jnp.asarray(q), jnp.asarray(k), jnp.asarray(v)


def _moba(q: jax.Array, k: jax.Array, v: jax.Array, block_size: int, top_k: int) -> jax.Array:
    return routed_kv_attention(
        q, k, v, AttentionMask.causal(), block_size=block_size, top_k=top_k, selection=BlockSelection.QUERY_HEAD
    )


# (sequence length, block size, top-k): sequences that are and are not a multiple of the block size, a top-k of 1
# (own block only), and top-k above the number of blocks.
MOBA_SHAPES = ((16, 4, 2), (16, 4, 3), (19, 4, 2), (19, 5, 3), (23, 3, 4), (13, 3, 10), (12, 4, 1))


@pytest.mark.parametrize("case", range(len(MOBA_SHAPES)))
def test_moba_matches_masked_dense_reference(case: int):
    seq_len, block_size, top_k = MOBA_SHAPES[case]
    # Alternate GQA (2 query heads per KV head) and MQA.
    num_kv_heads = NUM_KV_HEADS if case % 2 == 0 else 1
    q, k, v = _moba_qkv(seq_len, num_kv_heads, seed=case)
    keep = _moba_keep(np.asarray(q), np.asarray(k), block_size, top_k)
    cotangent = jnp.asarray(np.random.default_rng(100 + case).standard_normal(q.shape, dtype=np.float32))

    out, moba_vjp = jax.vjp(jax.jit(lambda q, k, v: _moba(q, k, v, block_size, top_k)), q, k, v)
    ref_out, ref_vjp = jax.vjp(jax.jit(lambda q, k, v: _masked_dense_attention(q, k, v, keep)), q, k, v)
    np.testing.assert_allclose(out, ref_out, atol=1e-5)
    for grad, ref_grad in zip(moba_vjp(cotangent), ref_vjp(cotangent), strict=True):
        np.testing.assert_allclose(grad, ref_grad, atol=1e-4)


def test_moba_selects_per_query_head():
    # With one KV head, the query heads of the group pick different blocks.
    q, k, _ = _moba_qkv(32, 1, seed=0)
    selected = routed_block_selection(
        q,
        k,
        jnp.broadcast_to(jnp.tril(jnp.ones((32, 32), dtype=jnp.bool_)), (BATCH, 32, 32)),
        block_size=4,
        top_k=3,
        selection=BlockSelection.QUERY_HEAD,
    )
    assert selected.shape == (BATCH, 1, NUM_Q_HEADS, 32, 8)
    assert bool(jnp.any(selected[:, :, 0] != selected[:, :, 1]))
    expected_count = jnp.minimum(jnp.arange(32) // 4 + 1, 3)
    np.testing.assert_array_equal(selected.sum(-1), jnp.broadcast_to(expected_count, selected.shape[:-1]))


def test_moba_is_causal():
    seq_len, block_size, top_k = 23, 4, 3
    q, k, v = _moba_qkv(seq_len, 1, seed=3)
    out = _moba(q, k, v, block_size, top_k)
    noise_q, noise_k, noise_v = _moba_qkv(seq_len, 1, seed=4)
    for p in (0, 5, 7, 8, 14):
        later = (jnp.arange(seq_len) > p)[None, :, None, None]
        changed = _moba(
            jnp.where(later, q + 5 * noise_q, q),
            jnp.where(later, k + 5 * noise_k, k),
            jnp.where(later, v + 5 * noise_v, v),
            block_size,
            top_k,
        )
        np.testing.assert_array_equal(changed[:, : p + 1], out[:, : p + 1])


def test_moba_edges():
    seq_len, block_size = 19, 4
    num_blocks = -(-seq_len // block_size)
    q, k, v = _moba_qkv(seq_len, NUM_KV_HEADS, seed=5)
    dense = reference_attention(q, k, v, AttentionMask.causal(), logits_dtype=jnp.float32)

    # First-block queries attend causally within their block and nowhere else, whatever the top-k.
    for top_k in (1, 2, 3):
        np.testing.assert_allclose(_moba(q, k, v, block_size, top_k)[:, :block_size], dense[:, :block_size], atol=1e-6)
    keep = _moba_keep(np.asarray(q), np.asarray(k), block_size, top_k=3)
    causal = np.tril(np.ones((seq_len, seq_len), bool))[:block_size]
    np.testing.assert_array_equal(keep[:, :, :block_size], np.broadcast_to(causal, keep[:, :, :block_size].shape))

    # A top-k covering every block is dense causal attention.
    for top_k in (num_blocks, num_blocks + 3):
        np.testing.assert_allclose(_moba(q, k, v, block_size, top_k), dense, atol=1e-6)


def test_layered_moba_model_runs_moba_on_global_layers_and_trains():
    config = dataclasses.replace(_LAYERED_CONFIG, kv_block_selection=BlockSelection.QUERY_HEAD)
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))

    # The G layer is MoBA on the un-rotated q and k.
    attn = model.blocks[1].attn
    x = jax.random.normal(jax.random.key(2), (2, 16, config.hidden_dim))

    def heads(w):
        return (x @ np.asarray(w)).reshape(2, 16, -1, config.inferred_head_dim)

    expected = _moba(heads(attn.w_q), heads(attn.w_k), heads(attn.w_v), config.kv_block_size, config.kv_top_k)
    with jax.set_mesh(compact_grug_mesh()):
        out = attn(x, AttentionMask.causal())
    np.testing.assert_allclose(out, expected.reshape(2, 16, -1) @ np.asarray(attn.w_o), rtol=1e-5, atol=1e-6)

    _assert_trains(config, routed_layer=1, steps=20)


def _mask(segmented: bool) -> AttentionMask:
    """Causal, or causal over two packed documents per row whose boundaries differ between the rows."""
    if not segmented:
        return AttentionMask.causal()
    segment_ids = jnp.array([[0] * 6 + [1] * 10, [0] * 11 + [1] * 5], dtype=jnp.int32)
    return AttentionMask.causal().with_segment_ids(segment_ids)


@pytest.mark.parametrize("selection", list(BlockSelection))
@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("chunk", [4, 8])
def test_query_chunks_give_the_same_output_and_gradients(chunk: int, segmented: bool, selection: BlockSelection):
    q, k, v = _qkv()
    mask = _mask(segmented)

    def loss(q, k, v, query_chunk):
        out = routed_kv_attention(q, k, v, mask, block_size=4, top_k=2, selection=selection, query_chunk=query_chunk)
        return jnp.sum(jnp.sin(out)), out

    (_, whole), whole_grads = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(q, k, v, None)
    (_, chunked), chunked_grads = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(q, k, v, chunk)
    np.testing.assert_allclose(chunked, whole, rtol=1e-6, atol=1e-6)
    for chunked_grad, whole_grad in zip(chunked_grads, whole_grads, strict=True):
        np.testing.assert_allclose(chunked_grad, whole_grad, rtol=1e-5, atol=1e-6)


def test_chunked_model_has_the_same_loss_and_gradients():
    tokens = jax.random.randint(jax.random.key(1), (2, 32), 0, _LAYERED_CONFIG.vocab_size)
    weights = jnp.ones_like(tokens, dtype=jnp.float32)
    chunked_config = dataclasses.replace(_LAYERED_CONFIG, attention_query_chunk=8)
    with jax.set_mesh(compact_grug_mesh()):
        results = []
        for config in (_LAYERED_CONFIG, chunked_config):
            model = Transformer.init(config, key=jax.random.key(0))
            results.append(
                eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weights)))(model)
            )
    (loss, grads), (chunked_loss, chunked_grads) = results
    np.testing.assert_allclose(chunked_loss, loss, rtol=1e-6)
    for chunked_grad, grad in zip(jax.tree.leaves(chunked_grads), jax.tree.leaves(grads), strict=True):
        np.testing.assert_allclose(chunked_grad, grad, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("selection", list(BlockSelection))
def test_global_layer_runs_dense_attention_during_the_warmup(selection: BlockSelection):
    # A routed G layer and a dense G layer built from the same key have the same weights. In the warmup the routed
    # layer must give the dense layer's output exactly; after it, the routed output.
    x = jax.random.normal(jax.random.key(2), (2, 16, _LAYERED_CONFIG.hidden_dim))
    mask = AttentionMask.causal()
    with jax.set_mesh(compact_grug_mesh()):
        routed_config = dataclasses.replace(_LAYERED_CONFIG, kv_block_selection=selection, attention_query_chunk=8)
        routed = Transformer.init(routed_config, key=jax.random.key(0))
        dense = Transformer.init(dataclasses.replace(_LAYERED_CONFIG, route_global=False), key=jax.random.key(0))
        run = eqx.filter_jit(lambda attn, x, flag: attn(x, mask, flag))
        warmup = run(routed.blocks[1].attn, x, jnp.asarray(True))
        after = run(routed.blocks[1].attn, x, jnp.asarray(False))
        dense_out = run(dense.blocks[1].attn, x, False)
        routed_out = run(routed.blocks[1].attn, x, False)
    np.testing.assert_array_equal(warmup, dense_out)
    np.testing.assert_array_equal(after, routed_out)
    assert not np.allclose(routed_out, dense_out)


@pytest.mark.parametrize("selection", list(BlockSelection))
def test_train_step_is_the_dense_arm_during_the_warmup(selection: BlockSelection):
    batch = GrugLmExample(
        tokens=jnp.tile(jnp.arange(1, 13, dtype=jnp.int32), 6)[:64].reshape(2, 32),
        loss_weight=jnp.ones((2, 32), dtype=jnp.float32),
        attn_mask=AttentionMask.causal(),
    )
    warmup_config = dataclasses.replace(
        _LAYERED_CONFIG, kv_block_selection=selection, dense_warmup_steps=2, attention_query_chunk=8
    )
    dense_config = dataclasses.replace(_LAYERED_CONFIG, route_global=False)
    optimizer = optax.adam(1e-2)
    mp = jmp.get_policy("f32")
    train_step = _make_train_step(optimizer, mp, z_loss_weight=0.0, ema_beta=None)
    with jax.set_mesh(compact_grug_mesh()):
        state = initial_state(warmup_config, optimizer=optimizer, mp=mp, key=jax.random.PRNGKey(0), ema_beta=None)
        dense = initial_state(dense_config, optimizer=optimizer, mp=mp, key=jax.random.PRNGKey(0), ema_beta=None)
        for _ in range(2):
            state, metrics, _ = train_step(state, batch)
            dense, dense_metrics, _ = train_step(dense, batch)
            assert float(metrics["train/loss"]) == float(dense_metrics["train/loss"])
        for leaf, dense_leaf in zip(jax.tree.leaves(state.params), jax.tree.leaves(dense.params), strict=True):
            np.testing.assert_array_equal(leaf, dense_leaf)
        # Step 2 is past the warmup: the loss is the routed model's.
        routed_loss = float(
            eqx.filter_jit(lambda m: m.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask))(
                state.params
            )
        )
        dense_loss = float(
            eqx.filter_jit(lambda m: m.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask))(
                dense.params
            )
        )
        state, metrics, _ = train_step(state, batch)
    np.testing.assert_allclose(float(metrics["train/loss"]), routed_loss, rtol=1e-6)
    assert routed_loss != dense_loss
