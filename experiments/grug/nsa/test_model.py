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
from levanter.grug.attention import AttentionMask, RotaryConfig, reference_attention
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.nsa.model import (
    CausalSelfAttention,
    GrugModelConfig,
    Transformer,
    compress_kv,
    nsa_attention,
    nsa_block_selection,
)
from experiments.grug.nsa.train import _make_train_step, initial_state

BATCH = 2
SEQ_LEN = 32
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 8
# Overlapping compression blocks (stride half the block), as in the paper, and selection blocks of 8.
SIZES = dict(compress_block=8, compress_stride=4, select_block=8, select_top_n=3, select_local_blocks=1, window=6)


def _inputs(seed: int = 0) -> dict[str, jax.Array]:
    keys = jax.random.split(jax.random.key(seed), 12)
    q = jax.random.normal(keys[0], (BATCH, SEQ_LEN, NUM_Q_HEADS, HEAD_DIM))
    kv = [jax.random.normal(k, (BATCH, SEQ_LEN, NUM_KV_HEADS, HEAD_DIM)) for k in keys[1:7]]
    block = SIZES["compress_block"]
    return dict(
        q=q,
        k_cmp_raw=kv[0],
        v_cmp_raw=kv[1],
        k_slc=kv[2],
        v_slc=kv[3],
        k_win=kv[4],
        v_win=kv[5],
        # A compression map away from its mean-pooling init, so every position in a block matters.
        pool_k=jax.random.normal(keys[7], (block, NUM_KV_HEADS, HEAD_DIM)),
        pool_v=jax.random.normal(keys[8], (block, NUM_KV_HEADS, HEAD_DIM)),
        proj_k=jax.random.normal(keys[9], (NUM_KV_HEADS, HEAD_DIM, HEAD_DIM)),
        proj_v=jax.random.normal(keys[10], (NUM_KV_HEADS, HEAD_DIM, HEAD_DIM)),
        gates=jax.random.uniform(keys[11], (BATCH, SEQ_LEN, NUM_Q_HEADS, 3)),
    )


def _compressed(x: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
    return compress_kv(
        x["k_cmp_raw"],
        x["v_cmp_raw"],
        x["pool_k"],
        x["pool_v"],
        x["proj_k"],
        x["proj_v"],
        compress_stride=SIZES["compress_stride"],
        rope=RotaryConfig(),
    )


def _nsa(x: dict[str, jax.Array], mask, sizes=SIZES) -> jax.Array:
    k_cmp, v_cmp = _compressed(x)
    return nsa_attention(x["q"], k_cmp, v_cmp, x["k_slc"], x["v_slc"], x["k_win"], x["v_win"], x["gates"], mask, **sizes)


def _selection(x: dict[str, jax.Array], allowed: jax.Array, sizes=SIZES) -> jax.Array:
    k_cmp, _ = _compressed(x)
    selection_sizes = {name: value for name, value in sizes.items() if name != "window"}
    return nsa_block_selection(x["q"], k_cmp, allowed, **selection_sizes)


def _causal_allowed() -> jax.Array:
    return jnp.broadcast_to(jnp.tril(jnp.ones((SEQ_LEN, SEQ_LEN), dtype=jnp.bool_)), (BATCH, SEQ_LEN, SEQ_LEN))


def test_no_future_leak_through_any_branch():
    x = _inputs()
    mask = AttentionMask.causal()
    out = _nsa(x, mask)
    selected = _selection(x, _causal_allowed())
    # Perturbing every branch's keys and values after `last` must change neither the outputs up to it nor their
    # selection. Position 13 sits inside compression blocks [8, 16) and [12, 20) and selection block [8, 16), so
    # those blocks straddle it. At 25 the straddling compression block [20, 28) overlaps the earlier selection
    # block [16, 24), which competes with block 1 for the one free selection slot: reading it would leak keys
    # 26-27 into the selection scores.
    noise = jax.random.split(jax.random.key(1), 6)
    for last in (13, 22, 25):
        future = (jnp.arange(SEQ_LEN) > last)[None, :, None, None]
        perturbed = dict(x)
        for name, key in zip(("k_cmp_raw", "v_cmp_raw", "k_slc", "v_slc", "k_win", "v_win"), noise, strict=True):
            perturbed[name] = jnp.where(future, x[name] + 10 * jax.random.normal(key, x[name].shape), x[name])
        out_future = _nsa(perturbed, mask)
        selected_future = _selection(perturbed, _causal_allowed())
        np.testing.assert_allclose(out_future[:, : last + 1], out[:, : last + 1], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(selected_future[:, :, : last + 1], selected[:, :, : last + 1])
        assert not np.allclose(out_future[:, last + 1 :], out[:, last + 1 :])


def test_model_logits_ignore_future_tokens():
    config = _tiny_config(window=SIZES["window"])
    tokens = jax.random.randint(jax.random.key(2), (BATCH, SEQ_LEN), 0, config.vocab_size)
    changed = tokens.at[:, 14:].set((tokens[:, 14:] + 7) % config.vocab_size)
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        logits = model.logits(tokens)
        logits_changed = model.logits(changed)
    np.testing.assert_allclose(logits_changed[:, :14], logits[:, :14], rtol=1e-5, atol=1e-5)
    assert not np.allclose(logits_changed[:, 14:], logits[:, 14:])


def test_selection_has_forced_blocks_and_exactly_top_n():
    x = _inputs()
    block, top_n = 4, 4
    sizes = dict(SIZES, select_block=block, select_top_n=top_n, select_local_blocks=2)
    selected = _selection(x, _causal_allowed(), sizes)
    num_blocks = SEQ_LEN // block
    assert selected.shape == (BATCH, NUM_KV_HEADS, SEQ_LEN, num_blocks)

    queries = jnp.arange(SEQ_LEN)
    own_block = queries // block
    # The initial block, the own block and the block before it are always selected.
    np.testing.assert_array_equal(selected[..., 0], True)
    np.testing.assert_array_equal(selected[..., queries, own_block], True)
    has_previous = own_block >= 1
    np.testing.assert_array_equal(selected[..., queries, jnp.maximum(own_block - 1, 0)][..., has_previous], True)
    future = jnp.arange(num_blocks)[None, :] > own_block[:, None]
    np.testing.assert_array_equal(jnp.where(future, selected, False), False)
    expected_count = jnp.broadcast_to(jnp.minimum(own_block + 1, top_n), selected.shape[:-1])
    np.testing.assert_array_equal(selected.sum(-1), expected_count)


def test_selection_follows_compression_attention():
    # One KV head, one query head, compression blocks of 2 at stride 2, selection blocks of 2. The query points
    # along the first axis, and compressed token 1 (keys 2-3) has the largest readable key on that axis besides the
    # forced blocks, so selection block 1 is picked besides the initial and own blocks.
    q = jnp.zeros((1, 8, 1, 2)).at[..., 0].set(1.0)
    k_cmp = jnp.zeros((1, 4, 1, 2)).at[0, :, 0, 0].set(jnp.array([0.0, 5.0, -1.0, 9.0]))
    allowed = jnp.tril(jnp.ones((8, 8), dtype=jnp.bool_))[None]
    selected = nsa_block_selection(
        q, k_cmp, allowed, compress_block=2, compress_stride=2, select_block=2, select_top_n=3, select_local_blocks=1
    )
    np.testing.assert_array_equal(selected[0, 0, 7], [True, True, False, True])
    # Query 6 cannot read compressed token 3 (keys 6-7); block 1 still wins over block 2.
    np.testing.assert_array_equal(selected[0, 0, 6], [True, True, False, True])
    np.testing.assert_array_equal(selected[0, 0, 5], [True, True, True, False])


def test_selection_branch_alone_with_enough_blocks_is_dense_causal_attention():
    x = _inputs()
    x["gates"] = jnp.zeros_like(x["gates"]).at[..., 1].set(1.0)
    segment_ids = jnp.array([[0] * 11 + [1] * 21, [0] * 20 + [1] * 12], dtype=jnp.int32)
    for mask in (AttentionMask.causal(), AttentionMask.causal().with_segment_ids(segment_ids)):
        # Selection blocks of 12 leave a partial trailing block of 8 keys; a single block of 32 is the sequence.
        for select_block, top_n in ((8, 4), (12, 3), (32, 2)):
            out = _nsa(x, mask, dict(SIZES, select_block=select_block, select_top_n=top_n))
            dense = reference_attention(x["q"], x["k_slc"], x["v_slc"], mask, logits_dtype=jnp.float32)
            np.testing.assert_allclose(out, dense, rtol=1e-5, atol=1e-5)


def test_window_branch_is_sliding_window_attention():
    x = _inputs()
    x["gates"] = jnp.zeros_like(x["gates"]).at[..., 2].set(1.0)
    distance = jnp.arange(SEQ_LEN)[:, None] - jnp.arange(SEQ_LEN)[None, :]
    banded = jnp.broadcast_to((distance >= 0) & (distance < SIZES["window"]), (BATCH, SEQ_LEN, SEQ_LEN))
    out = _nsa(x, AttentionMask.causal())
    dense = reference_attention(x["q"], x["k_win"], x["v_win"], banded, logits_dtype=jnp.float32)
    np.testing.assert_allclose(out, dense, rtol=1e-5, atol=1e-5)


def test_compression_branch_is_zero_before_the_first_complete_block():
    x = _inputs()
    x["gates"] = jnp.zeros_like(x["gates"]).at[..., 0].set(1.0)
    out = _nsa(x, AttentionMask.causal())
    first_block_end = SIZES["compress_block"] - 1
    np.testing.assert_array_equal(out[:, :first_block_end], 0.0)
    assert float(jnp.abs(out[:, first_block_end]).max()) > 0

    grads = jax.grad(lambda x: jnp.sum(_nsa(x, AttentionMask.causal()) ** 2))(x)
    assert all(np.all(np.isfinite(g)) for g in jax.tree.leaves(grads))
    assert float(jnp.abs(grads["pool_k"]).max()) > 0


def _tiny_config(**overrides) -> GrugModelConfig:
    sizes = dict(SIZES, window=4)
    sizes.update(overrides)
    return GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_heads=NUM_Q_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        max_seq_len=SEQ_LEN,
        **sizes,
    )


def test_shared_kv_branches_drop_the_extra_projections():
    with jax.set_mesh(compact_grug_mesh()):
        independent = Transformer.init(_tiny_config(), key=jax.random.key(0))
        shared = Transformer.init(_tiny_config(shared_kv_branches=True), key=jax.random.key(0))

    def count(model):
        return sum(x.size for x in jax.tree.leaves(eqx.filter(model, eqx.is_array)))

    # Four [d_model, Hkv * head_dim] projections per layer: the compression and window branches' K and V.
    extra = len(independent.blocks) * 4 * 32 * NUM_KV_HEADS * 8
    assert count(independent) - count(shared) == extra
    assert shared.blocks[0].attn.w_k_cmp is None


def _train(config: GrugModelConfig) -> tuple[list[float], CausalSelfAttention]:
    """Train on a repeating pattern for 30 steps; return the losses and the first step's layer-0 attention grads."""
    # The pattern reaches back further than the window of 4 keys.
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
        first_grads = None
        for _ in range(30):
            model, opt_state, loss, grads = step(model, opt_state)
            if first_grads is None:
                first_grads = grads.blocks[0].attn
            losses.append(float(loss))
    assert first_grads is not None
    return losses, first_grads


def test_nsa_model_trains_and_compression_and_gates_get_gradients():
    for shared in (False, True):
        losses, grads = _train(_tiny_config(shared_kv_branches=shared))
        names = ["cmp_pool_k", "cmp_pool_v", "cmp_proj_k", "cmp_proj_v", "w_gate", "w_q", "w_k", "w_v"]
        if not shared:
            names += ["w_k_cmp", "w_v_cmp", "w_k_win", "w_v_win"]
        for name in names:
            assert float(jnp.abs(getattr(grads, name)).max()) > 0, (shared, name)
        assert np.all(np.isfinite(losses))
        assert losses[-1] < 0.5 * losses[0], (shared, losses)


def test_dense_global_layer_is_causal_attention_without_rope():
    config = dataclasses.replace(
        _tiny_config(), num_kv_heads=1, layer_pattern="LG", route_global=False, sliding_window=4
    )
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
    # Dense and sliding-window layers carry no NSA weights.
    for block in model.blocks:
        assert block.attn.w_gate is None and block.attn.cmp_pool_k is None and block.attn.w_k_cmp is None
    attn = model.blocks[1].attn
    x = jax.random.normal(jax.random.key(2), (BATCH, 16, config.hidden_dim))

    def heads(w):
        return (x @ np.asarray(w)).reshape(BATCH, 16, -1, HEAD_DIM)

    expected = reference_attention(
        heads(attn.w_q), heads(attn.w_k), heads(attn.w_v), AttentionMask.causal(), logits_dtype=jnp.float32
    )
    with jax.set_mesh(compact_grug_mesh()):
        out = attn(x, AttentionMask.causal())
    np.testing.assert_allclose(out, expected.reshape(BATCH, 16, -1) @ np.asarray(attn.w_o), rtol=1e-5, atol=1e-6)


def _mask(segmented: bool) -> AttentionMask:
    """Causal, or causal over two packed documents per row whose boundaries differ between the rows."""
    if not segmented:
        return AttentionMask.causal()
    segment_ids = jnp.array([[0] * 13 + [1] * 19, [0] * 22 + [1] * 10], dtype=jnp.int32)
    return AttentionMask.causal().with_segment_ids(segment_ids)


@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("chunk", [4, 8])
def test_query_chunks_give_the_same_output_and_gradients(chunk: int, segmented: bool):
    x = _inputs()
    names = ("q", "k_cmp_raw", "v_cmp_raw", "k_slc", "v_slc", "k_win", "v_win", "gates")
    mask = _mask(segmented)

    def run(arrays, query_chunk):
        inputs = dict(x, **dict(zip(names, arrays, strict=True)))
        k_cmp, v_cmp = _compressed(inputs)
        out = nsa_attention(
            inputs["q"],
            k_cmp,
            v_cmp,
            inputs["k_slc"],
            inputs["v_slc"],
            inputs["k_win"],
            inputs["v_win"],
            inputs["gates"],
            mask,
            **SIZES,
            query_chunk=query_chunk,
        )
        return jnp.sum(jnp.sin(out)), out

    grad = jax.value_and_grad(run, has_aux=True)
    arrays = tuple(x[name] for name in names)
    (_, whole), whole_grads = grad(arrays, None)
    (_, chunked), chunked_grads = grad(arrays, chunk)
    np.testing.assert_allclose(chunked, whole, rtol=1e-5, atol=1e-5)
    # The random compression maps make some gradients large (up to ~100), so float error is relative to the scale.
    for chunked_grad, whole_grad in zip(chunked_grads, whole_grads, strict=True):
        np.testing.assert_allclose(chunked_grad, whole_grad, rtol=1e-5, atol=1e-5 * float(jnp.abs(whole_grad).max()))


def test_chunked_model_has_the_same_loss_and_gradients():
    config = dataclasses.replace(_tiny_config(), num_kv_heads=1, layer_pattern="LG", sliding_window=4)
    tokens = jax.random.randint(jax.random.key(1), (BATCH, SEQ_LEN), 0, config.vocab_size)
    weights = jnp.ones_like(tokens, dtype=jnp.float32)
    with jax.set_mesh(compact_grug_mesh()):
        results = []
        for query_chunk in (None, 8):
            chunked = dataclasses.replace(config, attention_query_chunk=query_chunk)
            model = Transformer.init(chunked, key=jax.random.key(0))
            results.append(
                eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weights)))(model)
            )
    (loss, grads), (chunked_loss, chunked_grads) = results
    np.testing.assert_allclose(chunked_loss, loss, rtol=1e-6)
    for chunked_grad, grad in zip(jax.tree.leaves(chunked_grads), jax.tree.leaves(grads), strict=True):
        np.testing.assert_allclose(chunked_grad, grad, rtol=1e-4, atol=1e-7)


def test_global_layer_runs_dense_attention_during_the_warmup():
    # An NSA G layer and a dense G layer built from the same key have the same q, k, v and o weights (the NSA layer's
    # k and v are its selection branch's). In the warmup the NSA layer must give the dense layer's output exactly;
    # after it, the NSA output.
    config = dataclasses.replace(
        _tiny_config(), num_kv_heads=1, layer_pattern="LG", sliding_window=4, attention_query_chunk=8
    )
    x = jax.random.normal(jax.random.key(2), (BATCH, SEQ_LEN, config.hidden_dim))
    mask = AttentionMask.causal()
    with jax.set_mesh(compact_grug_mesh()):
        nsa = Transformer.init(config, key=jax.random.key(0)).blocks[1].attn
        dense = Transformer.init(dataclasses.replace(config, route_global=False), key=jax.random.key(0)).blocks[1].attn
        run = eqx.filter_jit(lambda attn, x, flag: attn(x, mask, flag))
        warmup = run(nsa, x, jnp.asarray(True))
        after = run(nsa, x, jnp.asarray(False))
        dense_out = run(dense, x, False)
        nsa_out = run(nsa, x, False)
    np.testing.assert_array_equal(warmup, dense_out)
    np.testing.assert_array_equal(after, nsa_out)
    assert not np.allclose(nsa_out, dense_out)


def test_train_step_is_the_dense_arm_during_the_warmup():
    batch = GrugLmExample(
        tokens=jnp.tile(jnp.arange(1, 13, dtype=jnp.int32), 6)[: 2 * SEQ_LEN].reshape(2, SEQ_LEN),
        loss_weight=jnp.ones((2, SEQ_LEN), dtype=jnp.float32),
        attn_mask=AttentionMask.causal(),
    )
    config = dataclasses.replace(_tiny_config(), num_kv_heads=1, layer_pattern="LG", sliding_window=4)
    warmup_config = dataclasses.replace(config, dense_warmup_steps=2, attention_query_chunk=8)
    dense_config = dataclasses.replace(config, route_global=False)
    optimizer = optax.adam(1e-2)
    mp = jmp.get_policy("f32")
    train_step = _make_train_step(optimizer, mp, z_loss_weight=0.0, ema_beta=None)

    def shared(params: Transformer) -> list[jax.Array]:
        # Every weight the dense arm has too: NSA's compression, extra branch K/V and gate weights are left out.
        blocks = [(b.rms_attn, b.attn.w_q, b.attn.w_k, b.attn.w_v, b.attn.w_o, b.rms_mlp, b.mlp) for b in params.blocks]
        return jax.tree.leaves((params.token_embed, params.output_proj, params.final_norm, blocks))

    with jax.set_mesh(compact_grug_mesh()):
        state = initial_state(warmup_config, optimizer=optimizer, mp=mp, key=jax.random.PRNGKey(0), ema_beta=None)
        dense = initial_state(dense_config, optimizer=optimizer, mp=mp, key=jax.random.PRNGKey(0), ema_beta=None)
        initial_gate = np.asarray(state.params.blocks[1].attn.w_gate)
        for _ in range(2):
            state, metrics, _ = train_step(state, batch)
            dense, dense_metrics, _ = train_step(dense, batch)
            assert float(metrics["train/loss"]) == float(dense_metrics["train/loss"])
        for leaf, dense_leaf in zip(shared(state.params), shared(dense.params), strict=True):
            np.testing.assert_array_equal(leaf, dense_leaf)
        # The warmup gives the gates no gradient, and Adam with no weight decay leaves them where they were.
        np.testing.assert_array_equal(state.params.blocks[1].attn.w_gate, initial_gate)
        # Step 2 is past the warmup: the loss is the NSA model's.
        nsa_loss = float(
            eqx.filter_jit(lambda m: m.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask))(
                state.params
            )
        )
        state, metrics, _ = train_step(state, batch)
    np.testing.assert_allclose(float(metrics["train/loss"]), nsa_loss, rtol=1e-6)


def test_dense_selection_warmup_runs_nsa_with_every_block_selected():
    # SEQ_LEN 32 in blocks of 8 is 4 blocks, so select_top_n=4 selects every allowed block: that NSA layer is what
    # the dense_selection warmup must give. After the warmup the layer is the configured NSA layer again.
    config = dataclasses.replace(
        _tiny_config(),
        num_kv_heads=1,
        layer_pattern="LG",
        sliding_window=4,
        attention_query_chunk=8,
        dense_warmup_mode="dense_selection",
    )
    every_block = dataclasses.replace(config, select_top_n=SEQ_LEN // config.select_block)
    x = jax.random.normal(jax.random.key(2), (BATCH, SEQ_LEN, config.hidden_dim))
    mask = AttentionMask.causal()
    with jax.set_mesh(compact_grug_mesh()):
        nsa = Transformer.init(config, key=jax.random.key(0)).blocks[1].attn
        full = Transformer.init(every_block, key=jax.random.key(0)).blocks[1].attn
        run = eqx.filter_jit(lambda attn, x, flag: attn(x, mask, flag))
        warmup = run(nsa, x, jnp.asarray(True))
        after = run(nsa, x, jnp.asarray(False))
        full_out = run(full, x, False)
        nsa_out = run(nsa, x, False)
    np.testing.assert_allclose(warmup, full_out, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(after, nsa_out)
    assert not np.allclose(nsa_out, full_out)


def test_dense_selection_warmup_trains_the_gates_and_compression():
    batch = GrugLmExample(
        tokens=jnp.tile(jnp.arange(1, 13, dtype=jnp.int32), 6)[: 2 * SEQ_LEN].reshape(2, SEQ_LEN),
        loss_weight=jnp.ones((2, SEQ_LEN), dtype=jnp.float32),
        attn_mask=AttentionMask.causal(),
    )
    config = dataclasses.replace(
        _tiny_config(),
        num_kv_heads=1,
        layer_pattern="LG",
        sliding_window=4,
        dense_warmup_steps=2,
        dense_warmup_mode="dense_selection",
        attention_query_chunk=8,
    )
    optimizer = optax.adam(1e-2)
    mp = jmp.get_policy("f32")
    train_step = _make_train_step(optimizer, mp, z_loss_weight=0.0, ema_beta=None)
    with jax.set_mesh(compact_grug_mesh()):
        state = initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.PRNGKey(0), ema_beta=None)
        before = state.params.blocks[1].attn
        initial = [np.asarray(w) for w in (before.w_gate, before.w_k_cmp, before.w_k_win, before.cmp_pool_k)]
        state, _, _ = train_step(state, batch)
        after = state.params.blocks[1].attn
        for w0, w1 in zip(initial, (after.w_gate, after.w_k_cmp, after.w_k_win, after.cmp_pool_k), strict=True):
            assert not np.array_equal(w0, np.asarray(w1))


def test_dense_warmup_mode_is_validated():
    with pytest.raises(ValueError, match="dense_warmup_mode"):
        _tiny_config(dense_warmup_mode="sparse")


@pytest.mark.parametrize("query_chunk", [None, 8])
def test_layered_model_does_not_read_future_tokens(query_chunk: int | None):
    config = dataclasses.replace(
        _tiny_config(), num_kv_heads=1, layer_pattern="LG", sliding_window=4, attention_query_chunk=query_chunk
    )
    tokens = jax.random.randint(jax.random.key(1), (BATCH, SEQ_LEN), 0, config.vocab_size)
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        logits = eqx.filter_jit(lambda m, t: m.logits(t))
        base = logits(model, tokens)
        for position in (0, 5, 17, 30):
            noise = jax.random.randint(jax.random.key(position), tokens.shape, 0, config.vocab_size)
            perturbed = jnp.where(jnp.arange(SEQ_LEN) > position, noise, tokens)
            out = logits(model, perturbed)
            np.testing.assert_array_equal(out[:, : position + 1], base[:, : position + 1])
            assert not np.array_equal(out[:, position + 1 :], base[:, position + 1 :])


def test_train_step_takes_the_donated_initial_state():
    # The train step donates the state, so every weight of the initial model must own its buffer.
    config = _tiny_config()
    tokens = jax.random.randint(jax.random.key(1), (BATCH, SEQ_LEN), 0, config.vocab_size)
    batch = GrugLmExample(
        tokens=tokens, loss_weight=jnp.ones(tokens.shape, jnp.float32), attn_mask=AttentionMask.causal()
    )
    optimizer = optax.adam(1e-2)
    mp = jmp.get_policy("f32")
    with jax.set_mesh(compact_grug_mesh()):
        state = initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(0), ema_beta=None)
        state, metrics, _ = _make_train_step(optimizer, mp, z_loss_weight=0.0, ema_beta=None)(state, batch)
    assert np.isfinite(float(metrics["train/loss"]))
