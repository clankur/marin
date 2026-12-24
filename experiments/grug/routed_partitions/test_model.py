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

from experiments.grug.routed_partitions.model import (
    CentroidEmaSource,
    CentroidUpdate,
    GrugModelConfig,
    Transformer,
    load_balancing_loss,
    partition_routing,
    routed_partition_attention,
)
from experiments.grug.routed_partitions.train import _make_train_step, initial_state

BATCH = 2
SEQ_LEN = 16
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 8
N_PARTITIONS = 4


def _inputs(seed: int = 0) -> tuple[jax.Array, ...]:
    """Pre-RoPE q and k, attention q and k, v, and centroids scaled so routing is far from uniform."""
    k_qc, k_kc, k_q, k_k, k_v, k_c = jax.random.split(jax.random.key(seed), 6)
    q_content = jax.random.normal(k_qc, (BATCH, SEQ_LEN, NUM_Q_HEADS, HEAD_DIM))
    k_content = jax.random.normal(k_kc, (BATCH, SEQ_LEN, NUM_KV_HEADS, HEAD_DIM))
    q = jax.random.normal(k_q, (BATCH, SEQ_LEN, NUM_Q_HEADS, HEAD_DIM))
    k = jax.random.normal(k_k, (BATCH, SEQ_LEN, NUM_KV_HEADS, HEAD_DIM))
    v = jax.random.normal(k_v, (BATCH, SEQ_LEN, NUM_KV_HEADS, HEAD_DIM))
    centroids = 2.0 * jax.random.normal(k_c, (NUM_KV_HEADS, N_PARTITIONS, HEAD_DIM))
    return q_content, k_content, q, k, v, centroids


def test_full_uniform_routing_is_dense_causal_attention():
    q_content, k_content, q, k, v, centroids = _inputs()
    segment_ids = jnp.array([[0] * 6 + [1] * 10, [0] * 11 + [1] * 5], dtype=jnp.int32)
    for mask in (AttentionMask.causal(), AttentionMask.causal().with_segment_ids(segment_ids)):
        dense = reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
        # Zero centroids make the gate and the key memberships uniform, so every routed-key bias is 0.
        for local_window in (1, 5):
            routed, _ = routed_partition_attention(
                q_content,
                k_content,
                q,
                k,
                v,
                jnp.zeros_like(centroids),
                mask,
                top_k=N_PARTITIONS,
                local_window=local_window,
            )
            np.testing.assert_allclose(routed, dense, rtol=1e-5, atol=1e-5)
        # A window covering the sequence reads every key unbiased, whatever the router does.
        routed, _ = routed_partition_attention(
            q_content, k_content, q, k, v, centroids, mask, top_k=1, local_window=SEQ_LEN
        )
        np.testing.assert_allclose(routed, dense, rtol=1e-5, atol=1e-5)


def test_routing_reads_no_future_keys():
    q_content, k_content, q, k, v, centroids = _inputs()
    mask = AttentionMask.causal()
    out, _ = routed_partition_attention(q_content, k_content, q, k, v, centroids, mask, top_k=2, local_window=3)

    # Keys and values after position 6 must not change outputs up to position 6, including through the key
    # partitions and the load the router sees.
    noise = jax.random.normal(jax.random.key(1), k.shape)
    future = (jnp.arange(SEQ_LEN) > 6)[None, :, None, None]
    out_future, _ = routed_partition_attention(
        q_content,
        jnp.where(future, k_content + 10 * noise, k_content),
        q,
        jnp.where(future, k + 10 * noise, k),
        jnp.where(future, v + noise, v),
        centroids,
        mask,
        top_k=2,
        local_window=3,
    )
    np.testing.assert_allclose(out_future[:, :7], out[:, :7], rtol=1e-6, atol=1e-6)
    assert not np.allclose(out_future[:, 7:], out[:, 7:])


def test_keys_outside_selected_partitions_and_window_get_zero_weight():
    q_content, k_content, q, k, v, centroids = _inputs()
    mask = AttentionMask.causal()
    top_k, local_window = 1, 3
    out, _ = routed_partition_attention(
        q_content, k_content, q, k, v, centroids, mask, top_k=top_k, local_window=local_window
    )

    routing = partition_routing(q_content, k_content, centroids, top_k=top_k)
    query, kv_head = SEQ_LEN - 1, 0
    selected_partitions = routing.selected[0, kv_head, query]
    assert int(selected_partitions.sum()) == top_k
    in_selected = selected_partitions[routing.key_partition[0, kv_head]]
    in_window = jnp.arange(SEQ_LEN) > query - local_window
    unread = ~(in_selected | in_window)
    assert int(unread.sum()) > 0
    assert int((in_selected & ~in_window).sum()) > 0

    group = slice(kv_head * NUM_Q_HEADS // NUM_KV_HEADS, (kv_head + 1) * NUM_Q_HEADS // NUM_KV_HEADS)
    v_unread = v.at[0, :, kv_head].add(jnp.where(unread[:, None], 100.0, 0.0))
    out_unread, _ = routed_partition_attention(
        q_content, k_content, q, k, v_unread, centroids, mask, top_k=top_k, local_window=local_window
    )
    np.testing.assert_allclose(out_unread[0, query, group], out[0, query, group], rtol=1e-6, atol=1e-6)

    # The routed keys outside the window are read.
    v_routed = v.at[0, :, kv_head].add(jnp.where((in_selected & ~in_window)[:, None], 100.0, 0.0))
    out_routed, _ = routed_partition_attention(
        q_content, k_content, q, k, v_routed, centroids, mask, top_k=top_k, local_window=local_window
    )
    assert not np.allclose(out_routed[0, query, group], out[0, query, group], atol=1e-3)


def test_load_balancing_loss_is_lowest_for_uniform_assignment():
    num_keys, confidence = 64, 0.7

    def loss_for(key_partition):
        probs = jnp.full((num_keys, N_PARTITIONS), (1 - confidence) / (N_PARTITIONS - 1))
        probs = probs.at[jnp.arange(num_keys), key_partition].set(confidence)
        return float(load_balancing_loss(key_partition[None, None], probs[None, None]))

    uniform = loss_for(jnp.arange(num_keys) % N_PARTITIONS)
    half = loss_for(jnp.where(jnp.arange(num_keys) < num_keys // 2, 0, jnp.arange(num_keys) % N_PARTITIONS))
    collapsed = loss_for(jnp.zeros(num_keys, dtype=jnp.int32))
    np.testing.assert_allclose(uniform, 1.0, rtol=1e-6)
    np.testing.assert_allclose(collapsed, N_PARTITIONS * confidence, rtol=1e-6)
    assert uniform < half < collapsed


def test_distill_loss_is_lower_when_the_gate_follows_dense_attention():
    # One KV head and one query head. Keys alternate between partition 0 (content e0) and partition 1 (content e1),
    # and the attention logits put the dense mass on partition 1.
    seq_len = 8
    e0, e1 = jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])
    k_content = jnp.where((jnp.arange(seq_len) % 2 == 0)[:, None], e0, e1)[None, :, None, :]
    k = 3.0 * k_content
    v = jnp.ones_like(k)
    q = jnp.broadcast_to(3.0 * e1, (1, seq_len, 1, 2))
    centroids = jnp.stack([e0, e1])[None]

    def distill_loss(gate_direction):
        q_content = jnp.broadcast_to(gate_direction, (1, seq_len, 1, 2))
        _, stats = routed_partition_attention(
            q_content,
            k_content,
            q,
            k,
            v,
            centroids,
            AttentionMask.causal(),
            top_k=1,
            local_window=1,
            compute_distill=True,
        )
        return float(stats.distill_loss)

    assert distill_loss(e1) < distill_loss(e0)


def test_router_centroids_learn_from_cross_entropy_alone():
    config = GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=32,
        n_partitions=4,
        partition_top_k=2,
        local_window=4,
        router_aux_weight=0.0,
    )
    tokens = jax.random.randint(jax.random.key(1), (2, config.max_seq_len), 0, config.vocab_size)
    weights = jnp.ones_like(tokens, dtype=jnp.float32)
    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        grads = eqx.filter_grad(lambda m: m.next_token_loss(tokens, weights))(model)
    for block in grads.blocks:
        assert float(jnp.abs(block.attn.centroids).max()) > 0


def test_query_gate_gets_a_gradient_only_with_more_than_one_selected_partition():
    # The pre-RoPE query reaches the output only through the gate. A gate renormalized over a single selected
    # partition is constant, so with top_k=1 only the key memberships learn from the attention.
    q_content, k_content, q, k, v, centroids = _inputs()

    def gate_grad(top_k):
        def out_sum(q_content):
            out, _ = routed_partition_attention(
                q_content, k_content, q, k, v, centroids, AttentionMask.causal(), top_k=top_k, local_window=3
            )
            return jnp.sum(out**2)

        return jax.grad(out_sum)(q_content)

    assert float(jnp.abs(gate_grad(2)).max()) > 0
    np.testing.assert_array_equal(gate_grad(1), 0.0)


def test_routed_partitions_model_trains():
    config = GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=32,
        n_partitions=4,
        partition_top_k=1,
        local_window=4,
    )
    # A repeating pattern that reaches back further than the local window.
    tokens = jnp.tile(jnp.arange(1, 13, dtype=jnp.int32), 6)[: 2 * config.max_seq_len].reshape(2, -1)
    weights = jnp.ones_like(tokens, dtype=jnp.float32)
    optimizer = optax.adam(1e-2)

    with jax.set_mesh(compact_grug_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        @eqx.filter_jit
        def step(model, opt_state):
            (loss, (metrics, _)), grads = eqx.filter_value_and_grad(
                lambda m: m.next_token_loss(tokens, weights, return_router_metrics=True), has_aux=True
            )(model)
            updates, opt_state = optimizer.update(grads, opt_state, model)
            return eqx.apply_updates(model, updates), opt_state, loss, metrics

        losses = []
        for _ in range(30):
            model, opt_state, loss, metrics = step(model, opt_state)
            losses.append(float(loss))

    assert np.all(np.isfinite(losses))
    assert losses[-1] < 0.5 * losses[0], losses
    assert 0 < float(metrics["train/router/keys_fraction"]) < 1


# Two layers: a local RoPE window layer, then a global NoPE layer with EMA cosine routing, as in the launch arms.
_LAYERED_CONFIG = GrugModelConfig(
    vocab_size=64,
    hidden_dim=32,
    intermediate_dim=64,
    num_layers=2,
    num_heads=4,
    num_kv_heads=1,
    max_seq_len=32,
    n_partitions=4,
    partition_top_k=2,
    local_window=4,
    router_cosine_temp=10.0,
    router_key_prev_token=True,
    router_bias=False,
    centroid_update=CentroidUpdate.EMA,
    centroid_ema_source=CentroidEmaSource.QUERIES,
    centroid_reseed_fraction=0.1,
    layer_pattern="LG",
    sliding_window=4,
)


def test_routing_only_counts_every_allowed_key():
    q_content, k_content, q, k, v, centroids = _inputs()
    out, stats = routed_partition_attention(
        q_content, k_content, q, k, v, centroids, AttentionMask.causal(), top_k=1, local_window=2, attend=False
    )
    assert out is None
    np.testing.assert_allclose(stats.keys_fraction, 1.0)
    np.testing.assert_allclose(stats.keys_per_query, (SEQ_LEN + 1) / 2)


def _mask(segmented: bool) -> AttentionMask:
    """Causal, or causal over two packed documents per row whose boundaries differ between the rows."""
    if not segmented:
        return AttentionMask.causal()
    segment_ids = jnp.array([[0] * 6 + [1] * 10, [0] * 11 + [1] * 5], dtype=jnp.int32)
    return AttentionMask.causal().with_segment_ids(segment_ids)


@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("chunk", [4, 8])
def test_query_chunks_give_the_same_output_stats_and_gradients(chunk: int, segmented: bool):
    q_content, k_content, q, k, v, centroids = _inputs()
    mask = _mask(segmented)

    def loss(q_content, k_content, q, k, v, centroids, query_chunk):
        out, stats = routed_partition_attention(
            q_content,
            k_content,
            q,
            k,
            v,
            centroids,
            mask,
            top_k=2,
            local_window=3,
            compute_distill=True,
            query_chunk=query_chunk,
        )
        return jnp.sum(jnp.sin(out)) + stats.distill_loss + stats.load_balancing_loss, (out, stats)

    grad = jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)
    (_, (whole, whole_stats)), whole_grads = grad(q_content, k_content, q, k, v, centroids, None)
    (_, (chunked, chunked_stats)), chunked_grads = grad(q_content, k_content, q, k, v, centroids, chunk)
    np.testing.assert_allclose(chunked, whole, rtol=1e-6, atol=1e-6)
    for name in ("distill_loss", "keys_per_query", "keys_fraction", "load_balancing_loss"):
        np.testing.assert_allclose(getattr(chunked_stats, name), getattr(whole_stats, name), rtol=1e-6)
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


def test_global_layer_runs_dense_attention_during_the_warmup():
    # A routed G layer and a dense G layer built from the same key have the same q, k, v and o weights. In the warmup
    # the routed layer must give the dense layer's output exactly; after it, the routed output.
    x = jax.random.normal(jax.random.key(2), (2, 16, _LAYERED_CONFIG.hidden_dim))
    mask = AttentionMask.causal()
    with jax.set_mesh(compact_grug_mesh()):
        routed = Transformer.init(dataclasses.replace(_LAYERED_CONFIG, attention_query_chunk=8), key=jax.random.key(0))
        dense = Transformer.init(dataclasses.replace(_LAYERED_CONFIG, route_global=False), key=jax.random.key(0))
        run = eqx.filter_jit(lambda attn, x, flag: attn(x, mask, flag)[0])
        warmup = run(routed.blocks[1].attn, x, jnp.asarray(True))
        after = run(routed.blocks[1].attn, x, jnp.asarray(False))
        dense_out = run(dense.blocks[1].attn, x, False)
        routed_out = run(routed.blocks[1].attn, x, False)
    np.testing.assert_array_equal(warmup, dense_out)
    np.testing.assert_array_equal(after, routed_out)
    assert not np.allclose(routed_out, dense_out)


@pytest.mark.parametrize("update", [CentroidUpdate.EMA, CentroidUpdate.FROZEN])
def test_train_step_is_the_dense_arm_during_the_warmup(update: CentroidUpdate):
    batch = GrugLmExample(
        tokens=jnp.tile(jnp.arange(1, 13, dtype=jnp.int32), 6)[:64].reshape(2, 32),
        loss_weight=jnp.ones((2, 32), dtype=jnp.float32),
        attn_mask=AttentionMask.causal(),
    )
    warmup_config = dataclasses.replace(
        _LAYERED_CONFIG,
        router_key_prev_token=False,
        centroid_update=update,
        dense_warmup_steps=2,
        attention_query_chunk=8,
    )
    dense_config = dataclasses.replace(_LAYERED_CONFIG, route_global=False)
    optimizer = optax.adam(1e-2)
    mp = jmp.get_policy("f32")
    train_step = _make_train_step(optimizer, mp, z_loss_weight=0.0, ema_beta=None)

    def shared(params: Transformer) -> list[jax.Array]:
        # Every weight but the routed layer's centroids, which only the routed arm has.
        blocks = [(b.rms_attn, b.attn.w_q, b.attn.w_k, b.attn.w_v, b.attn.w_o, b.rms_mlp, b.mlp) for b in params.blocks]
        return jax.tree.leaves((params.token_embed, params.output_proj, params.final_norm, blocks))

    with jax.set_mesh(compact_grug_mesh()):
        state = initial_state(warmup_config, optimizer=optimizer, mp=mp, key=jax.random.PRNGKey(0), ema_beta=None)
        dense = initial_state(dense_config, optimizer=optimizer, mp=mp, key=jax.random.PRNGKey(0), ema_beta=None)
        for _ in range(2):
            state, metrics, _ = train_step(state, batch)
            dense, dense_metrics, _ = train_step(dense, batch)
            assert float(metrics["train/loss"]) == float(dense_metrics["train/loss"])
            assert float(metrics["train/router/aux_loss_weighted"]) == 0.0
        for leaf, dense_leaf in zip(shared(state.params), shared(dense.params), strict=True):
            np.testing.assert_array_equal(leaf, dense_leaf)
        # Step 2 is past the warmup: the loss is the routed model's, router losses included.
        routed_loss = float(
            eqx.filter_jit(lambda m: m.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask))(
                state.params
            )
        )
        state, metrics, _ = train_step(state, batch)
    np.testing.assert_allclose(float(metrics["train/loss"]), routed_loss, rtol=1e-6)
    assert float(metrics["train/router/aux_loss_weighted"]) > 0.0


def test_layer_pattern_routes_only_global_layers():
    with jax.set_mesh(compact_grug_mesh()):
        routed = Transformer.init(_LAYERED_CONFIG, key=jax.random.key(0))
        dense = Transformer.init(dataclasses.replace(_LAYERED_CONFIG, route_global=False), key=jax.random.key(0))
    assert routed.blocks[0].attn.centroids is None
    assert routed.blocks[1].attn.centroids is not None
    assert all(block.attn.centroids is None and block.attn.w_prev is None for block in dense.blocks)

    # A dense G layer is plain causal attention with no positional encoding.
    attn = dense.blocks[1].attn
    x = jax.random.normal(jax.random.key(2), (2, 16, _LAYERED_CONFIG.hidden_dim))
    head_dim = _LAYERED_CONFIG.inferred_head_dim

    def heads(w):
        return (x @ np.asarray(w)).reshape(2, 16, -1, head_dim)

    expected = reference_attention(
        heads(attn.w_q), heads(attn.w_k), heads(attn.w_v), AttentionMask.causal(), logits_dtype=jnp.float32
    )
    with jax.set_mesh(compact_grug_mesh()):
        out, stats = attn(x, AttentionMask.causal())
    assert stats is None
    np.testing.assert_allclose(out, expected.reshape(2, 16, -1) @ np.asarray(attn.w_o), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("query_chunk", [None, 8])
def test_layered_model_does_not_read_future_tokens(query_chunk: int | None):
    tokens = jax.random.randint(jax.random.key(1), (2, 32), 0, _LAYERED_CONFIG.vocab_size)
    config = dataclasses.replace(_LAYERED_CONFIG, attention_query_chunk=query_chunk)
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


@pytest.mark.parametrize("update", list(CentroidUpdate))
def test_train_step_moves_centroids_only_by_their_update_rule(update):
    config = dataclasses.replace(_LAYERED_CONFIG, centroid_update=update, dense_warmup_steps=1)
    tokens = jax.random.randint(jax.random.key(1), (2, config.max_seq_len), 0, config.vocab_size)
    batch = GrugLmExample(
        tokens=tokens, loss_weight=jnp.ones(tokens.shape, jnp.float32), attn_mask=AttentionMask.causal()
    )
    # Weight decay moves a weight even with a zero gradient, so it would move frozen centroids if they were not
    # restored.
    optimizer = optax.adamw(1e-2, weight_decay=0.1)
    mp = jmp.get_policy("f32")
    with jax.set_mesh(compact_grug_mesh()):
        state = initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(0), ema_beta=None)
        init = np.asarray(state.params.blocks[1].attn.centroids)
        train_step = _make_train_step(optimizer, mp, z_loss_weight=0.0, ema_beta=None)
        keys_read = []
        for _ in range(2):
            state, metrics, _ = train_step(state, batch)
            keys_read.append(float(metrics["train/router/keys_fraction"]))
        centroids = np.asarray(state.params.blocks[1].attn.centroids)

    # Step 0 is the dense warmup, step 1 routes.
    assert keys_read[0] == 1.0 > keys_read[1]
    if update == CentroidUpdate.FROZEN:
        np.testing.assert_array_equal(centroids, init)
    else:
        assert not np.allclose(centroids, init)
    if update == CentroidUpdate.EMA:
        np.testing.assert_allclose(np.linalg.norm(centroids, axis=-1), 1.0, rtol=1e-5)
