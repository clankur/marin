# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.examples import GrugLmExample
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import Pbatch, compact_grug_mesh

from experiments.grug.recall_eval import (
    build_recall_evaluator,
    most_frequent_ids,
    next_token_loss_and_prediction,
    previous_occurrence,
    recall_metric_sums,
    recall_metrics,
    recall_positions,
    target_counts,
)


def _brute_force_recall(
    tokens: np.ndarray, frequent: np.ndarray, window: int, segment_ids: np.ndarray | None = None
) -> np.ndarray:
    """The CPU benchmark's definition, O(S^2): some earlier copy of the target at least `window` back, none closer.

    With segment ids, only copies in the target's own segment count.
    """
    _, seq_len = tokens.shape
    targets = np.pad(tokens[:, 1:], ((0, 0), (0, 1)))
    holds_target = tokens[:, None, :] == targets[:, :, None]  # [B, Q, K]
    if segment_ids is not None:
        target_segment = np.pad(segment_ids[:, 1:], ((0, 0), (0, 1)), constant_values=-1)
        holds_target &= segment_ids[:, None, :] == target_segment[:, :, None]
    q = np.arange(seq_len)[:, None]
    k = np.arange(seq_len)[None, :]
    far = (k <= q) & (q - k >= window)
    near = (k <= q) & (q - k < window)
    recall = (holds_target & far).any(-1) & ~(holds_target & near).any(-1) & ~np.isin(targets, frequent)
    recall[:, -1] = False
    return recall


def test_previous_occurrence_matches_a_python_loop():
    tokens = np.array([[5, 3, 5, 5, 1, 3, 9, 1], [0, 0, 0, 2, 0, 2, 7, 7]], dtype=np.int32)
    expected = np.full(tokens.shape, -1)
    for b in range(tokens.shape[0]):
        last: dict[int, int] = {}
        for t, token in enumerate(tokens[b]):
            expected[b, t] = last.get(int(token), -1)
            last[int(token)] = t
    np.testing.assert_array_equal(previous_occurrence(jnp.asarray(tokens)), expected)


def test_recall_mask_matches_brute_force_on_a_hand_built_sequence():
    # Window 3. Position 5 predicts 7, last seen at 1 (4 back): recall. Position 6 predicts 8, seen at 2 (4 back) and
    # never closer: recall. Position 7 predicts 7, seen at 6 (1 back): local. Position 9 predicts 9 (frequent).
    # Position 10 predicts 4, first seen at 0 (10 back): recall. Position 3 predicts 1, never seen: not recall.
    tokens = np.array([[4, 7, 8, 2, 1, 3, 7, 8, 7, 9, 9, 4]], dtype=np.int32)
    frequent = np.array([9], dtype=np.int32)
    recall = np.asarray(recall_positions(jnp.asarray(tokens), jnp.asarray(frequent), window=3))
    expected = np.zeros_like(recall)
    expected[0, [5, 6, 10]] = True
    np.testing.assert_array_equal(recall, expected)
    np.testing.assert_array_equal(recall, _brute_force_recall(tokens, frequent, window=3))


def test_recall_mask_matches_brute_force_on_random_sequences():
    rng = np.random.default_rng(0)
    for vocab, seq_len, window in ((6, 40, 3), (20, 64, 8), (50, 128, 32)):
        tokens = rng.integers(0, vocab, size=(3, seq_len)).astype(np.int32)
        frequent = np.array([0, 1], dtype=np.int32)
        recall = np.asarray(recall_positions(jnp.asarray(tokens), jnp.asarray(frequent), window=window))
        np.testing.assert_array_equal(recall, _brute_force_recall(tokens, frequent, window=window))
        # Packed documents: a copy in an earlier document does not count.
        segment_ids = np.cumsum(rng.random(size=(3, seq_len)) < 0.05, axis=-1).astype(np.int32)
        recall = recall_positions(jnp.asarray(tokens), jnp.asarray(frequent), jnp.asarray(segment_ids), window=window)
        expected = _brute_force_recall(tokens, frequent, window=window, segment_ids=segment_ids)
        np.testing.assert_array_equal(np.asarray(recall), expected)


def test_most_frequent_ids_counts_scored_targets_and_breaks_ties_to_the_lower_id():
    tokens = jnp.array([[1, 4, 4, 2, 2, 3, 3, 0]], dtype=jnp.int32)
    weight = jnp.array([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=jnp.float32)
    counts = target_counts(tokens, weight, vocab_size=6)
    # Targets of the scored positions 0..6 are 4, 4, 2, 2, 3, 3, 0; position 7 is unscored.
    np.testing.assert_array_equal(counts, [1, 0, 2, 2, 2, 0])
    np.testing.assert_array_equal(most_frequent_ids(counts, 2), [2, 3])


def _hidden_and_head(seed: int, batch: int, seq_len: int, hidden_dim: int, vocab: int):
    k_h, k_w, k_t = jax.random.split(jax.random.key(seed), 3)
    hidden = jax.random.normal(k_h, (batch, seq_len, hidden_dim), dtype=jnp.float32)
    lm_head = jax.random.normal(k_w, (hidden_dim, vocab), dtype=jnp.float32)
    tokens = jax.random.randint(k_t, (batch, seq_len), 0, vocab, dtype=jnp.int32)
    return hidden, lm_head, tokens


def test_recall_loss_is_the_full_loss_when_every_position_counts():
    hidden, lm_head, tokens = _hidden_and_head(0, batch=2, seq_len=24, hidden_dim=8, vocab=16)
    weight = jnp.ones_like(tokens, dtype=jnp.float32).at[:, -1].set(0.0)
    with jax.set_mesh(compact_grug_mesh()):
        loss, prediction = next_token_loss_and_prediction(hidden, lm_head, tokens)
        labels = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1)))
        full = fused_linear_softmax_cross_entropy_loss(hidden, lm_head, labels, weight=weight, reduction="mean")
    logits = jnp.einsum("bsh,hv->bsv", hidden, lm_head)
    np.testing.assert_array_equal(prediction, jnp.argmax(logits, axis=-1))
    every = jnp.ones_like(tokens, dtype=jnp.bool_)
    metrics = recall_metrics(recall_metric_sums(loss, prediction == labels, weight, every), "eval")
    np.testing.assert_allclose(metrics["eval/recall/loss"], float(full), rtol=1e-6)
    assert metrics["eval/recall/position_fraction"] == 1.0
    np.testing.assert_allclose(
        metrics["eval/recall/accuracy"], float(jnp.sum((prediction == labels) * weight) / jnp.sum(weight)), rtol=1e-6
    )


def test_recall_metric_matches_reference_values():
    # Fixed inputs and outputs: every variant's copy of this file must reproduce these numbers.
    hidden, lm_head, tokens = _hidden_and_head(3, batch=2, seq_len=96, hidden_dim=8, vocab=24)
    weight = jnp.ones_like(tokens, dtype=jnp.float32)
    frequent = most_frequent_ids(target_counts(tokens, weight, vocab_size=24), 3)
    recall = recall_positions(tokens, frequent)
    with jax.set_mesh(compact_grug_mesh()):
        loss, prediction = next_token_loss_and_prediction(hidden, lm_head, tokens)
    labels = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1)))
    metrics = recall_metrics(recall_metric_sums(loss, prediction == labels, weight, recall), "eval")
    np.testing.assert_array_equal(frequent, [12, 15, 7])
    assert int(recall.sum()) == 17
    np.testing.assert_allclose(metrics["eval/recall/position_fraction"], 17 / 192)
    np.testing.assert_allclose(metrics["eval/recall/accuracy"], 1 / 17)
    np.testing.assert_allclose(metrics["eval/recall/loss"], 5.7215208, rtol=1e-5)
    np.testing.assert_allclose(metrics["eval/recall/other_loss"], 6.0592501, rtol=1e-5)


def test_recall_evaluator_reads_fixed_batches():
    rng = np.random.default_rng(1)
    vocab, seq_len, hidden_dim = 1000, 96, 4
    # Each sequence repeats a 40-token pattern, so its second copy is all recall positions but for frequent ids.
    patterns = [rng.integers(0, vocab, size=40) for _ in range(6)]
    # Two packed documents per sequence; recall only counts copies within a document.
    segment_ids = jnp.asarray([0] * 48 + [1] * 48, jnp.int32)
    examples = [
        GrugLmExample.causal(jnp.asarray(np.tile(p, 3)[:seq_len], jnp.int32), segment_ids=segment_ids) for p in patterns
    ]
    model = {"embed": jnp.asarray(rng.normal(size=(vocab, hidden_dim)), jnp.float32)}
    model["head"] = model["embed"].T
    mesh = compact_grug_mesh()
    with jax.set_mesh(mesh):
        evaluator = build_recall_evaluator(
            tagged_eval_sets=[(ListAsyncDataset(examples[:3]), ["a"]), (ListAsyncDataset(examples[3:]), ["b"])],
            num_batches=2,
            batch_size=2,
            max_examples_per_dataset=None,
            mesh=mesh,
            batch_axis_resource=("replica_dcn", "data"),
            hidden_fn=lambda m, batch: m["embed"].at[batch.tokens].get(out_sharding=Pbatch),
            lm_head_fn=lambda m: m["head"],
            vocab_size=vocab,
        )
        assert evaluator is not None
        first = evaluator.evaluate(model)
        second = evaluator.evaluate(model)
    assert first == second
    assert 0 < first["eval/recall/position_fraction"] < 1
    assert first["eval/recall/positions"] > 0
