# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recall-position eval for the L/G sparse-attention comparison.

A position counts as a recall position when its next token can only be copied from a key outside the 32-key local
window: the token occurred earlier in the sequence, none of its occurrences is among the last `RECALL_WINDOW` tokens,
and it is not one of the most frequent tokens. These are the positions where a global layer's sparse attention has to
find the right key, so the arms of the comparison differ most there. The metric reads only tokens and runs only in
eval, so it never touches training.

Every sparse-attention variant (``routed_kv``, ``routed_partitions``, ``nsa``) runs this same file; only the function
that maps a model and a batch to final hidden states is the variant's own.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

import jax
import jax.numpy as jnp
import levanter.tracker
from haliax import Axis
from jax.sharding import Mesh, auto_axes, reshard
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, Bool, Float, Int
from levanter.callbacks import StepInfo
from levanter.data.dataset import AsyncDataset
from levanter.data.loader import DataLoader
from levanter.data.text.examples import GrugLmExample
from levanter.eval import DomainTaggedDataset
from levanter.grug.loss import _token_dim_specs
from levanter.grug.sharding import _current_mesh, _reshard_for_shard_map, keep_reduced
from levanter.kernels.pallas.autotune_utils import named_sharding_of
from levanter.kernels.pallas.fused_cross_entropy_loss import fused_cross_entropy_loss_and_logsumexp_penalty

logger = logging.getLogger(__name__)

# The local window of the L layers: a target seen within the last RECALL_WINDOW tokens is a local copy, not a recall.
RECALL_WINDOW = 32
# Targets among this many most frequent ids are excluded: they recur everywhere and need no lookup.
NUM_FREQUENT_TOKENS = 100
# Seed of the shuffle that mixes the eval sets before the recall batches are taken.
RECALL_EVAL_SHUFFLE_SEED = 0

M = TypeVar("M")


def previous_occurrence(tokens: Int[Array, "B S"]) -> Int[Array, "B S"]:
    """For each position, the position of the previous occurrence of the same token in its row, or -1.

    A stable sort by token id puts each token's occurrences next to each other in position order, so the previous
    occurrence is the neighbor in sorted order. O(S log S) per row.
    """
    order = jnp.argsort(tokens, axis=-1, stable=True)
    sorted_tokens = jnp.take_along_axis(tokens, order, axis=-1)
    repeat = sorted_tokens[..., 1:] == sorted_tokens[..., :-1]
    none = jnp.full((*tokens.shape[:-1], 1), -1, dtype=order.dtype)
    previous_sorted = jnp.concatenate([none, jnp.where(repeat, order[..., :-1], -1)], axis=-1)
    rank = jnp.argsort(order, axis=-1, stable=True)
    return jnp.take_along_axis(previous_sorted, rank, axis=-1)


def recall_positions(
    tokens: Int[Array, "B S"],
    frequent_ids: Int[Array, " F"],
    segment_ids: Int[Array, "B S"] | None = None,
    *,
    window: int = RECALL_WINDOW,
) -> Bool[Array, "B S"]:
    """Positions t whose target y = tokens[t + 1] needs a key more than `window` tokens back.

    Position t counts if y occurs among tokens[: t - window + 1] but not among tokens[t - window + 1 : t + 1], and y
    is not in `frequent_ids`. The last occurrence of y at or before t decides both: it must be at least `window`
    positions back. With `segment_ids` (packed documents, which cannot attend to each other) that occurrence must
    also be in the target's document; documents are contiguous, so the last occurrence is the one to check. The last
    position has no target and never counts.
    """
    seq_len = tokens.shape[-1]
    targets = tokens[..., 1:]
    # The previous occurrence of tokens[t + 1] is the last occurrence of the target at or before t.
    last_seen = previous_occurrence(tokens)[..., 1:]
    positions = jnp.arange(seq_len - 1)
    recall = (last_seen >= 0) & (positions - last_seen >= window)
    if segment_ids is not None:
        seen_segment = jnp.take_along_axis(segment_ids, jnp.maximum(last_seen, 0), axis=-1)
        recall = recall & (seen_segment == segment_ids[..., 1:])
    recall = recall & ~jnp.isin(targets, frequent_ids)
    return jnp.pad(recall, [(0, 0)] * (tokens.ndim - 1) + [(0, 1)])


def next_token_targets(tokens: Int[Array, "B S"]) -> Int[Array, "B S"]:
    return jnp.pad(tokens[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)


def target_counts(tokens: Int[Array, "B S"], loss_weight: Float[Array, "B S"], vocab_size: int) -> Int[Array, " V"]:
    """How often each id is the target of a scored position."""
    targets = next_token_targets(tokens)
    scored = (loss_weight > 0).astype(jnp.int32)
    mesh = _current_mesh()
    if mesh is not None and not mesh.empty:
        # The counts are replicated; gather the (small) token ids first so the scatter needs no collective.
        targets, scored = reshard(targets, P()), reshard(scored, P())
    return jnp.zeros((vocab_size,), jnp.int32).at[targets.reshape(-1)].add(scored.reshape(-1))


def most_frequent_ids(counts: Int[Array, " V"], num: int = NUM_FREQUENT_TOKENS) -> Int[Array, " F"]:
    """The `num` ids with the highest counts (all ids if the vocabulary is smaller); ties go to the lower id."""
    return jax.lax.top_k(counts, min(num, counts.shape[0]))[1]


def next_token_loss_and_prediction(
    hidden: Float[Array, "B S D"], lm_head: Float[Array, "D V"], tokens: Int[Array, "B S"]
) -> tuple[Float[Array, "B S"], Int[Array, "B S"]]:
    """Per-position next-token cross-entropy and argmax prediction, without materializing the logits.

    The same fused kernel as the model's eval loss, asked for its argmax as well, under the same shard_map.
    """
    labels = next_token_targets(tokens)
    hidden_dim = hidden.shape[-1]

    def shard(shard_hidden: jax.Array, shard_lm_head: jax.Array, shard_labels: jax.Array):
        loss, prediction = fused_cross_entropy_loss_and_logsumexp_penalty(
            shard_hidden.reshape((-1, hidden_dim)),
            shard_labels.reshape((-1,)),
            shard_lm_head,
            reduction=None,
            logsumexp_weight=None,
            dtype=jnp.float32,
            return_argmax=True,
        )
        return loss.reshape(shard_labels.shape), prediction.reshape(shard_labels.shape).astype(jnp.int32)

    mesh = _current_mesh()
    if mesh is None or mesh.empty:
        return shard(hidden, lm_head, labels)
    token_dims = _token_dim_specs(hidden)
    hidden_spec, label_spec = P(*token_dims, None), P(*token_dims)
    lm_head_spec = keep_reduced(P(None, None), lm_head)
    return jax.shard_map(
        shard,
        mesh=mesh,
        in_specs=(hidden_spec, lm_head_spec, label_spec),
        out_specs=(label_spec, label_spec),
        check_vma=False,
    )(
        _reshard_for_shard_map(hidden, mesh, hidden_spec),
        _reshard_for_shard_map(lm_head, mesh, lm_head_spec),
        _reshard_for_shard_map(labels, mesh, label_spec),
    )


def recall_metric_sums(
    loss: Float[Array, "B S"],
    correct: Bool[Array, "B S"],
    loss_weight: Float[Array, "B S"],
    recall: Bool[Array, "B S"],
) -> Float[Array, "6"]:
    """[recall loss, recall correct, recall weight, other loss, other weight, total weight], weighted sums."""
    weight = loss_weight.astype(jnp.float32)
    recall_weight = weight * recall
    other_weight = weight * ~recall
    loss = loss.astype(jnp.float32)
    return jnp.stack(
        [
            jnp.sum(recall_weight * loss),
            jnp.sum(recall_weight * correct),
            jnp.sum(recall_weight),
            jnp.sum(other_weight * loss),
            jnp.sum(other_weight),
            jnp.sum(weight),
        ]
    )


def recall_metrics(sums: Float[Array, "6"], prefix: str) -> dict[str, float]:
    """The logged metrics from `recall_metric_sums`, accumulated over the eval batches."""
    recall_loss, recall_correct, recall_weight, other_loss, other_weight, total_weight = (float(x) for x in sums)
    return {
        f"{prefix}/recall/loss": recall_loss / max(recall_weight, 1.0),
        f"{prefix}/recall/accuracy": recall_correct / max(recall_weight, 1.0),
        f"{prefix}/recall/position_fraction": recall_weight / max(total_weight, 1.0),
        f"{prefix}/recall/other_loss": other_loss / max(other_weight, 1.0),
        f"{prefix}/recall/positions": recall_weight,
    }


def _sharded_like(x: jax.Array, fn: Callable[..., jax.Array], *args: jax.Array) -> jax.Array:
    """Run `fn` under Auto axes and give its output the sharding of `x`; per-row token math has no layout rules."""
    sharding = named_sharding_of(x)
    if sharding is None:
        return fn(*args)
    # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
    wrapped: Callable[..., jax.Array] = auto_axes(fn, out_sharding=sharding)
    return wrapped(*args)


@dataclass
class RecallEvaluator(Generic[M]):
    """Recall-position loss and top-1 accuracy over a fixed set of eval batches.

    The batches are the first `num_batches` of the union of the eval sets, shuffled with a fixed seed, so every arm
    and every eval reads the same tokens. The frequent ids are the `NUM_FREQUENT_TOKENS` most common targets over the
    scored positions of those batches, counted once on the first eval.
    """

    loader: DataLoader[GrugLmExample]
    hidden_fn: Callable[[M, GrugLmExample], jax.Array]
    lm_head_fn: Callable[[M], jax.Array]
    vocab_size: int
    _frequent_ids: jax.Array | None = None

    def frequent_ids(self) -> jax.Array:
        if self._frequent_ids is None:

            @jax.jit
            def count(counts: jax.Array, batch: GrugLmExample) -> jax.Array:
                return counts + target_counts(batch.tokens, batch.loss_weight, self.vocab_size)

            counts = jnp.zeros((self.vocab_size,), jnp.int32)
            for batch in self.loader:
                counts = count(counts, batch)
            self._frequent_ids = most_frequent_ids(counts)
        return self._frequent_ids

    def evaluate(self, model: M, prefix: str = "eval") -> dict[str, float]:
        frequent_ids = self.frequent_ids()

        @jax.jit
        def accumulate(sums: jax.Array, model: M, batch: GrugLmExample) -> jax.Array:
            hidden = self.hidden_fn(model, batch)
            loss, prediction = next_token_loss_and_prediction(hidden, self.lm_head_fn(model), batch.tokens)
            correct = prediction == next_token_targets(batch.tokens)
            segments = batch.attn_mask.segment_ids
            if segments is None:
                recall = _sharded_like(batch.tokens, recall_positions, batch.tokens, frequent_ids)
            else:
                recall = _sharded_like(batch.tokens, recall_positions, batch.tokens, frequent_ids, segments[0])
            return sums + recall_metric_sums(loss, correct, batch.loss_weight, recall)

        sums = jnp.zeros((6,), jnp.float32)
        for batch in self.loader:
            sums = accumulate(sums, model, batch)
        return recall_metrics(sums, prefix)


def build_recall_evaluator(
    *,
    tagged_eval_sets: list[tuple[AsyncDataset[GrugLmExample], list[str]]],
    num_batches: int,
    batch_size: int,
    max_examples_per_dataset: int | None,
    mesh: Mesh,
    batch_axis_resource,
    hidden_fn: Callable[[M, GrugLmExample], jax.Array],
    lm_head_fn: Callable[[M], jax.Array],
    vocab_size: int,
) -> RecallEvaluator[M] | None:
    if not tagged_eval_sets or num_batches <= 0:
        return None
    dataset = DomainTaggedDataset(tagged_eval_sets, max_examples_per_dataset).as_async_dataset()
    dataset = dataset.shuffle(jax.random.PRNGKey(RECALL_EVAL_SHUFFLE_SEED)).map(lambda pair: pair[0])
    loader = DataLoader(
        dataset.take(num_batches * batch_size),
        Axis("batch", batch_size),
        max_buffered_batches=num_batches,
        mesh=mesh,
        axis_resources={"batch": batch_axis_resource},
    )
    return RecallEvaluator(loader=loader, hidden_fn=hidden_fn, lm_head_fn=lm_head_fn, vocab_size=vocab_size)


def cb_recall_evaluate(evaluator: RecallEvaluator, *, prefix: str = "eval") -> Callable[[StepInfo], None]:
    """Callback that logs the recall metrics of the current model, once per step."""
    last_eval_step: int | None = None

    def eval_callback(step: StepInfo, force: bool = False) -> None:
        del force
        nonlocal last_eval_step
        if step.step < 0 or last_eval_step == step.step:
            return
        start = time.perf_counter()
        metrics = evaluator.evaluate(step.model, prefix=prefix)
        metrics[f"{prefix}/recall/total_time"] = time.perf_counter() - start
        logger.info(
            f"{prefix} recall loss {metrics[f'{prefix}/recall/loss']:.3f}"
            f" accuracy {metrics[f'{prefix}/recall/accuracy']:.3f}"
            f" fraction {metrics[f'{prefix}/recall/position_fraction']:.3f}"
        )
        levanter.tracker.log(metrics, step=step.step)
        last_eval_step = step.step

    return eval_callback


__all__ = [
    "NUM_FREQUENT_TOKENS",
    "RECALL_WINDOW",
    "RecallEvaluator",
    "build_recall_evaluator",
    "cb_recall_evaluate",
    "most_frequent_ids",
    "next_token_loss_and_prediction",
    "previous_occurrence",
    "recall_metric_sums",
    "recall_metrics",
    "recall_positions",
    "target_counts",
]
