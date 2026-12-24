# grug-routed-partitions

A copy of [`base`](../base/) whose attention routes each query to learned content partitions of the keys,
the way an MoE router sends a token to a few experts. Keys are grouped by what they contain instead of where they
are, and the router learns from the language-modeling loss.

The partitions resemble the content clusters of the Routing Transformer
([Roy et al., 2021](https://arxiv.org/abs/2003.05997)), where queries and keys attend within shared k-means clusters.
The centroids are either model parameters trained by gradient, where a gated softmax passes the cross-entropy
gradient to them and a Switch-style loss balances the keys across partitions, or a running k-means (EMA) of the
queries or keys of the training batches, or fixed at their random init. Each query also reads several partitions plus
a local window.

## Mechanism

Each KV head has `n_partitions` centroids `C`. Routing reads the pre-RoPE q and k, so it depends on content only.
The attention logits use the RoPE'd q and k as usual.

- **Keys.** Key `j` has soft membership `π_j = softmax(k_j · C / sqrt(D))` and joins partition `e(j) = argmax π_j`.
  A key's partition depends on that key alone, so routing cannot carry information from later positions.
- **Queries.** The gate logits `q · C / sqrt(D)` are summed over the query heads of a GQA group, so the group shares
  one selection and reads one set of keys. A query selects its `partition_top_k` best partitions. Its gate `g(q)` is
  a softmax over the selected logits only.
- **Gated softmax.** Attention is one softmax over the allowed keys: the causal and segment mask, and either the
  key's partition is selected or the key is in the query's last `local_window` positions. A routed key's logit gets
  the bias `log(top_k · g_e(j)(q)) + log(P · π_j[e(j)])`. The constants make the bias 0 under uniform routing. The
  gate and both centroid paths (query and key) get a cross-entropy gradient through this bias.
- **Local window.** Every query reads its last `local_window` keys whatever their partition, so local context does
  not depend on the router. These keys get no bias, so routing neither raises nor lowers them.
- **Load balancing.** Each layer adds a Switch-Transformer loss `P · Σ_e f_e · P_e`, where `f_e` is the fraction of
  keys assigned to partition `e` and `P_e` the mean of `π` over keys. It is 1 for uniform assignment and approaches
  `P` when every key collapses into one partition. The layer mean is weighted by `router_aux_weight`.
- **Distillation (optional).** With `router_distill_weight > 0`, a KL term pulls the gate, taken as a softmax over
  all partitions, toward the share of the dense attention mass that each partition receives outside the local
  window. The dense attention is under stop-gradient.
- With `partition_top_k == n_partitions` and uniform routing (for example zero centroids), the result equals dense
  causal attention.

Routing is hard from step 0 unless `dense_warmup_steps` is set, and evaluation always routes.

### Router options

- **Cosine routing.** `router_cosine_temp` unit-normalizes q, k and the centroids and scales their dot products by the
  temperature, so no centroid wins on norm alone.
- **No routing bias.** `router_bias=False` drops the gated-softmax bias: the routing is a pure mask, and attention over
  the keys read is plain softmax attention.
- **Previous-token routing key.** `router_key_prev_token` adds a learned projection of the previous position's block
  input to the routing key, so a key can be filed under the token before it.
- **Dense warmup.** For the first `dense_warmup_steps` training steps, routed layers run dense causal attention: the
  same `attention` call a dense G layer makes, on the same q, k and v, and the router losses are off, so a run with a
  warmup starts exactly as the dense arm does. Routing still runs, so EMA centroids keep tracking the batches. The
  train step switches with `lax.cond` on the step count; evaluation always routes, whatever the step.

### Centroid updates

`centroid_update` sets how the centroids change:

- `gradient` (default): the optimizer trains them through the routing bias and the load-balancing loss.
- `ema`: no gradient. After each optimizer step, the training step moves every centroid to
  `decay * c + (1 - decay) * mean(assigned)`, a running k-means step over the training batch
  (`model.update_centroids`). `centroid_ema_source` picks the vectors: keys under their partition, query heads under
  their group's top-1 partition, or both. With queries only, the centroids cluster the queries and a key joins the
  query cluster that scores it highest. A partition assigned less than `centroid_reseed_fraction` of its uniform share
  is re-seeded with a random vector of the batch's first sequence.
- `frozen`: no gradient, no EMA, and no weight decay. The centroids stay at their random init, a control for whether
  learning the routing matters.

Frozen and EMA centroids restart from their pre-step values after each optimizer step, since weight decay moves a
weight even with zero gradient. Evaluation runs the model only, so it never moves the centroids.

## Layer layout

`layer_pattern` interleaves local and global layers, one letter per layer. `L` layers use RoPE and causal attention
over the last `sliding_window` keys. `G` layers use no positional encoding (NoPE) and routed partition attention over
the whole prefix, or dense causal attention with `route_global=False`. Only routed layers carry centroids, router
losses and router metrics, so a dense G layer is plain dense attention. Without `layer_pattern`, every layer is a RoPE
routed layer.

## Knobs

| Field | `partitions-ema` arm | Meaning |
| --- | --- | --- |
| `n_partitions` | 16 | centroids per KV head |
| `partition_top_k` | 4 | partitions each query reads |
| `local_window` | 32 | recent keys every query reads, itself included |
| `router_aux_weight` | 1e-2 | load-balancing loss weight |
| `router_distill_weight` | 0 | distillation KL weight; 0 turns it off |
| `router_cosine_temp` | 10 | cosine routing temperature; None routes on scaled dot products |
| `router_key_prev_token` | False | add the previous position to the routing key |
| `router_bias` | False | gated-softmax bias on routed keys |
| `centroid_update` | `ema` | `gradient`, `ema` or `frozen` |
| `centroid_ema_decay` | 0.99 | EMA decay |
| `centroid_ema_source` | `queries` | `keys`, `queries` or `queries_and_keys` |
| `centroid_reseed_fraction` | 0.1 | dead-partition threshold, as a share of the uniform load |
| `dense_warmup_steps` | 500 | training steps of dense attention in routed layers |
| `attention_query_chunk` | 1024 | queries per chunk of the routed `[Q, K]` logits; None builds them at once |
| `layer_pattern` | `LGLGLGLGLGLG` | L and G layers |
| `route_global` | True | route the G layers; False makes them dense |
| `sliding_window` | 32 | keys each L-layer query reads |

With gradient-trained centroids and `partition_top_k=1`, the renormalized gate is always 1, so the query side of the
router gets no gradient from the attention and only the key memberships learn. Use 2 or more.

At 4096 tokens with balanced partitions, a query at position `i` of the learned-centroid arm reads
`min(i + 1, 32) + (i + 1 - 32) / 4` keys: 536 on average and 1048 at the end of the sequence. The real number depends
on how evenly keys spread over partitions, so the trainer logs it. Each query also scores the 16 centroids.

## Metrics

Besides the base metrics, the train step logs `train/cross_entropy_loss` and, under `train/router/`, the weighted
auxiliary loss, the load-balancing and distillation losses, and the mean keys read per query over the routed layers
(`keys_per_query`, and `keys_fraction` as a share of the causal keys). Per routed layer `i` it also logs these under
`layer_{i}/`, with the largest partition's share of keys (`max_partition_fraction`) and the entropy of the partition
shares (`partition_entropy`; `log P` is uniform). During the dense warmup the key counts are those of dense
attention, and the weighted auxiliary loss is 0.

Every eval also logs the loss on recall positions (`experiments/grug/recall_eval.py`, shared by every variant of the
comparison): positions whose next token occurred earlier in the same document but not among the last 32 tokens (the
L layers' window), and is not one of the 100 most frequent targets of the recall eval batches. Only a global layer can
see the earlier occurrence, so these positions measure what its sparse attention retrieves. It logs
`eval/recall/{loss,accuracy,position_fraction,other_loss,positions}`.

## Cost

`routed_partition_attention` materializes the full `[Q, K]` logits and masks them, so it costs as much as dense
reference attention in FLOPs and memory, plus the routing einsums. The sparsity is only in the math. Saving compute
and KV reads needs a gather or block-sparse kernel that reads each query's partitions, and keys per partition vary
with the data, so such a kernel needs variable-length segments or a capacity limit.

`attention_query_chunk` bounds the memory: the routed layer builds its logits that many queries at a time, each chunk
under `jax.checkpoint`, so the backward pass holds one chunk's `[Q, K]` arrays at a time. The output, stats and
gradients are the same as without it.

## Launch

`launch.py` builds three arms of the L/G sparse-attention comparison, which differ only in the G layers: dense MQA
(`dense-mqa`), EMA query-built centroids (`partitions-ema`) and frozen random centroids (`partitions-frozen`). All
log to the W&B group `grug-sparse-lg-4k`, where arms of other variants at the same read budget can join them.

```bash
uv run python experiments/grug/routed_partitions/launch.py --version dev --run
```
