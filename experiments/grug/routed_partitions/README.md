# grug-routed-partitions

A copy of [`base`](../base/) whose attention routes each query to learned content partitions of the keys,
the way an MoE router sends a token to a few experts. Keys are grouped by what they contain instead of where they
are, and the router learns from the language-modeling loss.

The partitions resemble the content clusters of the Routing Transformer
([Roy et al., 2021](https://arxiv.org/abs/2003.05997)), where queries and keys attend within shared k-means clusters.
Here the centroids are model parameters trained by gradient: a gated softmax passes the cross-entropy gradient to
them, and a Switch-style loss balances the keys across partitions. Each query also reads several partitions plus a
local window.

## Mechanism

Each KV head has `n_partitions` learned centroids `C`. Routing reads the pre-RoPE q and k, so it depends on content
only. The attention logits use the RoPE'd q and k as usual.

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

Routing is hard from step 0, so training and evaluation see the same attention.

## Knobs

| Field | Launch default | Meaning |
| --- | --- | --- |
| `n_partitions` | 16 | centroids per KV head |
| `partition_top_k` | 2 | partitions each query reads |
| `local_window` | 128 | recent keys every query reads, itself included |
| `router_aux_weight` | 1e-2 | load-balancing loss weight |
| `router_distill_weight` | 0 | distillation KL weight; 0 turns it off |

With `partition_top_k=1` the renormalized gate is always 1, so the query side of the router gets no gradient from
the attention and only the key memberships learn. Use 2 or more.

At 4096 tokens with balanced partitions, a query at position `i` reads about `min(i + 1, 128) + (i + 1 - 128) / 8`
keys: 624 at the end of the sequence and 366 on average, about 18% of the causal keys. The real number depends on
how evenly keys spread over partitions, so the trainer logs it.

## Metrics

Besides the base metrics, the train step logs `train/cross_entropy_loss` and, under `train/router/`, the weighted
auxiliary loss, the load-balancing and distillation losses, and the mean keys read per query (`keys_per_query`, and
`keys_fraction` as a share of the causal keys). Per layer it also logs the largest partition's share of keys
(`max_partition_fraction`) and the entropy of the partition shares (`partition_entropy`; `log P` is uniform).

## Cost

`routed_partition_attention` materializes the full `[Q, K]` logits and masks them, so it costs as much as dense
reference attention in FLOPs and memory, plus the routing einsums. The sparsity is only in the math. Saving compute
and KV reads needs a gather or block-sparse kernel that reads each query's partitions, and keys per partition vary
with the data, so such a kernel needs variable-length segments or a capacity limit.

## Launch

```bash
uv run python experiments/grug/routed_partitions/launch.py --version dev --run
```
