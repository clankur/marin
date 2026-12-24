# grug-routed-kv

A copy of [`base`](../base/) whose attention routes each query to a few blocks of the KV sequence, the way an MoE
router sends a token to a few experts. The goal is attention whose KV read per query is a fixed budget instead of the
whole context.

The design follows MoBA, Mixture of Block Attention ([Lu et al., 2025](https://arxiv.org/abs/2502.13189)):
parameter-free top-k gating over KV blocks by mean key, with the query's own block always attended. With
`kv_block_selection=BlockSelection.QUERY_HEAD` it is MoBA: every query head selects its own blocks. The default,
`BlockSelection.KV_GROUP`, has the query heads of a GQA group share one selection, so the group reads one set of KV
blocks. Either way the routed attention is masked dense math rather than a block-sparse FlashAttention kernel.

## Mechanism

The key sequence is cut into blocks of `kv_block_size` tokens. For a query, a block's router score is `q · mean(k)`
over the block's keys, which is the block's mean attention logit. The query attends to its own block plus the
`kv_top_k - 1` highest-scoring earlier blocks, and the softmax runs over those keys only. With
`BlockSelection.KV_GROUP` the query heads of a GQA group sum their scores and share one selection, so a group reads one
set of KV blocks. With `BlockSelection.QUERY_HEAD` each query head scores and selects on its own against its group's
KV head, as MoBA's reference does by repeating KV heads to the query heads.

- The router has no parameters and no auxiliary loss. The top-k choice carries no gradient, but q and k learn from
  the language-modeling loss through the attention over the selected blocks, and the router scores with that same q
  and k.
- Routing is hard: training past the dense warmup and evaluation see the same attention.
- In RoPE layers, scores use the RoPE'd q and k, so relative position is part of the score.
- A query's own block is always selected. Its mean key includes keys after the query, and keeping it out of the
  ranking keeps that future information out of the choice of the other blocks.
- Blocks with no key the base mask allows (future blocks, other packed documents) are never selected.
- Blocks are cut from the start of the packed sequence. MoBA's reference cuts them from the start of each document, so
  with packed documents a block can straddle a boundary and its mean key mixes both documents.
- With `kv_top_k * kv_block_size` at least the sequence length, the result equals dense causal attention.
- Selection is by top-k index, so ties still select exactly `kv_top_k` blocks, as in MoBA's reference.

## Layer layout

`layer_pattern` interleaves local and global layers, one letter per layer. `L` layers use RoPE and causal attention
over the last `sliding_window` keys. `G` layers use no positional encoding (NoPE) and routed KV attention over the
whole prefix, or dense causal attention with `route_global=False`. Without `layer_pattern`, every layer is a RoPE
routed layer.

The launch routes the G layers of `LGLGLGLGLGLG` with blocks of 128 and `kv_top_k=5`. At 4096 tokens a query at position
`i` reads its own block up to itself plus `min(4, i // 128)` earlier blocks: 536.5 keys on average and 640 at the end
of the sequence. Each query also scores the mean key of every earlier block. The MoBA arm uses the same blocks and
`kv_top_k`, so each query head reads as many keys; with one KV head, the keys a position reads from it are the union
of the 8 query heads' selections, up to the whole prefix.

## Dense warmup

For the first `dense_warmup_steps` training steps, routed G layers run dense causal attention instead: the same
`attention` call a dense G layer makes, on the same q, k and v. A run with a warmup therefore starts exactly as the
dense arm does. The train step switches with `lax.cond` on the step count; evaluation always routes, whatever the
step. With `dense_warmup_steps=0` the step traces the routed path alone, as before. The launch warms up for 500 of
its 2000 steps, like every sparse arm of the comparison; its evals run at steps 1000 and 2000, after the warmup.

## Cost

`routed_kv_attention` materializes the full `[Q, K]` logits and masks them, so it costs as much as dense reference
attention in both FLOPs and memory. The sparsity is only in the math. Saving compute and KV reads needs a block-sparse
kernel that takes the per-query block indices. Splash attention's masks are static, so it does not apply as is. The
launch block size of 128 matches Splash's block size so that such a kernel can tile the same way.

`attention_query_chunk` bounds the memory: the routed layer builds its logits that many queries at a time, each chunk
under `jax.checkpoint`, so the backward pass holds one chunk's `[Q, K]` arrays at a time. The output and gradients are
the same as without it. The launch uses chunks of 1024.

## Recall eval

Every eval also logs the loss on recall positions (`experiments/grug/recall_eval.py`, shared by every variant of the
comparison): positions whose next token occurred earlier in the same document but not among the last 32 tokens (the
L layers' window), and is not one of the 100 most frequent targets of the recall eval batches. Only a global layer can
see the earlier occurrence, so these positions measure what its sparse attention retrieves. It logs
`eval/recall/{loss,accuracy,position_fraction,other_loss,positions}`.

## Launch

`launch.py` builds one arm of the L/G sparse-attention comparison, picked by `--arm`: `routed-kv` (shared selection)
or `moba` (per-head selection). The dense baseline and the routed-partition arms launch from
`experiments/grug/routed_partitions/launch.py`, the NSA arm from `experiments/grug/nsa/launch.py`.

```bash
uv run python experiments/grug/routed_kv/launch.py --arm routed-kv --version dev --run
uv run python experiments/grug/routed_kv/launch.py --arm moba --version dev --run
```
