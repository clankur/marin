# grug-routed-kv

A copy of [`base`](../base/) whose attention routes each query to a few blocks of the KV sequence, the way an MoE
router sends a token to a few experts. The goal is attention whose KV read per query is a fixed budget instead of the
whole context.

## Mechanism

The key sequence is cut into blocks of `kv_block_size` tokens. For a query, a block's router score is `q · mean(k)`
over the block's keys, which is the block's mean attention logit. The query attends to its own block plus the
`kv_top_k - 1` highest-scoring earlier blocks, and the softmax runs over those keys only. The query heads of a GQA
group sum their scores and share one selection, so a group reads one set of KV blocks.

- The router has no parameters and no auxiliary loss. The top-k choice carries no gradient, but q and k learn from
  the language-modeling loss through the attention over the selected blocks, and the router scores with that same q
  and k.
- Routing is hard from step 0, so training and evaluation see the same attention.
- Scores use the RoPE'd q and k, so relative position is part of the score.
- A query's own block is always selected. Its mean key includes keys after the query, and keeping it out of the
  ranking keeps that future information out of the choice of the other blocks.
- Blocks with no key the base mask allows (future blocks, other packed documents) are never selected.
- With `kv_top_k * kv_block_size` at least the sequence length, the result equals dense causal attention.

The launch default, blocks of 128 with `kv_top_k=4` at 4096 tokens, reads at most 512 keys per query.

## Cost

`routed_kv_attention` materializes the full `[Q, K]` logits and masks them, so it costs as much as dense reference
attention in both FLOPs and memory. The sparsity is only in the math. Saving compute and KV reads needs a block-sparse
kernel that takes the per-query block indices. Splash attention's masks are static, so it does not apply as is. The
default block size of 128 matches Splash's block size so that such a kernel can tile the same way.

## Prior attempt

This replaces an earlier line of experiments in seqax that routed individual keys to learned partitions with a
sigmoid query gate and a softmax key router. Those runs never beat dense ALiBi attention. The router was trained only
by an auxiliary recall loss that collapse minimizes, the routing masks were off during training and on at eval, the
masked probabilities were not renormalized, and centroid routing could not use RoPE. The design above removes each of
these: no auxiliary loss, the same hard routing in training and evaluation, a softmax over the selected keys, and
pairwise scores that work with RoPE.

## Launch

```bash
uv run python experiments/grug/routed_kv/launch.py --version dev --run
```
