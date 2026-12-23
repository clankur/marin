# grug-nsa

A copy of [`base`](../base/) whose attention is Native Sparse Attention, NSA
([Yuan et al., 2025](https://arxiv.org/abs/2502.11089)). Each query reads a fixed budget of keys, and the block
selection is scored by a learned compression branch that the language-modeling loss trains directly.

## Mechanism

Each attention layer has three branches. Every query head mixes them with its own sigmoid gates,
`o = g_cmp * Attn_cmp + g_slc * Attn_slc + g_win * Attn_win`, where the gates are a linear layer on the block input.

- **Compression (cmp).** Keys and values are cut into blocks of `compress_block` tokens at stride
  `compress_stride`. Each block becomes one compressed key and one compressed value: a learned per-position,
  per-channel weighted sum over the block, then a per-head linear layer. The per-position weights are the
  intra-block position encoding. The map starts as mean pooling with an identity projection, so compressed keys start
  as block-mean keys. A query reads a compressed token only if it may read every key of its block, so a block that
  ends after the query never leaks future keys. A query with no complete block yet gets zero from this branch.
- **Selection (slc).** The sequence is cut into blocks of `select_block` tokens. A block's importance is the
  compression branch's attention probability summed over the compressed tokens that overlap it, weighted by the
  number of keys they share. The query heads of a GQA group sum their importances and share one selection. Each query
  attends to `select_top_n` blocks: the initial block, its `select_local_blocks` most recent blocks (its own included),
  and the top-scoring rest. The top-n choice has no gradient. The compression branch learns from the loss through
  its own output, and the selection is ranked with what it learned.
- **Window (win).** Causal attention over the last `window` keys.

By default each branch has its own K and V projections, as in the paper, to keep the branches from sharing shortcuts.
`shared_kv_branches=True` uses one K and V projection for all three.

RoPE is applied to q and to the selection and window keys. Compression reads the keys before RoPE; each compressed key
then gets RoPE at its block's last position, so its score sees the distance from the query back to the newest key it
summarizes.

With `select_top_n * select_block` at least the sequence length and only the selection gate open, the output equals
dense causal attention.

## Parameters

At the 130M launch config (8 KV heads of 64, 6 layers), independent branch K/V add four `512 x 512` projections per
layer: about 1.05M per layer and 6.96M in total, 4.7% of all parameters and 40% of the non-embedding ones. The
compression maps and gates add 0.11M per layer (0.66M total), which is all `shared_kv_branches=True` adds.

## Cost

At the launch sizes (`compress_block=32`, `compress_stride=16`, `select_block=64`, `select_top_n=16`, `window=512`),
the last query of a 4096-token sequence reads 255 compressed tokens, 16 selected blocks of 64 (1024 keys, including
the initial block and 2 local blocks), and 512 window keys: 1791 key reads of up to 4096. The window overlaps the
local blocks, so fewer distinct raw keys are read.

The selection and window branches materialize the full `[Q, K]` logits and mask them, so the layer costs more than
dense reference attention in FLOPs and memory, not less. The sparsity is only in the math. A real speedup needs
NSA's kernel: compressed attention, then a block-sparse kernel that loads each GQA group's selected blocks once.

## Departures from the paper

- The compression map is linear (position-wise channel weights, then a linear layer), not an MLP.
- The paper does not say whether compressed keys get RoPE. Here they get it at their block's last position.
- Selection importance weights each overlapping compression block by the number of shared keys. This is meant to
  match the paper's double sum over `l'/d` and `l/d` offsets, which counts each overlap once per stride of shared keys.
- The initial block is the sequence's first block, not each packed document's.
- The gate is a linear layer plus sigmoid, not an MLP.

## Launch

```bash
uv run python experiments/grug/nsa/launch.py --version dev --run
```
