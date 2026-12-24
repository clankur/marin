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
summarizes. NoPE layers (below) apply no RoPE anywhere.

With `select_top_n * select_block` at least the sequence length and only the selection gate open, the output equals
dense causal attention.

## Layer layout

`layer_pattern` interleaves local and global layers, one letter per layer. `L` layers use RoPE and causal attention
over the last `sliding_window` keys. `G` layers use no positional encoding (NoPE) and NSA over the whole prefix, or
dense causal attention with `route_global=False`. Only NSA layers carry the branch K/V, compression maps and gates.
Without `layer_pattern`, every layer is a RoPE NSA layer.

## Parameters

At the launch config (`LGLGLG`, one KV head of 64, hidden 512), each NSA layer adds four `512 x 64` branch K/V
projections (131,072 parameters), compression maps (12,288) and gates (12,288): 466,944 over the three G layers. The
launch takes them back out of the MLP (width 1716 instead of 1792), so the model has as many parameters as the dense
MQA arm. `shared_kv_branches=True` drops the branch K/V projections.

## Cost

At the launch sizes (`compress_block=32`, `compress_stride=16`, `select_block=32`, `select_top_n=13`,
`select_local_blocks=2`, `window=32`), a query in a 4096-token sequence reads on average 126.6 compressed tokens,
381.0 keys of its selected blocks and 31.9 window keys: 539.4 reads, and 703 at the last position. With independent
branch K/V these come from separate caches; with shared K/V the window overlaps the local blocks, so fewer distinct
keys are read.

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

`launch.py` builds the NSA arm (`nsa`) of the L/G sparse-attention comparison. The dense baseline and the
routed-partition arms launch from `experiments/grug/routed_partitions/launch.py`, the routed-KV arm from
`experiments/grug/routed_kv/launch.py`.

```bash
uv run python experiments/grug/nsa/launch.py --version dev --run
```
