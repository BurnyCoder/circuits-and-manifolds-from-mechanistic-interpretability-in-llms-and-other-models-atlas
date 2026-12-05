# Experiment: The Jacobian lens / global workspace (open model)

Code [`src/atlas/entries/jlens.py`](../../../src/atlas/entries/jlens.py) (the docstring gives the full method) · site
data `site/public/data/jlens.json` · page `#/entry/jlens` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

Does the Jacobian lens surface unspoken intermediate steps better than the logit lens, and does swapping J-space coordinates swap concepts, in an open 1.7B model (Gurnee et al. 2026, [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html))?

## Setup

Qwen3-1.7B with Neuronpedia's pre-fitted J-lens. Slice grids for J-lens vs logit lens; best rank of the intermediate token (Texas, France) at the last position. Concept swaps at the country token in middle layers: the pre-stated projection swap, an NNLS coefficient swap (amendment; not the paper's procedure), and, as an audit re-analysis, the paper's pseudoinverse coordinate swap, each vs a random control. Each swap edits one position (the last country token) at one layer, while the paper clamps the swapped vector at every token position across a band of intermediate layers (deviation disclosed by the third audit, 2026-12-05). The lens for layer ℓ is applied to the output of block ℓ (`hidden_states[ℓ + 1]`), as it was fitted; an earlier version applied it one block early (fixed and rerun by the independent audit, 2026-11-29).

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| The J-lens surfaces unspoken intermediate steps better than the logit lens | J-lens more reliable than the logit lens, especially in early layers (the tuned lens is less useful than either); intermediates (21, 42) become readable in middle layers (Claude) | best rank of the intermediate token at the last position: median 7 (J-lens) vs 9 (logit lens); top-10 for 3/3 vs 2/3 | J-lens median rank lower than the logit lens's and ≥ half of intermediates reach the top 10 | ✅ pass (post-hoc: arithmetic case removed from the metric after its ranks had been seen) · confirmatory re-test: 🟡 partial |
| Swapping J-lens coordinates swaps the concept | swaps (e.g. France → China) change capital/language/continent answers together: 76/192 top-1 over 12 swap pairs × 16 functions in 4 argument categories (Claude) | layer 9: target answer in top-5 for 25% [7, 59] of 8 prompts (random direction 0% [0, 32]; Wilson 95% CIs; best of 6 layers); all layers (swap / random): L9 25/0%, L11 12/0%, L13 0/0%, L15 12/0%, L17 0/0%, L19 12/0% | ≥ 50% and ≥ 30 points above the random-direction swap (≥ 20 points above = partial) | 🟡 partial · ⚠ partial only at the best of the 6 swap layers (chosen by outcome in the pre-stated code); the other layers miss the partial bar, and the swap and random Wilson CIs overlap (row text lists every layer) |
| Swapping J-space coefficients (NNLS variant; not the paper's gradient-pursuit decomposition) swaps the concept | category ("think of a {category}") swap with the J-space component: 59% top-5 vs 5% for the non-J component (Claude) | layer 9: target answer in top-5 for 25% [7, 59] of 8 prompts (random vector 0% [0, 32]; Wilson 95% CIs; best of 6 layers); all layers (swap / random): L9 25/0%, L11 12/0%, L13 12/0%, L15 12/0%, L17 0/0%, L19 0/0% | ≥ 50% and ≥ 30 points above the random-vector swap (≥ 20 points above = partial; amendment 2026-11-27, same thresholds) | 🟡 partial (post-hoc: paper-style swap added after the pre-stated swap failed) · ⚠ partial only at the best of the 6 swap layers (chosen by outcome); the other layers miss the partial bar, and the swap and random Wilson CIs overlap (row text lists every layer) |
| Confirmatory: on 24 fresh two-hop prompts the J-lens ranks the unspoken intermediate better than the logit lens | J-lens beats the logit lens at surfacing unspoken intermediates (Claude) | J-lens better on 13, logit lens better on 8, tied on 3 of 24 prompts (sign test p = 0.383); median best rank 7 vs 8; top-10 for 14 vs 15 | J-lens better on more prompts than the reverse and two-sided sign test p < 0.05 (pre-stated 2026-11-28 before running) | 🟡 partial |
| Audit: the paper's pseudoinverse coordinate swap swaps the concept | coordinate swap c = V⁺h, h' = h + α V(swap(c) − c): 76/192 top-1 at α = 1, 101/192 at α = 2 across 16 functions (Claude) | layer 9: target answer top-1 for 62% [31, 86] at α = 1 (random vector 0% [0, 32]), 75% [41, 93] at α = 2 (random 0% [0, 32]); 8 prompts, Wilson 95% CIs | top-1 ≥ 40% at α = 1 at the best swap layer and above the random control (pre-stated 2026-11-29, audit re-analysis) | ✅ pass (post-hoc: audit re-analysis (2026-11-29): paper-faithful variant written after the original results were seen) |
<!-- /table:replication -->

## Interpretation

Suggestive, not established. The original lens row is post-hoc: the arithmetic prompt was removed from the metric
after its ranks had been seen, and those ranks went against the J-lens (first-digit tokens of "21" and "42" at ranks
1360 and 1088 under the J-lens vs 16 and 42 under the logit lens; the review recomputed the row with them included and
it would still pass). To get past n = 3, a confirmatory test on 24 fresh two-hop prompts was pre-stated (commit
`8d1376e`) and run unchanged: the J-lens gives the intermediate a better best rank on more prompts than the logit lens,
but the sign test is far from the pre-stated p < 0.05 (`confirm_sign_p` ≈ 0.38 in the summary table), so the verdict
is partial. The
top-10 counts are nearly equal, so the advantage is in moving intermediates a few ranks up rather than surfacing ones
the logit lens misses.

**After the layer-indexing fix (independent audit, 2026-11-29).** The earlier results applied each lens matrix one block
too early. Rerun with the correct alignment:
- the J-lens's rank advantage shrinks: row 1 medians go from 4 vs 9 to 7 vs 9, and the confirmatory rank test is still
  partial with a smaller advantage (`confirm_wins_j` vs `confirm_wins_logit`, `confirm_sign_p`; before the fix 16 vs 6,
  p = 0.0525, per `git show f9ff0ec:results/jlens/replication.json`);
- the projection swap moves from fail to partial (`swap_top5` vs `swap_random`), as does the NNLS variant (post-hoc).
  Rows 2–3 report the best of 6 swap layers (a rule in the code since its first commit). Only layer 9 reaches the
  partial bar (2/8 vs 0/8, overlapping Wilson CIs); the other layers fall short (per-layer values:
  `site/public/data/jlens.json`, field `swap`);
- the paper's own pseudoinverse coordinate swap (audit row, post-hoc) makes the swapped country's answer the top
  prediction in most of the 8 prompts at the best swap layer (`pinv_top1`, `pinv2_top1`; random 0). This is not
  comparable with the paper's 76/192 (40%) top-1, which is generalisation across functions (16 function templates ×
  12 swap pairs) in Claude; ours is 8 single-template country prompts at the best of 6 layers.

So concept swaps do work in Qwen3-1.7B when done the paper's way. This agrees with the open replication avalur/JLens,
which reproduced the France → China broadcast; what avalur could not reproduce (up to and including 9B) is ablation
selectivity, which we do not test. An earlier version of this report said both swaps fail and that this matched
avalur; both statements were wrong.
Details: [methods review](../../reviews/methods-review.md), M11.

## Limitations

- Eight swap prompts are too few; the confirmatory rank test has 24 prompts and one layer range.
- Qwen3's digit-level tokenization makes multi-digit intermediates unrankable.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `n_layers_lens` | 27 |
| `inter_median_rank_j` | 7.0 |
| `inter_median_rank_logit` | 9.0 |
| `inter_top10_j` | 3 |
| `inter_top10_logit` | 2 |
| `n_inter` | 3 |
| `swap_layer` | 9 |
| `swap_top5` | 0.25 |
| `swap_random` | 0.0 |
| `swap_n` | 8 |
| `nnls_layer` | 9 |
| `nnls_top5` | 0.25 |
| `nnls_random` | 0.0 |
| `pinv_layer` | 9 |
| `pinv_top1` | 0.625 |
| `pinv_random_top1` | 0.0 |
| `pinv2_top1` | 0.75 |
| `pinv2_random_top1` | 0.0 |
| `confirm_n` | 24 |
| `confirm_wins_j` | 13 |
| `confirm_wins_logit` | 8 |
| `confirm_sign_p` | 0.38331 |
| `confirm_median_rank_j` | 7.0 |
| `confirm_median_rank_logit` | 8.0 |
| `confirm_top10_j` | 14 |
| `confirm_top10_logit` | 15 |
<!-- /table:summary -->
