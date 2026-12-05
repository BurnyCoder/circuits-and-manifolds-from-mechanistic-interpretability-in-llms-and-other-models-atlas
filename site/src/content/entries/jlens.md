---
slug: jlens
title: The Jacobian lens and the global workspace (open model)
category: lens
collection: anthropic-tc
models: [Qwen3-1.7B]
fidelity: replicated
evidence: mixed
order: 500
summary: A lens that reads what each layer "is about to say" exposes unspoken intermediate steps in Claude, and swapping its coordinates swaps the concept. In Qwen3-1.7B the paper's coordinate swap works (5 of 8 swaps top-1 at the best of 6 layers, an audit re-analysis), while the J-lens's edge over the logit lens on 24 fresh prompts is small and not significant.
viz: jlens
data: jlens.json
locations:
  - { model: qwen3-1.7b, part: resid, layers: [8, 20], label: J-lens readouts of intermediate concepts; coordinate swaps tested }
  - { model: claude-sonnet-4.5, part: band, depth: [38, 92], label: verbalizable global workspace (J-space) band (Gurnee et al. 2026) }
tags: [logit lens, Jacobian lens, global workspace, latent reasoning]
related: [attribution-graphs, global-workspace-claude]
quote:
  text: These properties make it a practical window into a model's unspoken thinking.
  source: gurnee2026ws
  where: Abstract
citations:
  - id: gurnee2026ws
    title: Verbalizable Representations Form a Global Workspace in Language Models
    authors: Gurnee, Sofroniew, Pearce, Piotrowski, … Lindsey
    year: 2026
    venue: Transformer Circuits Thread (arXiv 2607.15495)
    url: https://transformer-circuits.pub/2026/workspace/index.html
  - id: jlens-code
    title: jacobian-lens (reference implementation, Apache-2.0)
    authors: Anthropic
    year: 2026
    url: https://github.com/anthropics/jacobian-lens
  - id: np-lenses
    title: Pre-fitted Jacobian lenses (Hugging Face neuronpedia/jacobian-lens)
    authors: Neuronpedia
    year: 2026
    url: https://huggingface.co/neuronpedia/jacobian-lens
  - id: nostalgebraist2020
    title: "interpreting GPT: the logit lens"
    authors: nostalgebraist
    year: 2020
    venue: LessWrong
    url: https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
replications:
  - who: This atlas
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/jlens.py
    model: Qwen3-1.7B + Neuronpedia's pre-fitted lens
    outcome: ours
    note: Slice grids vs the logit lens, intermediate-token ranks, and coordinate swaps with a random-direction control.
  - who: Viswanath, "Models are blind outside the J-space. NLAs aren't."
    url: https://www.lesswrong.com/posts/LhDJdccLszLEAqgZ9/models-are-blind-outside-the-j-space-nlas-aren-t
    model: Llama-3.3-70B
    outcome: partial
    note: The J-space part of concept vectors holds ~6.1% of their energy (paper 6–7%); in the best injection setting, found after a sweep over ranks, injections outside J-space were not verbalized (an earlier rank-200 run went the other way).
  - who: avalur/JLens
    url: https://github.com/avalur/JLens
    model: Qwen2.5-1.5B/7B, Gemma-2-2B/9B
    outcome: partial
    note: Early detection and the France → China broadcast reproduce; ablation selectivity does not reproduce up to 9B.
  - who: Bandularatne, failed GPT-2 replication
    url: https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk/j-lens-a-failed-replication-on-gpt-2
    model: GPT-2 small / medium
    outcome: failed
    note: The J-lens loses to the logit lens at nearly every layer (0/11 on GPT-2 small; 1/23 on medium, a near-tie at layer 0), and the gap widens from small to medium; a commenter suggests weight tying.
---

## In plain words

The "logit lens" asks every layer: if the model had to answer right now, what would it say? Anthropic's Jacobian lens
does this more faithfully by accounting for how later layers transform each layer's state. Applied to Claude it reveals
a middle "workspace" where the model holds concepts it never writes down (for "(4+17)·2+7" it holds 21, then 42, before
saying 49) and editing those concepts changes the answer. We use a lens fitted for the open Qwen3-1.7B.

## How it works (technical)

$J_\ell = \mathbb{E}\big[\partial h_{\text{final}, t'} / \partial h_{\ell, t}\big]$, averaged over prompts and positions; the
lens reads $\text{softmax}(W_U\, \text{norm}(J_\ell h_\ell))$ (the logit lens is $J_\ell = I$). In Claude Sonnet 4.5 the readable
band spans roughly 38–92% of depth with concepts "on the order of tens" at a time (decompositions use k = 25); swapping
the J-lens coordinates of two concepts (e.g. France → China) changes capital, language and continent answers together
(76/192 top-1 over 12 swap pairs × 16 functions in 4 argument categories; 101/192 at double strength). A separate "think of a {category}" swap succeeds in the top 5 for 59% of trials with the J-space component of
the concept vector vs 5% with the rest.

**What we measured** (Qwen3-1.7B, pre-fitted lens over {{n_layers_lens}} layers):

- For {{n_inter}} unspoken intermediates (Texas for Dallas; France for Paris and for the Eiffel Tower) the best rank at the last position has median
  {{inter_median_rank_j}} with the J-lens vs {{inter_median_rank_logit}} with the logit lens; {{inter_top10_j}} vs
  {{inter_top10_logit}} reach the top 10. This row is post-hoc: the arithmetic prompt (21, 42) was removed after its
  ranks, which favoured the logit lens, had been seen.
- **Confirmatory test** (pre-stated before running, 24 fresh two-hop prompts with one-token intermediates): the J-lens
  ranks the intermediate better on {{confirm_wins_j|int}} prompts, the logit lens on {{confirm_wins_logit|int}}, and
  they tie on the rest; two-sided sign test p = {{confirm_sign_p}}, above the pre-stated 0.05, so the verdict is
  partial. Median best rank {{confirm_median_rank_j}} vs {{confirm_median_rank_logit}}; top 10 for
  {{confirm_top10_j|int}} vs {{confirm_top10_logit|int}} of {{confirm_n|int}}. See tab 4 of the visualization.
- Swapping the J-lens coordinates of two countries at the country token (layer {{swap_layer}}) with our simple
  projection exchange puts the other country's answer in the top 5 for {{swap_top5|pct}} of {{swap_n}} prompts, vs
  {{swap_random|pct}} for a random direction. Layer {{swap_layer}} is the best of the 6 swap layers (the code has
  picked the best layer since its first commit). Only this layer reaches the partial bar, with 2/8 vs 0/8 and
  overlapping Wilson CIs; the other five layers fall short (per-layer values are in the entry's data file, field
  `swap`). The same holds for the NNLS variant. The paper's own coordinate swap (pseudoinverse coordinates c = V⁺h,
  audit re-analysis) makes the other country's answer the top prediction for {{pinv_top1|pct}} of prompts at α = 1
  ({{pinv2_top1|pct}} at α = 2; random vector {{pinv_random_top1|pct}}). This is not comparable with the paper's
  76/192 (40%) top-1, which measures generalisation across functions (16 function templates × 12 swap pairs) in
  Claude; ours is 8 single-template country prompts at the best of 6 layers. Ours also edits one position (the last
  country token) at one layer, while the paper clamps the swapped vector at every token position across a band of
  intermediate layers (third independent audit, 2026-12-05).
- Layer indexing (fixed by the independent audit, 2026-11-29): the lens matrix for layer ℓ is fitted on the output of
  block ℓ; an earlier version applied it one block early. The fix improved the swaps (projection swap 1/8 → 2/8 top-5,
  NNLS swap 1/8 → 2/8) but shrank the J-lens's rank advantage: the intermediates' median best rank went from 4 vs 9
  to {{inter_median_rank_j}} vs {{inter_median_rank_logit}}, and the confirmatory test from J-lens better on 16 vs 6
  prompts (p = 0.0525) to {{confirm_wins_j|int}} vs {{confirm_wins_logit|int}} (p = {{confirm_sign_p}}).

## Limitations

- Small model, few prompts (8 swap prompts, so wide intervals), single-token concepts only.
- The lens was fitted by Neuronpedia on WikiText; we did not refit it. The paper's selectivity, occupancy and auditing
  results are not tested here.
