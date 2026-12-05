---
slug: sae-manifolds
title: Can SAEs capture neural geometry?
category: feature
collection: goodfire-geometry
models: [TopK SAEs on synthetic manifolds (trained here)]
fidelity: recomputed
evidence: correlational
order: 610
summary: Goodfire report that sparse autoencoders capture curved concepts only when the sparsity matches the data, and otherwise shatter or dilute them. Our synthetic rerun, with 6 seeds per k, finds a modest but reproducible capture optimum at k = 6 and dilution at large k; our simplified regime label finds no shattering at small k, which does not test the paper's shattering claim.
viz: sae-manifolds
data: sae-manifolds.json
tags: [SAE, manifolds, shattering, dilution, synthetic benchmark]
related: [calendar-circles, block-sparse-featurizers, toy-superposition]
quote:
  text: When we train SAEs on actual neural network representations, we observe dilution.
  source: bhalla-blog
  where: Section "Three ways SAE features can represent manifolds" of the blog post
citations:
  - id: bhalla2026
    title: Do Sparse Autoencoders Capture Concept Manifolds?
    authors: Bhalla, Fel, Rager, Feucht, Haklay, Wurgaft, et al. (Goodfire)
    year: 2026
    venue: arXiv (CC BY 4.0)
    url: https://arxiv.org/abs/2604.28119
  - id: bhalla-blog
    title: Can SAEs Capture Neural Geometry? (Neural Geometry series)
    authors: Goodfire
    year: 2026
    url: https://www.goodfire.com/research/can-saes-capture-neural-geometry
  - id: sae-manifold-code
    title: sae-manifold (code, MIT)
    authors: Goodfire
    year: 2026
    url: https://github.com/goodfire-ai/sae-manifold
replications:
  - who: This atlas
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/sae_manifolds.py
    model: TopK SAEs on 48 synthetic manifold instances (8 types × 6 variants)
    outcome: ours
    note: Re-implemented synthetic benchmark (the official repo has no generator); simplified regime classification stated in the text. A confirmatory 6-seed sweep with held-out seeds tests the sparsity optimum.
---

## In plain words

Sparse autoencoders (SAEs) break a model's activations into many single directions ("features"). But many concepts are
curved: days of the week on a circle, colors on a cone. What does an SAE do with a circle? Goodfire built a clean test:
hide circles, spheres, tori and Möbius strips in a 128-dimensional space, mix several at once, train SAEs, and look. They
find three outcomes: **capture** (a manifold gets about as many atoms as its embedding dimension, e.g. 2 for a circle), **shattering** (many atoms,
each covering a little patch, like place cells), and **dilution** (many broad, overlapping atoms). Here we rebuild the
synthetic benchmark.

## How it works (technical)

Each manifold instance is centered, scaled to unit RMS and embedded by a random orthonormal map into $d = 128$; each
sample sums $L_0 = 4$ random manifolds at random points; a TopK SAE (512 unit-norm atoms) is trained for a sweep of $k$.
Following the paper's appendix, everything is measured on the superposed inputs, on the rows where a manifold is
present:
- **Restricted $R^2$** (the paper's capture score): can $k_i$ decoder atoms rebuild that manifold's contribution?
- **Support size** (atoms firing on ≥ 10% of its rows).
- **Receptive-field spread** (how far apart the points an atom fires on are, relative to the manifold).

**What we measured** ({{n_instances}} manifold instances, {{steps}} training steps per SAE):

- Mean restricted $R^2$ peaks at k = {{k_best_r2}} ({{r2_best}}). It is {{r2_min_k}} at the smallest k and {{r2_max_k}} at
  k = {{k_max}}. At most {{capture_max|pct}} of manifolds get the "capture" label.
- Shattering goes from {{shatter_at_min_k|pct}} at the smallest k to {{shatter_at_max_k|pct}} at k = {{k_max}}. Dilution goes
  from {{dilution_at_min_k|pct}} to {{dilution_at_max_k|pct}}.
- Both rows above are post-hoc (one seed per k, metric chosen after a full run). The confirmatory test (pre-stated
  2026-11-28) trains {{n_seeds}} fresh SAEs per k, picks the best k on half of them (k* = {{k_star_sel}}) and checks it on
  the other half: there, $R^2$(k*) beats the better of the two ends by {{peak_delta}} (95% CI {{peak_delta_lo}} to
  {{peak_delta_hi}} over seeds and instances). Held-out mean $R^2$ by k: {{r2_held_by_k}}. The sweet spot is real but
  shallow. On the same seeds, dilution rises by {{dil_rise_held|pct}} from the smallest to the largest k, while
  shattering never appears (drop {{shat_drop_held|pct}}), so the shattering → capture → dilution sequence is only
  two-thirds reproduced.

## Limitations

- Our regime rule (support size and spread) is a simplification of the paper's Ising-coupling cohesion analysis
  (App. G, Definition 6: shattering means many atoms with negative cohesion; dilution means near-zero cohesion). The
  same rule labels 100% of instances "capture" at k = 3, where restricted $R^2$ is lowest, so "no shattering at small k"
  is a property of our label, not a demonstrated property of the SAE. It counts a manifold as shattered only if more
  than k_i + 2 atoms each fire on ≥ 10% of its rows, so fine tiling by many atoms that each cover less reads as capture,
  and a locality rule (spread < 0.5) cannot detect negative-cohesion or cross-manifold shattering (Fig. 4B: at low k,
  atoms are "broadly shared").
- Smaller training budget than the paper (App. E): 3,000 steps of 1,024 samples vs 10 epochs over 2 M samples
  (≈ 19.5k steps), squared-error loss vs the paper's ℓ1 reconstruction error plus a dead-neuron reanimation term, k = 16 omitted from the paper's grid
  (k ∈ {3, 4, 6, 8, 10, 14, 16, 20, 25}; 4 is the data's $L_0$, not a fixed setting), and 24,000 evaluation samples vs
  1 M. Under-training and dead atoms are an alternative explanation for the missing shattering and the lower absolute
  $R^2$.
- Atom selection for the restricted $R^2$ follows the paper's App. E wording: each chosen atom's projection is removed
  one at a time from uncentred data. Goodfire's released code
  ([`subspace_capture.find_support_greedy`](https://github.com/goodfire-ai/sae-manifold)) instead centres the data and
  projects off the span of all chosen atoms. For non-orthogonal atoms the two can pick different atoms; this is
  unlikely to change the verdict.
- The confirmatory bootstrap resamples seeds and instances as crossed factors (the same 48 instances in every seed;
  a pigeonhole bootstrap, [Owen 2007](https://doi.org/10.1214/07-AOAS122)), not "seeds, then instances within seeds" as the pre-registration worded it.
- One SAE type (TopK). The paper's LLM experiments (Llama-3.1-8B, five SAE families) are not
  reproduced; see the calendar-circles entry for how GPT-2's SAE latents tile the day circle.
