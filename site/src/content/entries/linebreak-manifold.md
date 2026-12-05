---
slug: linebreak-manifold
title: The character-counting manifold (line breaking)
category: manifold
collection: anthropic-tc
models: [Qwen3-1.7B, GPT-2 small]
fidelity: replicated
evidence: mixed
order: 120
summary: Claude tracks how many characters it has written on a twisting, rippled curve to know when to break a line. In Qwen3-1.7B (and GPT-2) the count is decodable (whether above our pre-stated 0.7 bar is inconclusive on fresh data), but our per-count means are far less compact than Claude's or the open T-Tech replication's, for reasons not tested (mixed line widths alone do not explain it, since Anthropic's own data mixed widths too).
viz: linebreak
data: linebreak-manifold.json
locations:
  - { model: qwen3-1.7b, part: resid, layers: [1, 12], label: character count since the last newline (probe + curved manifold) }
  - { model: claude-3.5-haiku, part: band, depth: [0, 15], label: count manifold built by early attention heads; boundary heads rotate it (Gurnee et al.) }
tags: [counting, manifolds, ringing, place cells, QK rotation]
related: [othello-gpt, calendar-circles, sae-manifolds]
quote:
  text: "[C]haracter counts are represented on low-dimensional curved manifolds"
  source: gurnee2025
  where: Abstract of the arXiv version (2601.04480)
citations:
  - id: gurnee2025
    title: "When Models Manipulate Manifolds: The Geometry of a Counting Task"
    authors: Gurnee, Ameisen, Kauvar, Tarng, Pearce, Olah, Batson
    year: 2025
    venue: Transformer Circuits Thread (arXiv 2601.04480)
    url: https://transformer-circuits.pub/2025/linebreaks/index.html
  - id: sinii2026
    title: Chasing the Counting Manifold in Open LLMs
    authors: Sinii, Balagansky (T-Tech)
    year: 2026
    url: https://t-tech-manifolds.hf.space/
  - id: ttech-code
    title: counting_manifolds (code, Apache-2.0)
    authors: corl-team
    year: 2026
    url: https://github.com/corl-team/counting_manifolds
replications:
  - who: This atlas
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/linebreak_manifold.py
    model: Qwen3-1.7B (GPT-2 small control)
    outcome: ours
    note: Probes by layer with a shuffled-label control, per-count mean geometry, cosine ringing, and newline-prediction AUC.
  - who: Sinii & Balagansky (T-Tech), "Chasing the Counting Manifold in Open LLMs"
    url: https://t-tech-manifolds.hf.space/
    model: probes on 7 models (Llama-3.1-8B, Gemma-2-9B, Qwen3-8B, Pythia-160M/410M, Gemma-3-4B, GPT-2); newline accuracy also scored for Qwen3 models from 0.6B up and for the GPT-2, Pythia and Gemma families
    outcome: partial
    note: Linear decodability (R² up to 0.87; GPT-2 only 0.36), compactness (PC1–6 hold 96.6–98.7% in the stronger models, 81.7% for GPT-2) and a helix with period ≈ 155 replicate (the source gives the period in tokens, T = 154.7, while its index counts characters since the last newline, so the unit is ambiguous), all at a fixed 150-character width; Anthropic's very-early-layer peak does not; no ablations or QK-twisting analysis.
  - who: statescope, counting pathway in a hybrid model
    url: https://github.com/mconcat/statescope
    model: Qwen3.5-0.8B (GatedDeltaNet hybrid)
    outcome: partial
    note: Finds a causal counting pathway through a recurrent head; does not claim the manifold geometry.
---

## In plain words

When text is hard-wrapped at, say, 80 characters, a model predicting the next token must notice when the line is
almost full and emit a newline. Anthropic found that Claude 3.5 Haiku keeps a running **character count**, not on a
straight number line, but on a curve that twists through about six dimensions, with sparse "place-cell"-like features
tiling it. Special attention heads then rotate this curve so it lines up with the line width and the model can see
how much room is left. Claude is closed, so here we look for the same counting manifold in open models.

## How it works (technical)

Gurnee et al. average Haiku's layer-2 residual stream for each count (1–150): the top 6 principal components hold 95% of
the variance, the curve is helix-like, and the cosine-similarity matrix of the means "rings" (a diagonal band plus
echoes), the signature of a rippled curve that trades dimension for distinguishability. A linear probe after layer 1
reaches $R^2$ = 0.985.

**What we measured** (Qwen3-1.7B, {{q_tokens}} tokens of WikiText wrapped at 40–150 characters):

- A ridge probe reads the count from the residual stream with held-out $R^2$ = {{q_best_r2}} at layer {{q_best_layer}}
  (shuffled labels: {{q_best_r2_shuffled}}); the best value within layers 0–2 is {{q_early_r2}}. GPT-2 small peaks at
  {{g_best_r2}}. "Best" means best of the probed layers: 0, 1, 2, 3 and then every third layer (6, 9, …, 27), so
  layers 4, 5, 7 and 8 around the best layer were not probed. A coarser grid can only underestimate the best $R^2$,
  which makes the early/best ratios optimistic. For GPT-2 (0, 1, 2, 3, 6, 9, 12) the probed set includes
  `hidden_states[12]`, which comes after the final LayerNorm (GPT-2 is a control only).
- The per-count mean activations at layer {{q_best_layer}} put {{q_var6|pct}} of their variance in 6 principal components
  ({{q_var3|pct}} in 3), and the PC1–PC2 angle turns {{q_deg_per_char}}° per character.
- Qwen3-1.7B predicts real line breaks well: the AUC of its newline probability is {{q_auc}} (GPT-2 small {{g_auc}}).
- Confirmatory re-test (pre-stated 2026-11-28) on fresh documents, with the layer chosen on validation documents and
  95% CIs from resampling test documents: $R^2$ = {{qf_r2}} ({{qf_r2_lo}}–{{qf_r2_hi}}) at layer {{qf_layer}}, so the
  0.7 bar is inside the interval (inconclusive). The best early layer ({{qf_early_layer}}) reaches {{qf_ratio}} of that
  ({{qf_ratio_lo}}–{{qf_ratio_hi}}) against a 0.9 bar (inconclusive). GPT-2 small reaches {{gf_r2}}
  ({{gf_r2_lo}}–{{gf_r2_hi}}), about as readable as in Qwen3. T-Tech found GPT-2 much weaker (best R² 0.36); the
  difference may come from our ridge with α selection, mixed line widths or WikiText (not tested).

## Limitations

- Correlational only: we do not ablate or patch the count subspace, and we do not test the boundary-head "QK
  twisting" (no open replication of that part exists yet).
- WikiText paragraphs wrapped with Python's `textwrap` at mixed widths (40–150), not the paper's data; counts above
  ~120 are rarer. With mixed widths, the mean at count c only includes lines from documents at least c wide, so
  line-width information mixes into the per-count means. Width mixing alone does not explain why our curve is far
  less compact, though: Gurnee et al.'s data also used mixed widths (newlines every k characters, k = 15…150, §1.1)
  and still put 95% of the variance in 6 PCs (§2.2, Fig. 6). Only T-Tech's open-model results (≥ 96.6% in 6 PCs) used
  a fixed width (150 characters). The compactness fail may still come from another part of our pipeline (untested).
- Our period estimate (~186 characters from a phase-slope fit) differs from T-Tech's 155, but T-Tech's own Qwen3-8B
  numbers disagree in the same way: their phase fit gives T = 154.2, while their mean turn of 1.90° per step implies
  360/1.90 ≈ 189, close to our 1.93°/character. The cause of the gap is untested. (T-Tech give the period in tokens, T = 154.7,
  while their index counts characters since the last newline, so the unit of their period is ambiguous.)
- Probes see a subsample of tokens; the manifold uses per-count means over all tokens.
