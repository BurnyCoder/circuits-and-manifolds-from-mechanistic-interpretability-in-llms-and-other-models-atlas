---
slug: belief-fractal
title: Belief-state fractals in the residual stream
category: manifold
collection: other
models: [4-layer transformer (trained here)]
fidelity: recomputed
evidence: correlational
order: 130
summary: A transformer trained on a simple hidden Markov process lets a linear readout recover the Bayes-optimal beliefs (a fractal in a triangle), though our pre-stated control test failed because an untrained network already decodes most of them.
viz: belief-fractal
data: belief-fractal.json
locations:
  - { model: mess3-4l, part: resid, layer: 3, label: belief-state simplex (fractal) is linearly embedded in the final residual stream }
tags: [computational mechanics, belief states, world models, fractals]
related: [othello-gpt, toy-superposition]
citations:
  - id: shai2024
    title: Transformers Represent Belief State Geometry in their Residual Stream
    authors: Shai, Marzen, Teixeira, Gietelink Oldenziel, Riechers
    year: 2024
    venue: NeurIPS 2024
    url: https://arxiv.org/abs/2405.15943
replications:
  - who: This atlas
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/belief_fractal.py
    model: 4-layer transformer trained on Mess3
    outcome: ours
    note: Trained from scratch; linear readout of exact Bayesian beliefs across training, with a random-init control and the optimal-loss bound.
---

## In plain words

Imagine a machine with three hidden moods that emits letters A, B, C, each mood favouring one letter. You only see the
letters. The best possible guess about the hidden mood after a sequence is a set of probabilities: a point inside a
triangle (one corner per mood). As you consider all possible letter histories, these "belief" points form a beautiful
**fractal**. Shai et al. trained a transformer only to predict the next letter and found the same fractal, linearly, in
its activations: the network computes the Bayes-optimal belief even though nobody asked it to.

## How it works (technical)

Mess3 has labelled transition matrices $T^{(t)}_{ij} = P(\text{emit } t, \text{next state } j \mid \text{state } i)$;
an observer updates beliefs as $\eta \leftarrow \eta T^{(t)} / (\eta T^{(t)} \mathbf{1})$. Because the next-token
distribution depends on the history only through $\eta$, an optimal predictor must carry $\eta$; the paper shows an affine
map from the final residual stream recovers it (their Fig. 5C, arXiv v3; regression MSE ≈ 4e-4 before the final
LayerNorm, Fig. S1) and that for other processes the belief geometry can be spread across layers. The paper's controls are
training checkpoints and shuffled beliefs (Fig. 6); it has no explicit random-init control.

**What we measured** ({{steps}} training steps):

- A linear map from the final residual stream predicts the true belief with held-out $R^2$ = {{final_r2}} (MSE
  {{final_mse}}); the same readout on the untrained network gives {{rand_r2}}. Concatenating all layers gives
  {{all_layers_r2}}.
- The model's loss is {{final_loss}} nats against the Bayes-optimal {{optimal_loss}} (10-token context) and a
  uniform-guess {{uniform_loss}}.
- Why the pre-stated test fails: with α = 0.85 the current token alone determines most of the belief, so any network
  that preserves token identity already decodes it well (untrained {{rand_r2}}). Once the untrained control reached
  that value, the criterion (≥ 0.3 above the untrained network) was unattainable: a pass needed $R^2$ ≥ 1.23 and a
  partial (≥ 0.2 above) ≥ 1.13, both above the maximum $R^2$ of 1. The fail therefore says the test was insensitive,
  not that beliefs are absent.
  Training cuts the readout MSE from {{rand_mse}} to {{final_mse}}; our MSE is still about 10× the paper's, which fits our
  shorter training (Adam, 30k × 512 sequences vs SGD for 10⁶ epochs) and a different estimand (sampled, probability-
  weighted sequences vs all input sequences).

## Limitations

- One small process (Mess3) and one architecture; the paper's more striking result (beliefs spread across layers for
  RRXOR) is not reproduced here.
- A linear readout shows the information is present and linearly accessible, not that the model uses it (correlational).
