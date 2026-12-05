# Experiment: Belief-state fractal (trained here)

Code [`src/atlas/entries/belief_fractal.py`](../../../src/atlas/entries/belief_fractal.py) (the docstring gives the full method) · site
data `site/public/data/belief-fractal.json` · page `#/entry/belief-fractal` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

Does a small transformer trained on the Mess3 hidden Markov process linearly represent the Bayes-optimal belief state (a fractal on the simplex) in its final residual stream (Shai et al. 2024, [arXiv 2405.15943](https://arxiv.org/abs/2405.15943))?

## Setup

4-layer transformer (d = 64, 1 head, LayerNorm) trained for 30,000 steps on Mess3 (x = 0.05, α = 0.85) sequences of 10 tokens. Linear least-squares readout of beliefs from the final residual stream on held-out sequences across checkpoints, compared with the identical initial weights (random-init control); model loss vs the exact Bayes-optimal loss on the same held-out sequences.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Belief states are linearly decodable from the final residual stream | Mess3: linear regression recovers the belief fractal (Fig. 5C; MSE ≈ 4e-4 before the final LayerNorm, Fig. S1) | held-out R² 0.975 (MSE 3.99e-03) after 30000 steps vs 0.932 at initialization | R² ≥ 0.9 and ≥ 0.3 above the random-init control (≥ 0.2 above = partial) | ❌ fail · ⚠ criterion unattainable: with the untrained control at R² 0.932, a pass needed R² ≥ 1.23 and a partial ≥ 1.13, above the maximum of 1 (second audit). The current token alone determines most of the belief, so the untrained network already decodes it well; the fail shows the test was insensitive, not that beliefs are absent |
| The model approaches the optimal predictor | validation loss, normalized to the optimum, falls as the regression MSE falls (Fig. S2); the paper states no final excess loss | final loss 0.8034 nats vs optimal 0.8032 and uniform 1.0986 | excess loss < 10% of the uniform-to-optimal gap | ✅ pass |
<!-- /table:replication -->

## Interpretation

The model reaches the Bayes-optimal loss (10-token context) almost exactly, and a linear readout of its residual stream recovers the beliefs with high held-out R² (fractal readout on the site). The pre-stated criterion still fails because the random-init control is already strong. In Mess3 each token is highly informative about the hidden state, so the last token's embedding, present in any residual stream, linearly predicts most of the belief. With the untrained control at R² 0.932 (`rand_r2`), the criterion was unattainable: a pass needed R² ≥ 1.23 (0.3 above the control) and a partial ≥ 1.13 (0.2 above), both above the maximum R² of 1. The fail shows an insensitive test, not absent beliefs. Post hoc, training cuts the readout MSE about 2.7× relative to initialization (0.0109 → 0.0040), which is the more discriminating comparison; the paper's MSE is about 10× smaller (≈ 4e-4, Fig. S1), consistent with our shorter training and a different estimand (sampled, probability-weighted sequences vs the paper's all input sequences).

## Limitations

- The pre-stated control turned out too easy for this process; a harder process (e.g. RRXOR) or an MSE-ratio criterion would discriminate better.
- One seed.

## Deviations from the paper

Documented after the methods review (m9). The Mess3 transition matrices match Shai et al. App. A.3 (entries 0.765,
0.0675, 0.0425, 0.00375). Three training choices differ:

| Setting | Shai et al. 2024 (App. A) | Here | Why |
|---|---|---|---|
| Attention head size | d_head = 8 | d_head = 64 (1 head, d_model = 64) | set explicitly in `belief_fractal.py` (`n_heads=1, d_head=64`, so d_head = d_model), not a TransformerLens default; Mess3 needs no attention capacity beyond the last few tokens |
| Optimiser | SGD, learning rate 0.01 | Adam, learning rate 1e-3, 30,000 steps | Adam converges faster at this scale. The model reaches the Bayes-optimal loss (row 2), so optimisation did not limit the result. |
| Batch size | 64 (App. A.6) | 512 sequences per step | the model reaches the Bayes-optimal loss (row 2), so the batch size did not limit the result |

None of these deviations was chosen after seeing results. Each could change *how* the belief geometry is laid out in the
residual stream, but not whether the optimal predictor's information is present.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `steps` | 30000 |
| `final_r2` | 0.975239 |
| `final_mse` | 0.003993 |
| `rand_r2` | 0.932394 |
| `rand_mse` | 0.010903 |
| `all_layers_r2` | 0.987856 |
| `final_loss` | 0.803387 |
| `optimal_loss` | 0.803162 |
| `uniform_loss` | 1.098612 |
<!-- /table:summary -->
