# Experiment: SAE features and Golden Gate steering (GPT-2)

Code [`src/atlas/entries/sae_features.py`](../../../src/atlas/entries/sae_features.py) (the docstring gives the full method) · site
data `site/public/data/sae-features.json` · page `#/entry/sae-features` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

Can features of an open SAE steer generation toward their concept, as in Golden Gate Claude (Templeton et al. 2024, [Transformer Circuits](https://transformer-circuits.pub/2024/scaling-monosemanticity/))?

## Setup

GPT-2 small, `gpt2-small-res-jb` layer 8. Features chosen by Neuronpedia's explanation search over auto-interp labels (cached; activation-based fallback). Top WikiText activations (until the second independent audit, 2026-11-29, these came from only the first 1,024 tokens of one article, because TransformerLens's `to_tokens` truncates by default, so the stored contexts are mostly zero-activation ones; fixed in code with `truncate=False`; the stored contexts come from the audit's rerun with the full background) and logit effects; steering by adding α·W_dec[f] at all positions for α ∈ {0…80}, keyword-based topic adherence, norm-matched random direction as control.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Adding an SAE feature's direction steers generation toward its concept (a bridge feature; Golden Gate analogue) | clamping the Golden Gate Bridge feature makes Claude 3 Sonnet obsessed with the bridge (Templeton et al. 2024) | GPT-2 small layer 8, feature #17608: completions mentioning the bridge 0% [0, 7] → 77% [63, 87] at α = 40 (random direction 0% [0, 7]); 'Golden Gate' or 'San Francisco' named in 0% [0, 7] (n = 48 per cell from 3 prompts; Wilson 95% CIs assume independent completions, so they are too narrow) | ≥ 50% on-topic and ≥ 30 points above baseline and random (≥ 15 points above both = partial) | ✅ pass (post-hoc: feature-selection rule changed twice after smoke tests that showed steering outcomes) · ⚠ the on-topic count includes generic 'bridge' mentions; no completion names the Golden Gate or San Francisco |
| Feature steering generalizes across concepts | many features steer behaviour (feature steering section) | 3/5 concepts gain ≥ 30 points of on-topic completions at α = 40 (median lift 77 points; steered on-topic rates, Wilson 95% CIs that treat completions from 3 prompts as independent: Golden Gate Bridge 77% [63, 87], Python code 6% [2, 17], French 0% [0, 7], DNA 83% [70, 91], Harry Potter 77% [63, 87]) | ≥ 3 of 5 concepts gain ≥ 30 points (≥ 2 = partial) | ✅ pass (post-hoc: feature-selection rule changed twice after smoke tests that showed steering outcomes) |
<!-- /table:replication -->

## Interpretation

Exploratory; both rows are post-hoc. The feature-selection rule changed twice after smoke tests whose logs showed the
steering rates, and only the final rule (Neuronpedia explanation search) passes claim 2. The "Golden Gate" feature is a
generic bridge feature: its auto-interp label is about bridges in general, and the steered completions mention bridges
(the keyword list counts plain "bridge") but none names the Golden Gate or San Francisco (`gg_specific` in the summary
table). So the steering effect is real but it is bridge steering, not a Golden Gate Claude analogue. Three of five
concepts gain substantially at α = 40; the French and Python features do not make GPT-2 small write in those styles.
Their labels match the concepts, but for Python that is not evidence the feature represents our probe: feature #4418
("Python code patterns related to Django") is 0.0 on every token of the stored Python probe, and steering with it
lowers the on-topic rate (3/48 at α = 40 vs 5/48 unsteered). Details: [methods review](../../reviews/methods-review.md), M3.

## Limitations

- Keyword adherence is a coarse metric.
- One layer and five concepts. Since the review fixes, 48 completions per cell (3 prompts × 16 samples) with Wilson 95% CIs,
  which treat the 48 completions from 3 prompts as independent and are therefore too narrow (`n_per_cell`; the review asked for ≥ 50, 48 keeps the three prompts balanced). The rates moved within their old
  noise and no verdict changed. Still to do: all three selection rules' full-run results side by side.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `n_per_cell` | 48 |
| `gg_feature` | 17608 |
| `gg_base` | 0.0 |
| `gg_steer` | 0.770833 |
| `gg_random` | 0.0 |
| `gg_specific` | 0.0 |
| `alpha` | 40 |
| `n_concepts` | 5 |
| `n_lift` | 3 |
| `median_lift` | 0.770833 |
<!-- /table:summary -->
