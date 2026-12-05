# Experiment: Neurons as an interpretable basis (Goodfire)

Code [`src/atlas/entries/neuron_basis.py`](../../../src/atlas/entries/neuron_basis.py) (the docstring gives the full method) · site
data `site/public/data/neuron-basis.json` · page `#/entry/neuron-basis` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

How sparse are SwiGLU neuron activations per token in a dense model: can most be zeroed with little damage, as Goodfire found in an MoE model, and do gate-open quadrants carry the causal weight?

## Setup

Qwen3-1.7B (28 layers × 6,144 neurons) on 48 contiguous 512-token chunks of WikiText-103 (chunks can span or share articles, so the loss CI resamples chunks, not documents). Per-token top-k by |activation| before the down projection in every layer, rest zeroed (Goodfire's layer top-k rule), for k from 3,072 down to 64; KL and loss vs the intact model, recomputed per sequence. Controls: random-480, zeroing only the top 480, P25–P75 band mean-ablation. Post hoc: ericzhou12's rule (top-k by distance from mean, mean-filled). Quadrant census and gradient × activation attribution.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Most neuron activations can be zeroed per token with little damage | keep 320/4,096 (92.2% ablated): loss 1.886 → 1.940 (+2.9%), KL 0.140 (Qwen3.6-35B-A3B MoE); open Qwen3-1.7B replication: KL ≈ 0.80 | keep 480/6,144 (92.2% ablated): loss 3.030 → 4.112 (+35.7% [+34.1, +37.2], 95% CI over 48 sequences), KL 1.609; random-480 → 14.532 | relative loss increase < 25% and KL < 1.0, and the random-480 control at least 3× worse in loss increase (random condition only = partial) | 🟡 partial |
| The few large activations carry the computation | Bottom-448 control (12.5% ablated) → loss 4.587; reading it as dropping the top 64 per expert is our inference (the post does not define it) | zeroing only the top 480 per token → loss 14.329 (base 3.030) | loss increase ≥ 5× that of keeping only the top 480 | ✅ pass |
| Gate-open quadrants carry causal weight although most activations are gate-closed | top-100 attributed cells: Q1 39–50% + Q2 43–57% (gate-open falls to 52–57% for the top 8,000); 71–72% of all activations in Q3/Q4 | top-1% gradient×activation cells (880,803 per sequence): 56% gate-open (Q1+Q2); all activations: 80% gate-closed; reported at Goodfire's set sizes, top-100 / 800 / 8,000 cells per sequence: 99% / 97% / 90% gate-open | ≥ 80% of top cells gate-open and ≥ 50% of all activations gate-closed (≥ 60% of top cells = partial) | ❌ fail · ⚠ the pre-stated top-1% set (about 880,000 cells per sequence) is far larger than Goodfire's top-100 set behind the ≥ 80% gate-open figure, and their share falls with set size; compare the top-100/800/8,000 shares in the row text |
| Audit: at Goodfire's matched sparsity, most neuron activations can be zeroed with little damage | keep 320 routed + 512 shared of 4,608 active neurons (81.9% zeroed): loss +2.9%, KL 0.140 (Qwen3.6-35B-A3B) | keep 1110/6,144 (81.9% zeroed): loss +6.7%, KL 0.492; random-1110 +328.7% | loss increase < 25%, KL < 1.0, random ≥ 3× worse in loss increase (random condition only = partial; pre-stated 2026-11-29, audit re-analysis) | ✅ pass (post-hoc: audit re-analysis (2026-11-29): paper-faithful variant written after the original results were seen) |
<!-- /table:replication -->

## Interpretation

In this dense model, Goodfire's rule at 92.2% sparsity costs much more than in their MoE: the claim is partial, since random neurons are far worse but the KL is above the threshold. That comparison is harsher than Goodfire's: their 92.2% counts routed neurons only, and their text says "we leave the shared expert neurons unchanged"; with 512 neurons per expert (derived: 20,480 shared neurons ÷ 40 layers), they keep 832 of 4,608 active neurons per token (81.9% zeroed). The audit row repeats the test at that matched sparsity, k = 1,110 (832/4,608 × 6,144 = 1,109.3) (`kmatch_rel`, `kmatch_kl`). ericzhou12's gentler rule gives a KL close to their reported value, so the gap with that replication comes from the selection rule. Zeroing only the strongest activations is catastrophic, confirming that the few large activations carry the computation. Most activations are gate-closed, as Goodfire found. Our top-1% cell set is only modestly gate-open (fail against our ≥ 80% bar), but the bar came from Goodfire's top-100 sets, and the set is not comparable with theirs: the top 1% of 28 × 512 × 6,144 = 88,080,384 cells is about 880,800 cells per sequence (`n_cells_top1pct`), about 110× Goodfire's largest top-N set (Top 8,000). Goodfire's gate-open share falls with set size (87–99% Top-100, 80–87% Top-800, 52–57% Top-8,000, 26–28% all routed cells). Since the second independent audit (2026-11-29), ours is also reported at their set sizes (`top100_gate_open`, `top800_gate_open`, `top8000_gate_open`; not verdict inputs).

## Limitations

- Dense 1.7B model vs Goodfire's 35B MoE; their router weighting has no analogue here.
- WikiText only; no benchmark evaluation or recovery fine-tuning.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `base_loss` | 3.030207 |
| `k480_loss` | 4.112269 |
| `k480_rel` | 0.357092 |
| `k480_rel_lo` | 0.341462 |
| `k480_rel_hi` | 0.372396 |
| `k480_kl` | 1.609199 |
| `random480_loss` | 14.532092 |
| `drop480_loss` | 14.328905 |
| `band_loss` | 3.045164 |
| `band_kl` | 0.052616 |
| `k480_meanrule_kl` | 0.85285 |
| `k480_meanrule_loss` | 3.498474 |
| `gate_closed_frac` | 0.803565 |
| `top_attr_gate_open` | 0.556747 |
| `n_cells_top1pct` | 880803 |
| `top100_gate_open` | 0.99375 |
| `top800_gate_open` | 0.971562 |
| `top8000_gate_open` | 0.904906 |
| `k_match` | 1110 |
| `kmatch_rel` | 0.066582 |
| `kmatch_kl` | 0.492049 |
| `random_kmatch_rel` | 3.287463 |
| `n_tokens` | 24528 |
<!-- /table:summary -->
