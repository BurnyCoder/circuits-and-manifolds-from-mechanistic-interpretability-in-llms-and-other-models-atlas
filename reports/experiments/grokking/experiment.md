# Experiment: grokking modular addition (trained here)

Code [`src/atlas/entries/grokking.py`](../../../src/atlas/entries/grokking.py) · site data
`site/public/data/grokking.json` · checkpoints `results/grokking/modadd_p113_seed{0,1,2}.pt` (gitignored; uploaded to
Hugging Face) · page `#/entry/grokking` · fidelity 🟢 recomputed (trained from scratch).

## Question

Does training a 1-layer transformer on (a + b) mod 113 reproduce grokking and the Fourier-multiplication algorithm of
Nanda et al. 2023 ([arXiv 2301.05217](https://arxiv.org/abs/2301.05217)), across seeds, and is weight decay required?

## Setup

| Setting | Value | Source |
|---|---|---|
| Model | 1 layer, d_model 128, 4 heads × 32, 512 ReLU MLP neurons, no LayerNorm, untied embed/unembed | paper §3 / official repo |
| Data | all 113² pairs, 30% train (seeded split), token "=" appended | paper |
| Optimiser | AdamW lr 1e-3, weight decay 1.0, betas (0.9, 0.98), 10-step linear warmup, full batch, 40,000 epochs | paper §3 (lr, weight decay, full batch, 40,000 epochs; the official code's default is 50,000); betas and warmup from the official code ([progress-measures-paper `transformers.py` lines 470–471](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/main/transformers.py#L470-L471): `betas=(0.9, 0.98)`, `LambdaLR` with `min(step/10, 1)`), not the paper |
| Seeds | 0, 1, 2 (weight decay 1) + seed 0 with weight decay 0 (control) | n/a |

**Analyses.** Train/test curves (logged every 100 epochs); Fourier norms of W_E over training and the number of
frequencies carrying 90% of the squared norm of W_E's non-constant Fourier components (`n_freq_90`; the constant term
is < 4e-5 of that squared norm, negligible); key frequencies = frequencies that are the best single frequency of at least 2% of the periodic
MLP neurons (> 85% of a neuron's variance explained by one frequency); causal ablation by projecting the key
frequencies out of W_E vs removing the same number of random frequencies (mean of 10 draws). Deviation: the paper
ablates key-frequency terms in the logits' 2-D Fourier transform (§4.4), not in the embedding.

**Why these settings.** They are the paper's, so the result is a direct replication; 40k epochs leaves margin after the
paper's grokking at ~10k epochs.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Generalization comes long after memorization (grokking) | train acc reaches ~100% early (Fig. 2); memorization phase ends ~1.4k epochs (§5.2); test generalizes after ~10k (§3); wd = 1, 30% split | seed 0: train≥99% @ 200, test≥95% @ 7200; seed 1: train≥99% @ 200, test≥95% @ 6100; seed 2: train≥99% @ 200, test≥95% @ 13500 | test-95% epoch ≥ 3× train-99% epoch and final test acc > 99%, for every seed | ✅ pass |
| The embedding is sparse in the Fourier basis | W_E has ~6 non-negligible frequencies of 56 (§4.1, Fig. 3) | ≤ 4 frequencies carry 90% of ‖W_E‖² (worst seed) | ≤ 10 frequencies carry 90% of the norm in every seed | ✅ pass |
| A handful of key frequencies; most neurons are single-frequency | 5 key freqs {14, 35, 41, 42, 52} in their seed; 84.6% of neurons > 85% FVE from one frequency | key freqs per seed: 1, 21, 49 \| 16, 17, 30, 55 \| 6, 43, 48, 56; 75.0% of neurons periodic (seed 0) | 3–7 key frequencies per seed and > 60% periodic neurons (exact frequencies are seed-dependent) | ✅ pass |
| The key frequencies are causally necessary | ablating key frequencies destroys performance; ablating the others slightly improves loss (§4.4, Fig. 6; ablation in the logits) | test acc 1.000 → 0.012 (key removed) vs 1.000 (random removed) | key removal → < 20% acc; random removal → > 90% | ✅ pass |
| Weight decay is needed for grokking | no grokking without regularization in this setup (§5.3, App. D.1) | wd=0: final train 1.000, test 0.033 after 40000 epochs | wd=0 test accuracy stays < 50% | ✅ pass |
<!-- /table:replication -->

## Interpretation

All three seeds memorise within a few hundred epochs and generalise thousands of epochs later; the delay varies by seed.
For comparison with row 1: Nanda et al. report that train accuracy quickly converges to ~100% (Fig. 2) and that test
accuracy generalises after ~10k epochs (§3); ~1.4k epochs is the end of the memorisation *phase* in their §5.2 (phases
0–1.4k, 1.4k–9.4k and 9.4k–14k), not the epoch at which train accuracy reaches 100%. Our "train ≥ 99% @ 200" is
measured at 100-epoch logging resolution.
Each seed uses its own small set of key frequencies (different sets across seeds, as in the paper), and removing them
destroys test accuracy while removing random frequencies does nothing. Without weight decay the model memorises and
never generalises within the budget. The companion entry `grokking-runs` confirms this across 11 more seeds.

## Limitations

- 3 seeds; the paper's restricted/excluded-loss progress measures are not recomputed here (they are in the companion
  project).

## Provenance

The stored results record commit `aa0bb72` (`meta.git_commit` is HEAD when the results were written; `src_dirty_at_start`
is not recorded for this entry), but the run started before that commit existed. `src/atlas/entries/grokking.py` is
identical in `8065dd0` (where it was added) and `aa0bb72`, so this has no material effect.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `epochs` | 40000 |
| `seeds` | 3 |
| `train99_epoch_s0` | 200 |
| `test95_epoch_s0` | 7200 |
| `final_test_acc_min` | 1.0 |
| `key_freqs_s0` | 1, 21, 49 |
| `key_freqs_all` | 1, 21, 49 \| 16, 17, 30, 55 \| 6, 43, 48, 56 |
| `frac_periodic_s0` | 0.75 |
| `n_freq_90_max` | 4 |
| `abl_clean` | 1.0 |
| `abl_key` | 0.012306 |
| `abl_rand` | 1.0 |
| `wd0_final_test_acc` | 0.033001 |
| `wd0_final_train_acc` | 1.0 |
<!-- /table:summary -->
