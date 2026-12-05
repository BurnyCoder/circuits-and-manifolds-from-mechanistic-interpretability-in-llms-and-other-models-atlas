# Experiment: induction heads

Code [`src/atlas/entries/induction_heads.py`](../../../src/atlas/entries/induction_heads.py) · site data
`site/public/data/induction-heads.json` + `gpt2-map.json` · page `#/entry/induction-heads` · fidelity 🟢 recomputed.

## Question

Do the induction-head claims of Elhage et al. 2021 ([framework](https://transformer-circuits.pub/2021/framework/index.html))
and Olsson et al. 2022 ([in-context learning and induction heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html))
hold when recomputed from public checkpoints: (1) a 2-layer attention-only model has a previous-token head feeding
induction heads, (2) they causally implement copying of repeated sequences, (3) they form abruptly early in training?

## Setup

| Part | Model | Data | Measurement |
|---|---|---|---|
| Scores + ablation | TransformerLens `attn-only-2l` (2 layers × 8 heads, no MLPs) | 128 sequences of 25 random tokens repeated twice (seeded; GPT-2 small: 64) | induction score = mean attention from position *i* in the second repeat to position *i−24* (the token after the previous occurrence); prev-token score = attention to *i−1* |
| Causal test | same | same | loss on the second repeat with heads zero-ablated (`hook_z` = 0) vs the mean over every same-size set of non-induction layer-1 heads (worst set also shown) |
| GPT-2 map | GPT-2 small | same + 2 natural prompts | per-head induction / prev-token / duplicate-token scores and full attention patterns for the Model Explorer |
| Phase change | Pythia-160M, 18 checkpoints from step 0 to 143,000 (`PYTHIA_STEPS`) | repeated random tokens; 128 natural-text contexts | max induction score per checkpoint; ICL score = mean loss on tokens 496–506 minus tokens 46–56 (1-based; windows centred on the 501st and 51st token; Olsson et al. use token 500 − 50) |

**Controls.** Random-init model with the same architecture (score baseline); random head ablation (same count) for the
causal test; non-repeated tokens implicitly via the first repeat.

**Why these settings.** Short repeated random-token sequences follow ARENA's induction chapter / TransformerLens demo;
128 sequences give bootstrap CIs on loss of about ±0.15 nats. Pythia's released checkpoints are log-spaced early (steps
1, 2, 4, …, 512, then every 1,000 steps; fixed by [Biderman et al. 2023](https://arxiv.org/abs/2304.01373)); we use the
early ones because [Olsson et al.](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
place the phase change at roughly 2.5–5B tokens (about 1–3B in their small models). Pythia trains on 2,097,152 tokens
per step, so step 1,000 ≈ 2.1B tokens.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| A 2-layer attention-only model forms induction heads in layer 1 | Induction heads need ≥2 layers (Elhage et al. 2021); prefix-matching score of Olsson et al. 2022 (their definition also requires copying, not tested here) | max layer-1 induction score 0.65 vs 0.031 at random init | trained max score > 0.3 and > 10× the random-init score | ✅ pass |
| Induction heads causally implement in-context copying | Ablating induction heads greatly reduces in-context learning in small attn-only models (Olsson et al., Argument 3) | repeat loss 2.68 [2.55, 2.83] → 12.45 [12.33, 12.56] nats when ablated (non-induction L1 head sets, mean over 7 sets: 2.77 [2.63, 2.92]; worst set 3.37) | ablation raises repeat loss by > 1 nat and > 3× the random-head control's increase | ✅ pass |
| Induction requires a previous-token head (composition type not isolated) | Induction head keys read a previous-token head's output (K-composition; Elhage et al. 2021) | zero-ablating prev-token head 0.3 (its output removed from every layer-1 query, key and value) raises repeat loss to 11.22 nats; this shows the dependence, not that it runs through the keys | ablation raises repeat loss by > 1 nat | ✅ pass |
| Induction heads form abruptly early in training (phase change) | ICL score jumps in a narrow window at ~2.5–5B tokens in Anthropic's models (Olsson et al., Argument 1) | Pythia-160M: largest jump in max induction score between 1.07B and 2.10B tokens (0.03 at init → 0.96 final) | largest single-interval jump occurs before 20B tokens and accounts for > 50% of the total rise | ✅ pass |
<!-- /table:replication -->

## Interpretation

All four claims replicate. The causal test is the strongest evidence: zero-ablating the layer-1 induction heads pushes
loss on the repeated half back to roughly the loss on random tokens, while removing other layer-1 heads changes
almost nothing. Since the methods review (m4) the control averages over every same-size set of non-induction layer-1
heads (7 single heads here, because only one head passes the 0.3 induction-score bar); even the most harmful of them
raises the loss by 0.69 nats (worst set 3.37 vs clean 2.68 in the replication row). Ablating the previous-token head
also breaks induction. Zero-ablation removes that head's output from layer-1 queries, keys and values alike, so this shows
the dependence, not that it runs through the keys (the K-composition that Elhage et al. establish from the weights; the
row's claim was renamed by the second audit).
In Pythia-160M the induction score jumps in a single early checkpoint interval (steps 512 → 1,000, 1.07–2.10B tokens:
Pythia has no checkpoint in between), consistent with Olsson et al.'s phase-change argument (about 1–3B tokens in their
small models, 2.5–5B in larger ones); our checkpoint grid can only bound when the jump happens.
The final checkpoints' high loss on random repeated tokens comes from a growing logit scale on random-token input late
in training (`rep_logit_std` per checkpoint in the site data), not from a loading problem: the step-143,000 `.bin`
weights and the safetensors conversion give identical numbers (second audit).

## Deviations from the paper

- ICL score uses 11-token windows and 128 contexts instead of single positions (noise; see learnings).
- Full zero-ablation for the causal test (Olsson et al.'s Model Analysis Table uses pattern-preserving ablation; "full"
  ablation there is also zeroing). The causal metric is the loss on synthetic repeated tokens, not their ICL score on
  natural text (Argument 3).
- Induction scores on 25 random tokens repeated twice (Olsson et al.'s prefix-matching score repeats them 4 times,
  averaged over 10 examples) with token ids 1,000–20,000; the previous-token score is also measured on these synthetic
  sequences (Olsson et al. use training-distribution text).
- Anomaly to check (independent audit 2026-11-29): at Pythia-160M step 143,000 the repeated-token losses (first /
  second half) jump to about 24.7 / 6.0 nats from about 13.4 / 0.9 at step 80,000, while the induction score and ICL
  score look normal. The phase-change verdict uses only the induction score, so it is unaffected; the cause (e.g. how
  the final revision loads) is not yet known.

## Limitations

- Correlation between induction-score jump and ICL-score jump is shown on one model size; Olsson et al. use many.
- The Pythia checkpoint grid is coarse (factor ~2 between neighbouring steps early on).

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `a2_prev_head` | 0.3 |
| `a2_prev_score` | 0.519901 |
| `a2_ind_heads` | 1.6 |
| `a2_ind_max` | 0.649771 |
| `a2_rand_ind_max` | 0.030975 |
| `a2_loss_first` | 14.503569 |
| `a2_loss_second` | 2.67987 |
| `a2_loss_abl_ind` | 12.449474 |
| `a2_loss_abl_prev` | 11.221839 |
| `a2_loss_abl_rand` | 2.768306 |
| `gpt2_n_ind_heads` | 16 |
| `gpt2_top_ind` | 5.5 |
| `gpt2_top_ind_score` | 0.924532 |
| `pythia_jump_lo_B` | 1.073742 |
| `pythia_jump_hi_B` | 2.097152 |
| `pythia_final_ind` | 0.959 |
| `pythia_init_ind` | 0.030225 |
| `pythia_logit_std_prev` | 2.481228 |
| `pythia_logit_std_prev_step` | 80000 |
| `pythia_logit_std_final` | 128.776535 |
| `pythia_rep_loss_first_final` | 24.65414 |
<!-- /table:summary -->
