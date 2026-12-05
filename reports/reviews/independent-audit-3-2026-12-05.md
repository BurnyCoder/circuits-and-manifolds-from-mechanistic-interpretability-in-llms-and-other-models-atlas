# Independent audit #3 (2026-12-05)

Status: in progress. The pre-registered changes are in [`../planned-runs.md`](../planned-runs.md), section
"Independent audit #3". This file is completed when the audit's reruns and corrections are done.

Scope: every verdict row, its code, its stored numbers and its source paper; every factual claim and citation in the
README, docs, reports and site pages. Constraint: no GPU. Entries are rerun only if they take under about 30 minutes on
the CPU.

## Verdict rows added or changed (generated)

<!-- table:audit -->
| Entry | Audit re-analysis | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|---|
| copy-suppression | Audit: L10H7 suppresses the copied token below a word-level control token | copy suppression lowers the logit of tokens that appear earlier in the context (McDougall et al.) | direct effect lower on the copied token than on the word-level control (most probable next token whose word form, ignoring case, leading space and a plural 's', is not in the prompt) on 79% [60, 91] of 24 prompts (token-id control: 15/24; the control changes on 5 prompts); negative on 100% [86, 100] (Wilson 95% CIs) | both ≥ 75% of the 24 prompts; partial if one holds (as the confirmatory row; pre-stated 2026-12-05, third audit) | ✅ pass |
<!-- /table:audit -->

## Changes to existing rows since `1964b43` (generated)

<!-- table:audit-changes -->
| Entry | Row | Before the audit (`1964b43`) | After the audit | Verdict |
|---|---|---|---|---|
| calculator-probes | Confirmatory: base-10 periods stand out at a fixed layer with an R² floor and nulls | pythia-2.8b layer 21 (⌊2n/3⌋), split by unordered pair: top-8 peaks with R² > 0.05: 2, 10, 71, 39, 150, 43, 44, 64; base-10 hits 2, 10 (R²(5) -0.01, R²(10) 0.09); label-permutation p 0.005, random-period-set p 0.0318. Other models: pythia-410m L16: hits none; pythia-1.4b L16: hits [2] | pythia-2.8b layer 21 (⌊2n/3⌋), split by unordered pair: top-8 peaks with R² > 0.05: 2, 10, 71, 39, 150, 43, 44, 64; base-10 hits 2, 10 (R²(5) -0.01, R²(10) 0.09); label-permutation p 0.005, random-period-set p 0.0318. Other models: pythia-410m L16: hits none; pythia-1.4b L16: hits 2 | partial (unchanged) |
| copy-suppression | L10H7's QK circuit attends to tokens that are being predicted | 85.6% diagonal-max over 5000 tokens | 85.6% diagonal-max over 5000 tokens; 96.2% among the row's top 10 (reported) | pass (unchanged) |
| copy-suppression | Audit: the paper's OV statistic over the full vocabulary | effective embedding W_E + layer-0 self-attention + MLP0 (no position; a variant some of the paper's scripts use), all 50257 tokens: OV 84.04% top-10, 98.80% bottom 5%; QK diagonal-max 80.26%. With the paper's App. I definition (W_E + MLP0, attention ablated; reported): OV 92.59% top-10, 99.46% bottom 5%; QK 85.09% | effective embedding W_E + layer-0 self-attention + MLP0 (no position; the variant of the authors' notebook that produced §3.1–3.2), all 50257 tokens: OV 84.04% top-10, 98.80% bottom 5%; QK diagonal-max 80.26%, top-10 97.40%. With the App. I text's definition (W_E + MLP0, attention ablated; reported): OV 92.59% top-10, 99.46% bottom 5%; QK diagonal-max 85.09%, top-10 98.66% | pass (post-hoc) (unchanged) |
<!-- /table:audit-changes -->
