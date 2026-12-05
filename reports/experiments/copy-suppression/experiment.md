# Experiment: copy suppression (GPT-2 small L10H7)

Code [`src/atlas/entries/copy_suppression.py`](../../../src/atlas/entries/copy_suppression.py) · site data
`site/public/data/copy-suppression.json` · page `#/entry/copy-suppression` · fidelity 🟢 recomputed.

## Question

Is head 10.7 a copy-suppression head (McDougall et al. 2023, [arXiv 2310.04625](https://arxiv.org/abs/2310.04625)):
does its OV circuit write negatively onto the token it attends to, and does its QK circuit attend to tokens that are
currently being predicted?

## Setup

- **OV test:** effective embedding (W_E + mean position + layer-0 self-attention + MLP0) of each of 5,000 token ids
  (300–5,299) → head OV → W_U; rank the effect on the same token among all output logits (rank 1 = most negative).
  Statistic: % of tokens whose own logit is among the 10 most negative, and in the bottom 5%.
- **QK test:** query W_U[t], keys = effective embeddings of all s; % of t where s = t gets the highest score, and
  (reported since the third audit) % where it is among the 10 highest.
- **Behaviour:** 8 natural prompts with a repeated token (e.g. "All's fair in love and", paper Fig. 1); direct effect of
  L10H7 on the copied token's logit; zero-ablation of the head (the paper mean-ablates).
- **Audit re-analysis (2026-11-29, post-hoc):** the same OV and QK statistics over all 50,257 tokens, with no positional
  term and a layer-0 self-attention term: the variant the authors' notebook
  ([section_41_42.ipynb](https://github.com/callummcdougall/SERI-MATS-2023-Streamlit-pages/blob/main/transformer_lens/rs/callum2/ov_qk_circuits/section_41_42.ipynb)) uses to print the §3.1–3.2 numbers. The second audit also reports
  the App. I text's definition (W_E + MLP0, attention ablated, the function default of `get_effective_embedding`).
- **Word-level control (third audit, 2026-12-05, post-hoc):** the confirmatory row's control token is filtered by token
  id, so it can be a prompt word in another form. The audit row skips candidates whose word, ignoring case, a leading
  space and a plural "s", occurs in the prompt (`word_level_control`, tested in `tests/test_audit3.py`).

**Controls.** The same OV statistic for every other head in layers 10–11.

**Why these settings.** The paper's matrix W_U·W_OV·MLP0(W_E) has source tokens as columns, and it ranks each column
over output tokens: for each attended token, how strongly it suppresses itself. That is exactly our per-source-token
ranking (an earlier version of this report called the two different; the independent audit corrected this). The real
differences are the token sample (5,000 ids vs all) and the positional term in our effective embedding, which the audit
row removes. The criterion is relative to the other late heads.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| L10H7's OV circuit suppresses the token it attends to | 84.70% of tokens: diagonal among 10 most negative; 98.86% in bottom 5% (§3.1, all tokens) | 66.6% in top-10 most negative; 94.0% in bottom 5% (same ranking as the paper, 5000 token ids 300–5,299, effective embedding + mean position); other L10–11 heads: median 0.0% | > 50% top-10 and > 5× the median other head in layers 10–11 | ✅ pass · ⚠ the '> 5× the median other head' half is vacuous: the other heads' median is 0%, so it only requires > 0.5% |
| L10H7's QK circuit attends to tokens that are being predicted | diagonal is the row maximum for 71.24% of tokens and among the row's top 10 for 95.72% (all tokens; authors' notebook; §3.2 calls the 95.72% 'the largest in their respective rows') | 85.6% diagonal-max over 5000 tokens; 96.2% among the row's top 10 (reported) | > 50% diagonal-max (20–50% = partial) | ✅ pass |
| On natural prompts L10H7 lowers the logit of a copied token | worked examples, e.g. 'All's fair in love and' (Fig. 1, §1) | negative direct effect on 8/8 prompts; ablation raises the copied token's probability on 5/8 | negative direct effect on ≥ 75% of prompts | ✅ pass · confirmatory re-test: 🟡 partial · ⚠ not specific: L10H7's direct effect is negative on most control tokens too (confirmatory row), so a negative effect on the copied token does not single out copy suppression |
| Confirmatory: L10H7 suppresses the copied token specifically | copy suppression lowers the logit of tokens that appear earlier in the context (McDougall et al.) | direct effect lower on the copied token than on a control token (most probable next token not in the prompt) on 62% [43, 79] of 24 prompts; negative on 100% [86, 100] (Wilson 95% CIs); the direct effect on the control token is negative too on 21/24 (reported) | both ≥ 75% of the 24 prompts; partial if one holds (pre-stated 2026-11-28) | 🟡 partial · ⚠ the control is filtered by token id, so in 4 of the 9 failing prompts it is a prompt word in another form (' Alice' for 'Alice', ' King' for 'king', plurals ' doors' and ' passwords'); see the word-level audit row (third audit) |
| Audit: the paper's OV statistic over the full vocabulary | 84.70% diagonal among 10 most negative, 98.86% in bottom 5% (OV, §3.1); QK diagonal the row maximum for 71.24%, among the top 10 for 95.72% (§3.2 text: 'the largest'; authors' notebook) | effective embedding W_E + layer-0 self-attention + MLP0 (no position; the variant of the authors' notebook that produced §3.1–3.2), all 50257 tokens: OV 84.04% top-10, 98.80% bottom 5%; QK diagonal-max 80.26%, top-10 97.40%. With the App. I text's definition (W_E + MLP0, attention ablated; reported): OV 92.59% top-10, 99.46% bottom 5%; QK diagonal-max 85.09%, top-10 98.66% | > 50% top-10 (pre-stated 2026-11-29, audit re-analysis) | ✅ pass (post-hoc: audit re-analysis (2026-11-29): paper-faithful variant written after the original results were seen) |
| Audit: L10H7 suppresses the copied token below a word-level control token | copy suppression lowers the logit of tokens that appear earlier in the context (McDougall et al.) | direct effect lower on the copied token than on the word-level control (most probable next token whose word form, ignoring case, leading space and a plural 's', is not in the prompt) on 79% [60, 91] of 24 prompts (token-id control: 15/24; the control changes on 5 prompts); negative on 100% [86, 100] (Wilson 95% CIs) | both ≥ 75% of the 24 prompts; partial if one holds (as the confirmatory row; pre-stated 2026-12-05, third audit) | ✅ pass (post-hoc: audit re-analysis (2026-12-05, third audit): word-level control written after the confirmatory row's controls were seen) |
<!-- /table:replication -->

## Interpretation

L10H7's OV circuit is strongly self-suppressive and its QK circuit attends to predicted tokens, far above every other
layer-10/11 head except 11.10 (IOI's second negative name mover, which the paper also finds partly copy-suppressive and
which scores next-highest; `ctrl_top10_max`). Behaviourally, the head pushes down the copied token on all 8 hand-written
prompts, and zero-ablation raises that token's probability on only 5 of 8 (13 of the 24 prompts in the confirmatory
set). One hypothesis, not tested here, is
that other components such as negative name mover 11.10 (which the paper also finds partly copy-suppressive)
compensate.

**Confirmatory control (pre-stated 2026-11-28).** On 24 prompts (the 8 above plus 16 written before running), the
direct effect on the copied token is negative in every prompt (`n_neg_direct_all`), but it is lower than the direct
effect on a control token (the most probable next token absent from the prompt) in only `n_below_control` of 24, below
the 75% threshold, so the row is partial. In 4 of the 9 failing prompts the control is the prompt's own word in another
tokenization, case or number (" Alice" when the prompt begins "Alice", " King" / "king", " doors" / "door",
" passwords" / "password"), which the pre-stated token-id filter lets through; the other controls are related words
(" ocean" / "sea", " Saturday", " Ireland", " Spain", " hot"). With a word-level control (third audit, post-hoc) the
control changes on `n_control_changed_word` prompts and the copy is pushed down more on `n_below_control_word` of 24
(79%, Wilson 95% CI 60–91%): above the 75% bar as a point estimate, but the interval includes values below it. The data
support "L10H7 mostly suppresses the copied word, and also suppresses related words", with the exact copy not singled
out on about a fifth of prompts. The counted verdict stays partial; the word-level row is shown but not counted.

## Deviations from the paper

- 5,000 token ids instead of all 50,257, and a mean positional embedding in the effective embedding (both removed in the
  audit row). The ranking direction is the paper's (see above). With both removed, the OV statistics match the paper
  closely (`full_ov_top10` 84.0% vs 84.70%, `full_ov_bottom5` 98.8% vs 98.86%).
- QK (corrected in the third audit): earlier versions compared our diagonal-max with 95.72%, but the authors' notebook
  prints 95.72% as the share of rows whose diagonal is among the row's top 10; its diagonal-max share is 71.24% (§3.2's
  text calls the 95.72% "the largest in their respective rows"). Compared like for like, ours is `full_qk_diag` 80.3% vs
  71.24% (diagonal-max) and `full_qk_top10` 97.4% vs 95.72% (top 10). Our numbers are higher on both; the paper also
  omits the query/key biases and normalises query and key inputs to norm √d_model (§3.2 fn. 4, App. M.1), as our code
  does, so the remaining gap may come from the b_V, b_O terms or key normalisation details, which we did not isolate.
  With the App. I text's definition (attention ablated) the numbers are `full_noattn_qk_diag` and `full_noattn_qk_top10`
  while the OV statistic overshoots the paper (`full_noattn_ov_top10`), consistent with the notebook variant being the
  one that produced §3.1–3.2.
- Zero-ablation instead of the paper's mean-ablation.

## Limitations

- 24 hand-written prompts; the paper's evaluation on OpenWebText (CSPA) is not reproduced.
- The control token is the model's own top prediction outside the prompt, which is often a near-variant of a prompt
  word (the word-level audit row removes exact word variants, not related words); a semantically unrelated control
  would make the test easier to pass.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `n_tokens` | 5000 |
| `ov_top10` | 0.6658 |
| `ov_bottom5` | 0.9396 |
| `qk_diag` | 0.856 |
| `qk_top10` | 0.962 |
| `ctrl_top10_median` | 0.0 |
| `ctrl_top10_max` | 0.4012 |
| `ctrl_top10_argmax` | 11.10 |
| `n_prompts` | 8 |
| `n_prompts_all` | 24 |
| `n_neg_direct` | 8 |
| `n_ablation_up` | 5 |
| `n_neg_direct_all` | 24 |
| `n_ablation_up_all` | 13 |
| `mean_attn_copy` | 0.335905 |
| `n_below_control` | 15 |
| `n_control_negative` | 21 |
| `n_below_control_word` | 19 |
| `n_control_changed_word` | 5 |
| `full_n_tokens` | 50257 |
| `full_ov_top10` | 0.840361 |
| `full_ov_bottom5` | 0.987982 |
| `full_qk_diag` | 0.802555 |
| `full_qk_top10` | 0.974033 |
| `full_noattn_ov_top10` | 0.925901 |
| `full_noattn_ov_bottom5` | 0.994608 |
| `full_noattn_qk_diag` | 0.850906 |
| `full_noattn_qk_top10` | 0.986589 |
<!-- /table:summary -->
