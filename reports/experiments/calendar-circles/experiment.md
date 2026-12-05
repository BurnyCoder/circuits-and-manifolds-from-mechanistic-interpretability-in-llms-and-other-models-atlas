# Experiment: Calendar circles (days and months)

Code [`src/atlas/entries/calendar_circles.py`](../../../src/atlas/entries/calendar_circles.py) (the docstring gives the full method) · site
data `site/public/data/calendar-circles.json` · page `#/entry/calendar-circles` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

Are days of the week and months arranged on circles in language-model activations (Engels et al. 2024, [arXiv 2405.14860](https://arxiv.org/abs/2405.14860)), do SAE latents tile those circles, and is the circle causally used for day arithmetic?

## Setup

GPT-2 small layer 7 residual activations at day/month tokens, with the template mean removed, are projected on their top PCs. Cyclic order is scored with a permutation null and compared with random word sets. The circle is also reconstructed from the top `gpt2-small-res-jb` SAE latents for days. For Qwen3-1.7B, layers 2–20 are swept. The causal test shifts the start-day token's 2-D circle component from day d's mean to day d + j's mean, on day-arithmetic prompts the model solves, and checks whether the answer shifts by j. The control is a random 2-D plane.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Days and months are arranged in cyclic order (GPT-2 small, layer 7) | circles for days, months, years in GPT-2 L7 (Fig. 1) | days order 1.00 (p = 0.0028); months 1.00 (p = 5e-08); random-word control significant in 2.5% of 40 sets (93-word pool); class-mean variance in 2 PCs: days 0.68, months 0.42 vs random-set 95th pct 0.47 (7 words), 0.33 (12 words) | both p < 0.05 and control false-positive rate ≤ 10% (only one of days/months = partial) | ✅ pass · ⚠ the cyclic-order score is 1.0 for any monotone angular order, open arcs included (PCA of an ordered, non-cyclic code gives such an arc), so this pass shows ordered angles, not a closed circle; see the circularity audit row |
| SAE latents reconstruct the circle | SAE-cluster reconstruction shows the circle (Fig. 1) | reconstruction from the top 24 day latents: cyclic order 1.00; months 1.00 | cyclic order ≥ 0.7 for both | ✅ pass |
| The circle is causally used for day arithmetic (Qwen3-1.7B) | circular-probe patching shifts the logit difference toward the target in Mistral 7B / Llama 3 8B (§5, Fig. 6); the paper reports no success rate | accuracy 68% on 63 prompts; best layer 5: patch success 30% [19, 45] vs 0% [0, 8] for a norm-matched random 2-D plane (n = 43; Wilson 95% CIs); success at all 7 layers tried: L2 19%, L5 30%, L8 12%, L11 23%, L14 12%, L17 19%, L20 9%; at layer 5 the patch moved 16% of answers to a day that is neither the clean answer nor the target (a pure scramble would hit the target 1/6 of the time) | some layer reaches ≥ 50% success with its random-plane control ≤ 20% (every layer checked; some layer's success > its random plane + 20 points = partial) | 🟡 partial (post-hoc: day-arithmetic templates changed after the smoke test showed this test failing) · ⚠ the random-plane control never produces the target answer (0% at all 7 layers), so the partial rule ('success > random plane + 20 points') reduces to 'success above 20% at some layer' (third audit) |
| Audit: the day and month codes close into a circle, unlike ordered non-cyclic word sets | circles for days and months in GPT-2 L7 (Fig. 1) | wrap gap ÷ median other gap (1 = evenly closed circle): days 1.50, months 2.14; ordered non-cyclic sets, same pipeline: number words (7): order 1.00, wrap ratio 2.98; number words (12): order 0.75, wrap ratio n/a (not monotone); ordinals (7): order 1.00, wrap ratio 3.00; letters (7): order 0.29, wrap ratio n/a (not monotone); letters (12): order 0.17, wrap ratio n/a (not monotone); digits (7): order 1.00, wrap ratio 2.98; digits (12): order 0.75, wrap ratio n/a (not monotone). Order-free largest-gap ratio (reported): days 1.50, months 2.14 (equal to the wrap ratios: the largest gap is the wrap gap) | days and months each have a smaller wrap ratio than every size-matched ordered non-cyclic set whose angles are also in monotone order (a size with no such set counts as not shown); partial if one of the two; n/a if neither size has such a set (pre-stated 2026-11-29, audit re-analysis) | 🟡 partial (post-hoc: audit re-analysis (2026-11-29): paper-faithful variant written after the original results were seen) |
<!-- /table:replication -->

## Interpretation

The circular geometry replicates cleanly in GPT-2 small, both in raw activations and through SAE latents; these are
descriptive results (the SAE latents are selected on the same tokens). Since the review (m3) the random-word control
draws its 40 sets from a pool of 93 single-token nouns instead of 20 (`ctrl_sig_rate` of sets still look cyclic at
p < 0.05), and a tied-angle configuration now scores NaN instead of a perfect 1.0. A geometric comparison agrees: days
and months put more of their class-mean variance into two principal components (`g2_days_var2`, `g2_months_var2`) than
the 95th percentile of random word sets of the same size (`ctrl_var2_p95_7`, `ctrl_var2_p95_12`).

**Circle or ordered arc (second audit).** The pre-stated cyclic-order score cannot tell a closed circle from an ordered
arc: it is 1.0 for any monotone angular order. A simulated ordered, non-cyclic code (tuning curves along a line, then
PCA) scores 1.0 with exactly the stored p-values. The post-hoc audit row therefore uses the wrap ratio: the gap from the
last class back to the first ÷ the median of the other consecutive gaps (≈ 1 for an evenly closed circle). Days give
`g2_days_wrap_ratio` and months `g2_months_wrap_ratio`. Ordered 7-word sets through the same pipeline (number words,
ordinals, digits) also reach cyclic order 1.00 but have wrap ratios near 3, so they are open arcs. The day code is consistent with a closed circle; the ordered sets are not (one post-hoc comparison, with no null or CI). No 12-word ordered set came out in monotone order (letters are not ordered at all in
this layer), so months are not shown by this test, and the row is partial. An independent code review noted that days
have no natural first item, so an arc could open between any two of them; the order-free largest-gap ratio
(`g2_days_max_gap_ratio`, `g2_months_max_gap_ratio`) equals the wrap ratio for both, because the largest gap is the
wrap gap. Row 1's pass means "ordered angles"; the
circle claim rests on the audit row (days) and on the paper.

The causal test is partial and post-hoc (its day-arithmetic templates changed after the smoke test). Moving the
start day along the circle shifts the answer by the matching amount in a minority of correctly solved prompts. Until the
methods review, the random-plane control moved the activation 1–2 orders of magnitude less than the circle patch; it is
now norm-matched and still never succeeds, so the effect is specific to the circle plane, with a wide Wilson interval
(n = 43). Because the random plane never changes the answer at all, it is not a disruption control. The second audit
counts patched answers that land on some other day (`q_causal_best_other_day`). A patch that only scrambled the answer
among the six other days would hit the target only 1/5 as often as all other days combined; here the target gets about
twice as many answers as the other days together (30% vs 16% at layer 5), so the moves are directed, not mere
disruption. The success rate is the best of 7 layers, and every layer is now checked against the
criterion (the code had checked only the best one; no layer reaches 50%). A 2-D patch at one position does not control the computation by itself in Qwen3-1.7B, and the best layer is
chosen on the outcome. Details: [methods review](../../reviews/methods-review.md), M4 and m3.

## Limitations

- The causal test uses our own day-arithmetic templates (see the amendment in `planned-runs.md`), not the paper's Mistral/Llama setups with circular probes.
- Patching happens at one layer and one position at a time.
- To do: a "rotate by the wrong amount" control and a fixed layer for the causal test.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `g2_days_score` | 1.0 |
| `g2_days_p` | 0.002778 |
| `g2_months_score` | 1.0 |
| `g2_months_p` | 5.01e-08 |
| `g2_sae_days_score` | 1.0 |
| `g2_sae_months_score` | 1.0 |
| `g2_sae_days_n` | 24 |
| `ctrl_sig_rate` | 0.025 |
| `g2_days_var2` | 0.676757 |
| `g2_months_var2` | 0.419182 |
| `ctrl_var2_p95_7` | 0.466775 |
| `ctrl_var2_p95_12` | 0.332698 |
| `n_ctrl` | 40 |
| `q_days_best_score` | 1.0 |
| `q_days_best_layer` | 5 |
| `q_months_best_score` | 1.0 |
| `q_months_best_layer` | 8 |
| `q_acc` | 0.68254 |
| `q_causal_best` | 0.302326 |
| `q_causal_best_layer` | 5 |
| `q_causal_best_rand` | 0.0 |
| `q_causal_n` | 43 |
| `q_causal_best_other_day` | 0.162791 |
| `g2_days_wrap_ratio` | 1.500052 |
| `g2_months_wrap_ratio` | 2.143553 |
| `g2_days_max_gap_ratio` | 1.500053 |
| `g2_months_max_gap_ratio` | 2.143553 |
<!-- /table:summary -->
