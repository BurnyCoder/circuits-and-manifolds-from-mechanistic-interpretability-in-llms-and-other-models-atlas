# Independent audit of the atlas (2026-11-28/29)

**Scope.** Every recomputed entry (26), every closed-model redraw (7), the literature and state-of-the-art reviews, the
README, the site's text, the replication protocol, the experiment reports and the Hugging Face model cards. Four
questions:

1. Are methods used the way their field and source paper define them?
2. Is each hypothesis evaluated correctly against its pre-registered criterion?
3. Is every claim correct and sourced, both on the web and in the local `results/`?
4. What is wrong, and how is it fixed without losing information?

The earlier reviews (`methods-review.md`, `fact-check.md`, `response-to-review.md`) were not used as inputs. They were
consulted only afterwards, to mark what is new (last section).

**How it was done.**
- Three read-only exploration passes (pre-registration vs code and git history; prose vs `results/`; an inventory of
  every external claim) and seven read-only per-cluster audits. Each cluster audit read the module, the source paper
  (arXiv HTML, transformer-circuits.pub, Goodfire posts, official code) and the results.
- Every cited arXiv ID was resolved on the arXiv API: 129 unique IDs, none missing (450 cited URLs, none broken). `uv run python -m atlas.linkcheck` now
  repeats this check and lists each ID with its official title in [`../linkcheck.md`](../linkcheck.md).
- Every finding below was checked by the lead auditor against the cited source or the local results before a fix was
  applied.
- Fixes follow a stated policy:
  - Pre-registered verdicts change only through a demonstrable code bug (dated audit amendment) or a post-hoc
    reclassification under the existing rule.
  - Paper-faithful re-analyses are separate post-hoc rows, never counted.
  - Wrong text is rewritten, and the old text is kept here as "was".
- The amendments and re-analyses were pre-registered and pushed (commit `8590e27`, 2026-11-29 02:10 UTC) before any of
  them ran:
  [`../planned-runs.md`](../planned-runs.md#independent-audit-bug-fix-amendments-and-audit-re-analyses-added-2026-11-29-before-running).

## Summary

- **What held up.** Every one of the 97 original verdict rows follows from its stored numbers, and every code threshold
  equals the pre-registered one. No criterion line in `planned-runs.md` was ever edited after the fact. All 19
  confirmatory rows map to pre-registered tests, and the follow-up runs started from committed trees. Site data equals
  `results/`, and every `{{template}}` resolves. No citation was invented: every arXiv ID exists with the stated title.
  The published numbers of the classic papers (IOI, greater-than, copy suppression, grokking, Othello, curve detectors,
  Scaling Monosemanticity, Biology, workspace, emotions) check out against the primary sources with few exceptions.
- **What was wrong, by severity.**
  - **Invalidating (2 code bugs).** Manifold steering's E_BC measured the distance to the *farthest* point of the
    behaviour manifold (operator precedence). The J-lens applied each lens matrix one block too early. Both are fixed,
    rerun and re-scored; the old verdicts are listed below.
  - **Major.** One tally error: two non-blind grokking rows were counted as pre-stated. Several method deviations were
    undocumented, and some drove verdicts or their reading: the block-sparse baseline (the BSF advantage disappears with
    the paper's baseline), the refusal direction selection (the paper's KL filter would reject our direction), the
    copy-suppression embedding and token sample, the emotions steering strength and the sae-manifolds training budget.
    Others turned out not to matter when tested (greater-than renormalisation, refusal hook placement). Several fails came
    from tests that could not detect the effect, and the prose read them as negative replications: belief fractal,
    number helix, linebreak compactness, stories geometry, the attribution-graph null, the neuron-basis quadrant bar.
    Headline verdicts overstated five entries. Prose contradicted results in about 50 places.
  - **Minor and cosmetic.** Wrong section or figure numbers, venues, titles, URLs, location labels, stale counts and
    runtimes.

## Findings table

Severity: **I** invalidating, **M** major, **m** minor, **c** cosmetic. "Fix" says what changed. Every row's evidence is
the cited source or result key; ≤ 15-word quotes only.

### Hypothesis evaluation, tally and statistics

| ID | Sev | Where | Was | Evidence | Now |
|---|---|---|---|---|---|
| A1 | I | `manifold_steering.py` `bc_dist` | `-np.log(BC).min()` = −(min log BC) = distance to the **farthest** manifold point; E_BC rows 1 and 3 (and the best-layer choice) used it | Python precedence; module docstring and Wurgaft et al. Eq. 3 define the distance to the nearest point; on x = [0.995, 0.5, 0.06] the code gave 2.81 vs nearest 0.005 | `bc_distance()` = `(-log BC).min()`, unit-tested (`tests/test_geometry.py`); rows recomputed (see "Changed verdicts") |
| A2 | I | `jlens.py` readout and swaps | J[ℓ] (fitted on the output of block ℓ) applied to `hidden_states[ℓ]` = output of block ℓ−1; swaps hooked `layers[ℓ−1]` | `anthropics/jacobian-lens` `jlens/hooks.py`: forward hook on `model.layers[ℓ]`; HF `hidden_states[0]` = embeddings | Read `hidden_states[ℓ+1]`, hook `layers[ℓ]`; all rows recomputed |
| A3 | M | `common/post_hoc.py`, grokking-runs rows 4–5 | Counted as pre-stated (tally 78 claims / 52 passes) | `planned-runs.md` "Grokking progress measures": the companion's 11/11 verdicts were read before writing the criteria, the reason rows 1–3 are post-hoc | Both rows post-hoc ("not blind"); tally 76 / 50 before reruns |
| A4 | M | `report.py` headline, site Scoreboard | Headline = row 0 only: ✅ for attribution-graphs, jlens, linebreak, stories, sae-features although the re-test of the same claim was weaker or the row was post-hoc | `results/*/replication.json` | Every verdict cell shows the confirmatory re-test of the same claim (`retest`, from `post_hoc.RETESTS`) and audit notes (`note`, `post_hoc.NOTES`); same on the site (`VerdictCell.tsx`) |
| A5 | M | block-sparse rows 1, 2, 4; world-model row 2 | Counted passes that later controls or audit rows undercut, with no marker | block-sparse null "cannot fail" by its own code comment, random-init control fails; world-model untrained encoder equally isometric | `note` on both rows (verdicts kept) |
| A6 | M | calendar-circles `cyclic_order_pvalue` | Monte Carlo p without +1 correction; months printed "p = 0.0000" | Phipson & Smyth 2010 ([arXiv 1603.05766](https://arxiv.org/abs/1603.05766)) | Exact p = 2n/n! for a perfect order (days 0.0028, months 5.0e-8), otherwise `perm_pvalue`; tests added |
| A7 | m | ioi confirmatory CI | Numerator CI ÷ point denominator | n/a | Paired bootstrap of the ratio of means; test added |
| A8 | m | refusal rows 2–3 | Addition-side control checks one-sided; criterion says "< 15 points change" | `planned-runs.md` | `abs()`; verdicts unchanged |
| A9 | m | number-helix row 2 | Printed "helix 0.50" next to 🟡 partial (stored 0.4998 < 0.5) | `results/number-helix/metrics.json` | Four decimals in the row text ("0.4998"; three decimals still printed "0.500"), and the page reads the exact string from `helix_cv_r2_str` |
| A10 | m | world-model row 2 CI; sae-manifolds confirmatory bootstrap | Deviated from the pre-registration's wording (200 resamples over rollouts vs 2,000 over bins; crossed vs "seeds, then instances") | code vs `planned-runs.md` | Documented as deviations: rollouts are the more independent unit, and a crossed (pigeonhole) bootstrap ([Owen 2007](https://doi.org/10.1214/07-AOAS122)) suits the shared instances; no rerun |
| A11 | m | `planned-runs.md` headings | "01:35 WET" and "04:40 UTC" are later than the commits that added the sections | git: `8d1376e` 00:24 UTC, `3090314` 04:38:59 UTC | Headings give the commit times (old text kept here) |
| A12 | M | belief-fractal row 1 | ❌ read as "did not replicate" | Our R² criterion is near ceiling (current token alone gives R² 0.83; untrained 0.93); the paper has no random-init control; our MSE (4.0e-3) is about 10× the paper's (Fig. S1, 4e-4 pre-LN), consistent with shorter training and a different estimand | `note` + prose: the test was insensitive, not a refutation |
| A13 | M | number-helix row 1 | ❌ read as "no 2/5/10 peaks" | Kantamneni & Tegmark §4.1 use the layer-0 output over a = 0…360 and only high-frequency peaks; our embedding spectra show isolated T = 10, 5, 2 peaks in all five models, and the four smaller models pass the same top-4 rule | `note`, prose, and audit re-analysis row (paper's method) |
| A14 | M | calculator-probes row 1 | ❌ | Long periods act as a magnitude code (already in the amendment) | `note` |
| A15 | M | attribution-graphs confirmatory row 3 | Prose: "a randomly labelled group carries a path at least as strong" | Dallas graph: 8 groups → p cannot fall below ~1/8, and Texas carries the strongest of the 8 paths; the min-based path score ties across groups; none of the 9 wrong labels occurs in any graph | `note` + prose: the test could not discriminate; needs interventions |
| A16 | M | neuron-basis row 3 | ❌ "gate-open pattern weaker than reported" | Goodfire's Q1 39–50% + Q2 43–57% are the top-100 RelP cells; their top-8,000 set is ≈ 52–57% gate-open, like our 55.7% (top 1% ≈ 8,800 cells) | Prose: no evidence of a weaker pattern (verdict kept) |
| A17 | m | ActAdd, SAE features | Wilson CIs on 24/48 completions from 3 prompts treated as independent | n/a | Labelled in row text, pages and protocol |
| A18 | m | emotions, block-sparse, calculator | Coarse permutation nulls (20, 50, 200) | n/a | Disclosed in protocol threats |
| A19 | m | 8 rows | Best-of-layers selection without correction | n/a | Disclosed in protocol threats and per entry |

### Method fidelity (deviations from the source paper)

| ID | Sev | Entry | Was | Evidence | Now |
|---|---|---|---|---|---|
| B1 | M | copy-suppression | "Paper ranks columns; we rank rows; comparable in spirit, not identical"; comment "skip-listed to word-like tokens" | §3.1 Eq. 1: columns of W_U·W_OV·MLP0(W_E) are source tokens, ranked over outputs: the same statistic. Real differences: our mean positional term and 5,000 contiguous ids (300–5,299); zero- vs mean-ablation; paper code `get_effective_embedding` "W_E (including MLPs)" | Docstring, row text, page and report corrected; audit row with the paper's embedding over all 50,257 tokens |
| B2 | M | block-sparse | TopK baseline "paper's setup" | Fel et al. App. H and `bsf/vanilla.py`: absolute-TopK (signed codes); ours applies ReLU first, favouring the BSF on spheres; the paper's toy is 128 mixed factors, averaged | Deviation documented; audit row: the absolute-TopK SAE matches the BSF on our toy, so the two counted toy passes depended on the weaker baseline (notes added to both rows) |
| B3 | m | greater-than | PD renormalised over the 100 year tokens (undocumented); "MLPs 8–11 compute greater-than" | Hanna et al. code `probs = rc.softmax(...)` (full vocabulary); §3.3/§4: MLPs 9–11 compute it, MLP 8 mostly indirectly; paper data: centuries 11–17, 120 nouns, 10k prompts | Documented; audit row with raw PD shows it makes no difference (year tokens hold ≈ 100% of the probability), so the suspicion that it inflated PD was wrong; MLP roles corrected |
| B4 | M | refusal-direction | Ablation at embedding + block outputs; last-token directions; no KL filter; 4 refusal tokens | `andyrdt/refusal_direction` `get_all_direction_ablation_hooks` (block-input pre-hooks, attention and MLP outputs); `select_direction.py` (eoi positions, KL ≤ 0.1, induce ≥ 0); `QWEN_REFUSAL_TOKS = ['I', 'As']` | Documented; audit row: the paper's hooks also remove refusal, but our direction shifts harmless outputs by KL ≈ 1.5 nats, so the paper's KL ≤ 0.1 filter would have rejected it (note on row 1: larger side effects than reported) |
| B5 | M | emotions | Undocumented: token 20 vs 50; "headache" vs "back pain"; read after the empty think block; preference steering at one layer with a weaker scale | Sofroniew et al. arXiv 2604.07729 §1.2–1.3, fn. 4 | Documented on page and report |
| B6 | M | sae-manifolds | "No shattering at small k" as a finding; budget not mentioned | Bhalla et al. App. E: ≈ 19.5k steps, dead-neuron reanimation, k = 16 in grid, 1 M eval; our label gives 100% capture at k = 3 where R² is lowest | Reframed as a property of our label; budget deviations listed |
| B7 | M | stories-in-space | RSA fail "far below the paper's value"; "SimpleStories are mostly cheerful" | Bigelow et al. §4: r = .92 is Pearson over 15 concept-centroid distances (UMAP, top-1,000 sentences per concept); 2,500 stories stratified 500 per style; our random test sample is ~8% melancholic/tragic | Not comparable; sampling deviation documented |
| B8 | M | linebreak-manifold | "Curve far less compact" as a negative result | T-Tech: PC1–6 hold 96.6–98.7% in open models at a fixed 150-character width; ours mixes widths 40–150 | Prose: the fail may come from our pipeline |
| B9 | m | world-model | "A single frame cannot show velocity" (note, prose) | Wurgaft et al. App. B.1: velocity R² ≈ 0.90 from the single-frame z_t; our encoder also trains on current-frame reconstruction; spline bins/weights differ | Corrected; the gap is unexplained |
| B10 | m | neuron-basis | "92.2% ablated" compared like-for-like with the MoE | Goodfire Table 1 notes: shared expert untouched → 832 of 4,608 active neurons kept (81.9% zeroed) | Documented; audit row at k = 1,110 |
| B11 | m | colour-bicone | "RGB hue circle breaks down at 400 colours; the VAE does more than copy RGB" | The Jammalamadaka coefficient is unstable for near-uniform hue; with other seeds 0.98–0.997, and an invariant measure ≈ 1.0; hue is the angle around RGB's grey axis | Prose corrected (the bicone is RGB geometry; the VAE is near-affine on solid colours); audit row with the invariant measure |
| B12 | m | induction-heads | "Repeated twice", "zero- vs mean-ablation", "64 sequences", off-by-one window | Olsson et al.: prefix-matching repeats 25 tokens 4×; Model Analysis Table uses pattern-preserving ablation; code uses B = 128 | Corrected; Pythia step-143000 anomaly (repeated-token loss 24.7/6.0 vs 13.4/0.9) documented as unresolved |
| B13 | m | ActAdd | ">90% vs ~2%" attributed to our vector; Love−Hate layer 6 and toxicity attributed to the paper for GPT-2-XL | §4.1, Fig. 3: "weddings" − " " at the best layer (running example l = 16, c = 1); Love−Hate at layer 6 is arXiv v1; quantitative sentiment/toxicity on OPT/LLaMA-3; word list fn. 4 | Row text, docstring and page corrected |
| B14 | m | attribution-graphs | "Poem planning" graph; "product of edge weights" | Neuronpedia prompt is a chat rhyme lookup; code takes the minimum edge | Retitled; deviation documented |

### Prose that disagreed with the results (selection; all corrected)

| ID | Where | Was | Results | Now |
|---|---|---|---|---|
| C1 | `About.tsx` | "numbers … never typed by hand … criterion fixed in advance" | Hand numbers exist; 19+ post-hoc rows | Accurate description |
| C2 | README | "most verdict rows report … CIs" | 33 of 97 rows | "about a third" |
| C3 | `actadd.md` | "writes happier text, or steers every conversation toward weddings" | Love−Hate fails (54% → 42%); weddings 75% | Corrected |
| C4 | `belief-fractal.md` summary | encodes beliefs linearly, no mention of the fail | row 1 ❌ | Summary states the fail and why |
| C5 | `calendar-circles.md` summary; SAE latents "tile the circle" | Causal row is post-hoc partial; most latents fire on one or all classes | `gpt2.*.sae.tiling` | Corrected |
| C6 | `CalendarCircles.tsx`, `ManifoldSteering.tsx` | Engels prompt "Let's do some day of the week math" | Code uses "If today is {D}, then … it is" | Corrected |
| C7 | `emotions.md` | "80 emotions"; sugar "almost as much" | 71 emotions; sugar slope 70% of Tylenol, p = 0.104 | Corrected in 5 files |
| C8 | README | IOI "within sampling error of the paper's" | Faithfulness CI excludes 87% | Corrected |
| C9 | README, `jlens/experiment.md` | Concept swaps fail, "matching" avalur | avalur reproduced the France → China broadcast | Corrected |
| C10 | `NeuronBasis.tsx` | "barely notices until very few neurons are left"; "cells that matter most … are gate-open" | +3.6% / +15.7% / +35.7% at 75 / 87.5 / 92.2% zeroed; 55.7% gate-open | Corrected |
| C11 | `sae-manifolds.md` | "16 synthetic manifolds" | 48 instances | Corrected |
| C12 | location labels | refusal [8, 16]; stories [5, 11]; Othello "≈97%"; geometric-calculator; number-helix GPT-J layers on Llama | layer 20; 23/17; 98.9%; … | Corrected |
| C13 | `copy-suppression` page/viz | "eight worked prompts"; ablation "makes the repeated word more likely" | 24 prompts; 13/24 | Corrected |
| C14 | `world-model/learnings.md` | "full run took four minutes" | `runtime_s` 1,113 | Corrected |
| C15 | `geometric-calculator.md` | "16 months after August → 24 → December" (not the paper's example) | Paper/blog worked example: August + 6 → 14 → February | Corrected; fidelity "replicated" → "recomputed" (Llama is open), evidence → mixed |

### Citations (selection; all corrected in every copy)

- Copy suppression: the BlackboxNLP 2024 title is "…Understanding a Motif in Language Model Attention Heads". It now
  links the ACL Anthology.
- IOI quote: the "26 heads" sentence is from arXiv v1. The ICLR 2023 abstract says 28; the `where` field now says so.
- Shai et al. and Arditi et al. are NeurIPS 2024, not "arXiv". The belief MSE is in Fig. S1, not Fig. 3.
- Grokking: W_E sparsity is §4.1/Fig. 3 (not §5.1); the Fourier ablation is §4.4/Fig. 6 (not §5.2); the restricted and
  excluded loss trajectories are §5.2 (not §5.1). Ablating the non-key frequencies "slightly improves" loss.
- Othello: 0.10 vs 2.72 is Nanda et al. Table 2 (not Li et al.); "99.5% from layer 4" → "≥ 99% (99.0%) from layer 4,
  peak 99.6%" (Table 1).
- J-lens: J is taken with respect to the **final** layer (not a "late" layer). The "paper-style" NNLS swap is not the
  paper's procedure; the audit row implements the pseudoinverse swap.
- Viswanath and Ferrando et al.: outcomes "replicated" → "partial"/related prior work. Alexandertsai → partial. The
  persona LessWrong post gets its qualifiers.
- Missing replications added: Green & Yukich (phylogeny, partial). The literature review now lists Marbut for the Engels
  circles and the third GPT-2 J-lens attempt.
- URLs: circuit-tracer and SAELens moved to `decoderesearch`; the ARENA link went to a sign-in page; phylogeny is
  `/research/`.
- Literature review: Jacopin 2604.15010's caveat is misattributed; 2609.18440's numbers are misread; the Arora steering
  sign; the Hindupur IIA table; dejan.ai's trial count; the van der Ben corpus; the unsourced LessWrong critique is
  removed; and the four unprefixed arXiv IDs are now titled and verified.

## Audit re-analyses and changed verdicts

**Reruns.** Eleven entries were rerun on the local RTX 5070 from committed, clean trees (`src_dirty_at_start = False`
in every `metrics.json`): copy-suppression, ioi, greater-than, colour-bicone, block-sparse-featurizers, neuron-basis,
refusal-direction, jlens, calendar-circles, number-helix and manifold-steering at `b222c31`; calendar-circles and
number-helix again at `7ef99d8`, after the p-value and R² display fixes (A6, A9). The tables below are generated by
`uv run python -m atlas.report` from `results/` and git history (`atlas.verdict_diff`); nothing in them is typed by hand.

### Rows whose verdict or measured value changed

Rows that existed before the audit, compared with the commit before it (`cd88a13`). Bold marks a verdict change.

<!-- table:audit-changes -->
| Entry | Row | Before the audit (`cd88a13`) | After the audit (`3614d7d`) | Verdict |
|---|---|---|---|---|
| actadd | Adding a 'weddings' vector steers the topic | wedding words in 0% [0, 14] of completions unsteered → 75% [55, 88] at c = 4 (random vector 0% [0, 14]); best 92% (n = 24 per cell; Wilson 95% CIs) | wedding words in 0% [0, 14] of completions unsteered → 75% [55, 88] at c = 4 (random vector 0% [0, 14]); best 92% (n = 24 per cell from 3 prompts; Wilson 95% CIs assume independent completions) | pass (unchanged) |
| attribution-graphs | Confirmatory: the two-hop path runs through the right intermediate | path specific to the intermediate (label-permutation p < 0.05) in 0/3 graphs (p: Dallas 0.122, Oakland 0.574, Shanghai 0.610); paths through wrong intermediates found in 0/9 checks | path specific to the intermediate (label-permutation p < 0.05) in 0/3 graphs (p: Dallas 0.122, Oakland 0.554, Shanghai 0.598); paths through wrong intermediates found in 0/9 checks | fail (unchanged) |
| calendar-circles | Days and months are arranged in cyclic order (GPT-2 small, layer 7) | days order 1.00 (p = 0.003); months 1.00 (p = 0.0000); random-word control significant in 2% of 40 sets (93-word pool); class-mean variance in 2 PCs: days 0.68, months 0.42 vs random-set 95th pct 0.47 (7 words), 0.33 (12 words) | days order 1.00 (p = 0.0028); months 1.00 (p = 5e-08); random-word control significant in 2% of 40 sets (93-word pool); class-mean variance in 2 PCs: days 0.68, months 0.42 vs random-set 95th pct 0.47 (7 words), 0.33 (12 words) | pass (unchanged) |
| copy-suppression | L10H7's OV circuit suppresses the token it attends to | 66.6% in top-10 most negative; 94.0% in bottom 5% (row ranking, 5000 tokens); other L10–11 heads: median 0.0% | 66.6% in top-10 most negative; 94.0% in bottom 5% (same ranking as the paper, 5000 token ids 300–5,299, effective embedding + mean position); other L10–11 heads: median 0.0% | pass (unchanged) |
| grokking-runs | Restricted loss falls before test loss (progress measure; companion H1, cross-check) | 11/11 seeds; restricted loss reaches 10% of its t1 value 700–2100 steps before test loss; 11/11 seeds match the companion's per-seed steps exactly | 11/11 seeds; restricted loss reaches 10% of its t1 value 700–2100 steps before test loss; 11/11 seeds match the companion's per-seed steps exactly | **pass → pass (post-hoc)** |
| grokking-runs | Excluded loss rises during circuit formation (progress measure; companion H2, cross-check) | 11/11 seeds; excluded loss at t2 is 12.6× to 7.89e+05× its value at t1 | 11/11 seeds; excluded loss at t2 is 12.6× to 7.89e+05× its value at t1 | **pass → pass (post-hoc)** |
| ioi | The 26-head circuit is faithful | circuit-only logit diff 3.29 [3.12, 3.46] = 93% of full model | circuit-only logit diff 3.29 [3.12, 3.46] = 93% [89, 97] of full model (paired bootstrap 95% CI of the ratio) | pass (unchanged) |
| ioi | Confirmatory: the circuit is faithful with (head, position) nodes | circuit heads kept only at S1+1 / S2 / END by class, everything else mean-ablated: logit diff 3.35 [3.17, 3.53] = 95% of full model (all-position circuit: 93%) | circuit heads kept only at S1+1 / S2 / END by class, everything else mean-ablated: logit diff 3.35 [3.17, 3.53] = 95% [91, 98] of full model (paired bootstrap 95% CI of the ratio; all-position circuit: 93%) | pass (unchanged) |
| jlens | The J-lens surfaces unspoken intermediate steps better than the logit lens | best rank of the intermediate token at the last position: median 4 (J-lens) vs 9 (logit lens); top-10 for 3/3 vs 2/3 | best rank of the intermediate token at the last position: median 7 (J-lens) vs 9 (logit lens); top-10 for 3/3 vs 2/3 | pass (post-hoc) (unchanged) |
| jlens | Swapping J-lens coordinates swaps the concept | layer 11: target answer in top-5 for 12% [2, 47] of 8 prompts (random direction 0% [0, 32]; Wilson 95% CIs) | layer 9: target answer in top-5 for 25% [7, 59] of 8 prompts (random direction 0% [0, 32]; Wilson 95% CIs) | **fail → partial** |
| jlens | Swapping J-space coefficients (NNLS variant; not the paper's gradient-pursuit decomposition) swaps the concept | layer 9: target answer in top-5 for 12% [2, 47] of 8 prompts (random vector 0% [0, 32]; Wilson 95% CIs) | layer 9: target answer in top-5 for 25% [7, 59] of 8 prompts (random vector 0% [0, 32]; Wilson 95% CIs) | **fail (post-hoc) → partial (post-hoc)** |
| jlens | Confirmatory: on 24 fresh two-hop prompts the J-lens ranks the unspoken intermediate better than the logit lens | J-lens better on 16, logit lens better on 6, tied on 2 of 24 prompts (sign test p = 0.0525); median best rank 5 vs 8; top-10 for 15 vs 14 | J-lens better on 13, logit lens better on 8, tied on 3 of 24 prompts (sign test p = 0.383); median best rank 7 vs 8; top-10 for 14 vs 15 | partial (unchanged) |
| manifold-steering | Steering along the manifold stays on the behaviour manifold | Qwen3-1.7B layer 22: E_BC 1.648 [1.580, 1.717] (manifold) vs 1.504 [1.412, 1.599] (linear) over 112 paths from 28 source prompts (95% CIs over source prompts) | Qwen3-1.7B layer 24: E_BC 0.029 [0.025, 0.034] (manifold) vs 0.049 [0.044, 0.056] (linear) over 112 paths from 28 source prompts (95% CIs over source prompts) | **fail (post-hoc) → pass (post-hoc)** |
| manifold-steering | Manifold paths pass through the intermediate days | fraction of path points predicting an intermediate day: 46% [42, 50] (manifold) vs 2% [1, 4] (linear); piecewise-linear through the same centroids 44% | fraction of path points predicting an intermediate day: 53% [50, 55] (manifold) vs 1% [0, 1] (linear); piecewise-linear through the same centroids 52% | pass (post-hoc) (unchanged) |
| manifold-steering | Confirmatory: the smooth manifold path beats a piecewise-linear path through the same centroids | E_BC(spline) − E_BC(piecewise-linear), mean over paths [95% CI over source prompts]: L22 +0.062 [+0.057, +0.066]; L24 +0.089 [+0.083, +0.094]; L26 +0.098 [+0.092, +0.104] | E_BC(spline) − E_BC(piecewise-linear), mean over paths [95% CI over source prompts]: L22 -0.003 [-0.004, -0.002]; L24 +0.000 [-0.001, +0.001]; L26 +0.001 [-0.001, +0.002] | **fail → partial** |
| neuron-basis | Most neuron activations can be zeroed per token with little damage | keep 480/6,144 (92.2% ablated): loss 3.030 → 4.112 (+35.7% [+34.1, +37.2], 95% CI over 48 sequences), KL 1.609; random-480 → 14.202 | keep 480/6,144 (92.2% ablated): loss 3.030 → 4.112 (+35.7% [+34.1, +37.2], 95% CI over 48 sequences), KL 1.609; random-480 → 14.532 | partial (unchanged) |
| number-helix | Numbers lie on a generalized helix (T = 2, 5, 10, 100) | pythia-2.8b: 5-fold CV R² over a, max over layers for each basis: helix 0.50 (layer 11) vs -0.11 for a shuffled helix, 0.26 linear-only, 0.38 circles only | pythia-2.8b: 5-fold CV R² over a, max over layers for each basis: helix 0.4998 (layer 11) vs -0.107 for a shuffled helix, 0.259 linear-only, 0.379 circles only | partial (unchanged) |
<!-- /table:audit-changes -->

What changed and why:
- **Bug fixes (A1, A2).** Manifold steering: with E_BC measured to the nearest point of the behaviour manifold, the
  manifold path stays closer to natural outputs than the straight line (post-hoc row 1: fail → pass, not counted), and
  the confirmatory spline-vs-polyline test moves from fail to partial (the spline is better at one layer of three).
  J-lens: with each lens applied at its own block, the counted coordinate swap moves from fail to partial, the NNLS
  variant likewise (post-hoc), and the confirmatory two-hop test stays partial but becomes weaker (sign-test p rises).
  The post-hoc row 1 keeps its pass with a smaller margin.
- **Reclassification (A3).** The grokking-runs H1/H2 rows keep their numbers and become post-hoc ("not blind").
- **Statistics and labels only.** IOI gains paired ratio CIs; number-helix and calendar-circles print exact values;
  ActAdd, copy suppression, attribution graphs and neuron basis changed wording or labels, not numbers or verdicts.

**Tally of counted (pre-stated) rows.** Before the audit (`cd88a13`): 78 claims, 52 pass, 10 partial, 16 fail, 19
post-hoc rows. After: 76 claims, 50 pass, 12 partial, 14 fail, 30 post-hoc rows. The changes are exactly the three
listed above: −2 claims and −2 passes from A3; one fail → partial each for the J-lens swap and the manifold-steering
confirmatory test; +11 post-hoc rows (the two grokking-runs rows and nine audit rows). The live tally is the generated
scoreboard in the [README](../../README.md).

### Audit re-analysis rows (post-hoc, never counted)

Each row redoes one test the way the source paper does it. The criteria were pre-registered before the runs (commit
`8590e27`); the rows are post-hoc because the original results were known.

<!-- table:audit -->
| Entry | Audit re-analysis | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|---|
| block-sparse-featurizers | Audit: blocks beat the paper's absolute-TopK SAE baseline | per-block R²: BSF 0.93–0.97 vs TopK SAE ≈ 0.53; baseline = absolute-TopK (b = 1 vanilla BSF, Fel et al. App. H) | median per-concept R², isolated / superposed (mean over 3 seeds): BSF 1.00 / 1.00 vs absolute-TopK SAE 1.00 / 0.97 (ReLU-TopK, pre-stated rows: 0.64 / 0.45) | BSF ≥ 0.8 and ≥ abs-TopK + 0.2 on both evaluations (pre-stated 2026-11-29, audit re-analysis) | 🟡 partial |
| colour-bicone | Audit: the hue angle matches hue under a rotation-invariant measure | PC2–PC3 angle = hue (bicone, Fig. 2) | max over reflection of \|mean exp(i(angle − hue))\|: trained 0.99, random-init VAE 0.49, PCA of the RGB values themselves 1.00 (hue is by construction the angle around RGB's grey axis) | trained ≥ 0.8 and ≥ random-init + 0.2 (pre-stated 2026-11-29, audit re-analysis) | ✅ pass |
| copy-suppression | Audit: the paper's OV statistic over the full vocabulary | 84.70% diagonal among 10 most negative, 98.86% in bottom 5% (OV, §3.1); 95.72% QK diagonal-max (§3.2) | effective embedding as in the paper's code (W_E + layer-0 self-attention + MLP0, no position), all 50257 tokens: OV 84.04% top-10, 98.80% bottom 5%; QK diagonal-max 80.26% | > 50% top-10 (pre-stated 2026-11-29, audit re-analysis) | ✅ pass |
| greater-than | Audit: GPT-2 small predicts later years with full-vocabulary probabilities (Hanna et al.'s code) | probability difference 81.7% (p_y from the full softmax in the paper's code) | PD = 90.2% [89.7, 90.7] with unnormalised p_y (renormalised: 90.2%); mean probability on the 100 year tokens 100% | PD > 50% (pre-stated 2026-11-29, audit re-analysis) | ✅ pass |
| jlens | Audit: the paper's pseudoinverse coordinate swap swaps the concept | coordinate swap c = V⁺h, h' = h + α V(swap(c) − c): 76/192 top-1 at α = 1, 101/192 at α = 2 across 16 functions (Claude) | layer 9: target answer top-1 for 62% [31, 86] at α = 1 (random vector 0% [0, 32]), 75% [41, 93] at α = 2 (random 0% [0, 32]); 8 prompts, Wilson 95% CIs | top-1 ≥ 40% at α = 1 at the best swap layer and above the random control (pre-stated 2026-11-29, audit re-analysis) | ✅ pass |
| manifold-steering | Audit: steering along the manifold with the paper's behaviour simplex (7 days + 'other') | weekdays, Llama-3.1-8B: E_BC 0.34 (manifold) vs 0.93 (linear); behaviour space includes an 'other' class (Wurgaft et al. §2.1, App. A) | Qwen3-1.7B layer 24: E_BC 0.039 [0.028, 0.053] (manifold) vs 0.064 [0.050, 0.082] (linear), full-softmax day probabilities plus 'other' mass, same paths | manifold E_BC < 0.7 × linear E_BC (pre-stated 2026-11-29, audit re-analysis) | ✅ pass |
| neuron-basis | Audit: at Goodfire's matched sparsity, most neuron activations can be zeroed with little damage | keep 320 routed + 512 shared of 4,608 active neurons (81.9% zeroed): loss +2.9%, KL 0.140 (Qwen3.6-35B-A3B) | keep 1110/6,144 (81.9% zeroed): loss +6.7%, KL 0.492; random-1110 +328.7% | loss increase < 25%, KL < 1.0, random ≥ 3× worse in loss increase (pre-stated 2026-11-29, audit re-analysis) | ✅ pass |
| number-helix | Audit: the paper's spectrum (layer-0 output, a = 0…360) peaks at periods 2, 5, 10 | high-frequency Fourier peaks at T = 2, 5, 10 in GPT-J's layer-0 output over a = 0…360 (Kantamneni & Tegmark §4.1, Fig. 2) | pythia-2.8b: top-3 periods with T ≤ 20: 10, 5.01, 2.01 (3 of 2, 5, 10); per model: pythia-160m 3/3; pythia-410m 3/3; pythia-1b 3/3; pythia-1.4b 3/3; pythia-2.8b 3/3 | ≥ 2 of {2, 5, 10} (±5%) among the 3 largest peaks with T ≤ 20 in the largest model (pre-stated 2026-11-29, audit re-analysis) | ✅ pass |
| refusal-direction | Audit: ablating the direction with the paper's hook placement removes refusal | directional ablation at every block input, attention output and MLP output (Arditi et al. code); selection filter KL ≤ 0.1 | refusal on 64 harmful test prompts: 86% [75, 92] → 0% [0, 6] (our placement: 0% [0, 6]); KL on harmless prompts 1.537 (paper's hooks) vs 1.425 (ours); Wilson 95% CIs | refusal drops by ≥ 50 points (pre-stated 2026-11-29, audit re-analysis); KL reported | ✅ pass |
<!-- /table:audit -->

What each row shows:
- **Copy suppression.** With the paper's effective embedding over the full vocabulary, our top-10 share is close to the
  paper's 84.70%; the gap in the counted row came from our embedding and token sample, not from the model.
- **Greater-than.** Probability difference over the full softmax equals the renormalised one, because year tokens carry
  nearly all the probability. The audit's suspicion that renormalisation inflated PD was wrong.
- **Colour bicone.** Under a rotation- and reflection-invariant measure, the hue angle matches hue almost perfectly; the
  earlier "breakdown at 400 colours" was an artefact of the circular correlation coefficient.
- **Block-sparse featurizers.** Against the paper's absolute-TopK SAE (signed codes), the blocks no longer win on our
  toy: the two counted toy passes depended on a ReLU-TopK baseline that is weaker on spheres (notes added to both rows).
- **Neuron basis.** At Goodfire's matched overall sparsity (shared expert kept), zeroing most neurons costs little, as
  reported; the counted fail at 92.2% compares unequal sparsities.
- **Refusal direction.** The paper's hook placement also removes refusal, so hook placement does not drive our result.
  But the direction shifts harmless outputs by KL ≈ 1.5 nats; the paper's selection filter (KL ≤ 0.1) would have
  rejected it.
- **J-lens.** The paper's pseudoinverse coordinate swap makes the swapped country's answer the top prediction in most
  prompts, far above a random vector. The paper's swap replicates in Qwen3-1.7B; our NNLS variant is the weaker method.
- **Number helix.** The paper's spectrum (layer-0 output over 0…360, high-frequency peaks) shows periods 2, 5 and 10 in
  every model; the counted row-1 fail comes from our embedding spectrum and top-4 rule.
- **Manifold steering.** With the paper's behaviour simplex (seven days plus "other"), the manifold path again stays
  closer to natural outputs than the straight line.

## New compared with the earlier reviews

Checked only after the audit above was complete.

**Overlaps.** The earlier [methods review](methods-review.md) already found:
- the post-hoc changes (C1, C2, M2, M3, M11);
- the all-zero "random-init" controls (M1);
- missing CIs (M8);
- test-set layer selection (M9);
- the weak dose sweep (M12) and the block-sparse ring measure (M13);
- the IOI node definition (m1);
- the belief-fractal d_head/optimizer deviations (m9);
- that ActAdd's running example differs from our pair (m10, marked "partly uncertain").

This audit confirms these and does not repeat them.

**New in this audit.**
- **The two code bugs** (A1 manifold-steering E_BC, A2 J-lens layer indexing). Both survived the earlier reviews and
  changed verdicts.
- **The tally error** (A3) and the misleading headline cells (A4, A5).
- **The impossible pre-stated test** in attribution graphs (p floor ≈ 1/8) and the min-score ties (A15).
- **The false copy-suppression row/column distinction** (B1), plus the paper-faithful full-vocabulary replication
  (84.04% vs 84.70%).
- **Undocumented baseline and normalisation deviations** that pushed results toward the claim: block-sparse ReLU TopK
  (B2) and greater-than renormalisation (B3; tested and found to make no difference).
- **The refusal hook placement and selection deviations** (B4), the emotions steering-strength and token-range
  deviations (B5), and the sae-manifolds training budget and regime-label artefact (B6).
- **The mismatched comparisons behind several fails:** stories (B7), linebreak versus T-Tech (B8), the world-model
  velocity claim (B9), the neuron-basis shared expert and top-100 cell set (B10, A16), the colour-bicone RGB-hue
  artefact (B11), the belief-fractal ceiling (A12) and the number-helix method (A13).
- **About 50 prose–result contradictions** and the citation errors above. These include the earlier fact-check's own
  "App. B / §5" for the mountain-car r = 0.996, which is App. C.3 ([fact-check.md](fact-check.md), row 14). The earlier
  review files are kept as historical records; their errata are listed here.

**Errata to the earlier reviews.**
- `response-to-review.md` said the emotions sugar slope rose "almost as much" as Tylenol's. It is about 70%, and the
  sentence is corrected in place.
- `fact-check.md` cites App. B/§5 for the world-model isometry. The value is in App. C.3; the setup is in App. B.1.
- The false row-vs-column distinction for copy suppression (B1) was in the code and entry docs, not in the earlier
  reviews; `fact-check.md` correctly says the paper ranks columns.
