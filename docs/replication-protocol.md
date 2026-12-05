# Replication protocol

How every 🟢 *recomputed* entry turns a published claim into a verdict.

1. **Claim selection.** For each paper we pick its 2–5 central, testable claims (usually the ones in the abstract or in
   a headline figure), written as one sentence each.
2. **Pre-stated criterion.** For each claim we write down, before running, the published value, our metric, the
   control or baseline, and a pass criterion. All of this goes in [`reports/planned-runs.md`](../reports/planned-runs.md),
   meant to be committed before the run. The methods review found several exceptions (criteria or analyses changed
   after full runs, or committed minutes after a run started); see step 6 and the post-review section of
   `planned-runs.md`. Criteria are deliberately coarse ("> 2× the control",
   "≥ 8 of 10 neurons") because our models, prompts and sample sizes differ from the papers'. They test whether the
   *phenomenon* holds, not whether a decimal matches.
3. **Controls.** Causal claims get a matched random control where one is natural: random heads of the same count,
   random directions of the same norm, shuffled labels, or a random-initialised model. Probe claims get a random-init
   or shuffled-label baseline. Exceptions without a control: stories-in-space row 1 (probe), the induction
   previous-token ablation and the IOI negative-name-mover DLA (first independent audit, 2026-11-28/29). The second audit
   (2026-11-29) adds: copy-suppression row 3 (a causal claim; a control token appears only in its confirmatory row),
   emotions row 2 (arousal correlation, no null), linebreak row 3 (early-layer ratio), grokking rows 2–3 and number-helix
   row 1 (spectral counts). The third audit (2026-12-05) adds: emotions row 3 (dose slopes; sugar appears only in its
   confirmatory row), calendar row 2 (SAE reconstruction), linebreak row 2 (variance held by 6 PCs) and sae-features
   row 2 (steering lift, post-hoc).
4. **Uncertainty.** Where a row reports a CI, rates carry Wilson 95% intervals (`atlas.common.stats.wilson_ci` /
   `rate_str`), and means, R² values and differences carry 95% percentile-bootstrap CIs over the independent unit:
   prompts, steering paths (clustered by source prompt), documents, stories, games, rollouts, or seeds × instances
   (`bootstrap_ci`, `group_bootstrap`). Resamples are 2,000, except the world-model CIs (200 over rollouts). About a
   third of all rows carry a CI. Many single-number rows (rates, means, R², spectral counts) report point values only;
   entries without CIs are also listed in
   [`reports/reviews/response-to-review.md`](../reports/reviews/response-to-review.md) (M8). Rows marked **CI rule**
   pass only if the whole CI meets the threshold, fail if the whole CI misses it, and are partial (inconclusive)
   otherwise.
5. **Smoke test, then full run.** `--quick` runs find bugs. Bugs found in quick mode are fixed and logged in
   `reports/experiments/learnings.md`. A criterion should never change after results for that claim have been seen.
   Fixes of demonstrable bugs that do not depend on the outcome (tokenization, attention sinks, leakage, memory) are
   dated amendments.
6. **Verdict.**
   - ✅ pass: the criterion holds.
   - 🟡 partial: the module's pre-stated sub-criterion holds only in part.
   - ❌ fail: the criterion does not hold.
   - n/a: the claim could not be tested.
   - **post-hoc** (a flag, not a verdict): the metric, layer, selection rule or criterion behind the row was defined or
     changed after results for that claim had been seen, or no criterion was ever pre-stated. Post-hoc rows keep their
     pass/partial/fail label and are shown everywhere with the reason, but they are excluded from the pre-stated tally.
     The list is [`src/atlas/common/post_hoc.py`](../src/atlas/common/post_hoc.py).

   - **Confirmatory rows** (claim text starts with "Confirmatory:"): a new pre-stated test of a claim whose earlier
     row was weak, post-hoc or noisy, written into `planned-runs.md` before it ran (review follow-ups, 2026-11-28:
     commit `3090314`, pushed before its runs; the J-lens test in `8d1376e`, committed before its run but pushed only
     after it, per the local reflog of `origin`). Where the earlier analysis had already seen the data, the confirmatory test uses
     fresh data (new documents, stories, prompts or seeds) or a new control. These rows count in the tally; the
     earlier rows keep their own verdicts and flags.

   Verdicts appear on each entry page, on the Replications page, in `results/<slug>/replication.json`, and in the
   README scoreboard.
7. **Fidelity labels.**
   - 🟢 *recomputed*: our code, open model, our numbers.
   - 🔵 *open replication*: a closed-model finding re-tested on an open model, by us (linebreak, emotions, J-lens) or by
     others and re-rendered (public Neuronpedia graphs).
   - 🟠 *redrawn*: findings we could not recompute, re-drawn or simulated from the paper's published numbers and
     labelled as such: closed models (Claude), and open models too large for an 8 GB GPU (Evo 2 7B; the 7–8B
     persona-vector models).

## Known threats to validity

- Our prompts/datasets are re-created in the papers' style, not the original files (unless noted), so absolute numbers
  differ.
- Smaller models than the papers' (8 GB GPU): a failure on a 1.7B model is not a refutation of a 70B result.
- Single seeds for pretrained-model analyses (no training randomness). Of the trained-here models, grokking uses
  3 seeds here + 11 companion runs, sae-manifolds 6 extra seeds per k (confirmatory rows) and the BSF toy 3 seeds;
  belief-fractal and world-model use one.
- In the original rows, verdict layers are often the argmax of held-out R² over all layers, with the control read at
  that layer; margins of a few hundredths (e.g. linebreak claim 1: 0.747 vs 0.70; claim 3 fails by 0.004) are within
  noise. The confirmatory linebreak and stories rows choose the layer on validation groups of fresh data instead.
- Several claims per entry and many entries: we do not correct for multiple comparisons. Verdicts are descriptive
  replication checks, not hypothesis tests with a family-wise error guarantee.
- Best-of-several selection without correction (first independent audit, 2026-11-28/29): calendar causal row (7 layers),
  J-lens swap rows (best of 6 swap layers; a rule in the code from its first commit, and the only layer that reaches the
  partial bar), manifold-steering rows 1–2 (best layer ratio), number-helix patching row (4
  layers), calculator-probes rows 1–2 (layer chosen by a statistic that favours the hypothesis), linebreak and stories
  row 1 (layer chosen on the test set). The confirmatory rows fix this for linebreak and stories.
- Criterion sensitivity: some pre-stated tests could not have detected the claimed effect, could not fail, or test less
  than their claim says. Examples:
  - belief-fractal: unattainable once the untrained control reached R² 0.932 (a pass needed ≥ 1.23);
  - number-helix row 1: a global top-4 that counts low-frequency periods;
  - the attribution-graph label-permutation null: a p floor of about 1/8 in the Dallas graph;
  - the block-sparse shuffled-orientation null: cannot fail by construction;
  - the calendar cyclic-order score: 1.0 for any monotone angular order, open arcs included, so it cannot tell a circle
    from an ordered arc (second audit; see the circularity audit row);
  - the Othello random-direction control: leaves the mean error unchanged, so it is nearly uninformative;
  - copy-suppression row 3: L10H7's direct effect is negative on most control tokens too;
  - copy-suppression confirmatory row: the control token is filtered by token id, so in 4 of the 9 failing prompts it
    is the prompt's own word in another form (third audit; see the word-level audit row);
  - sae-manifolds rows 2 and 4: the regime rule cannot register shattering by many atoms that each cover < 10% of rows
    (third audit);
  - number-helix row 2: the shuffled control overfits (CV R² −0.107), so its partial bar holds for almost any fit;
  - calendar causal row: the random-plane control never produces the target, so the partial bar reduces to
    "> 20% at some layer";
  - grokking-runs H2: a ratio over excluded losses below 1.5e-4 in 7 of 11 seeds (ill-conditioned).

  The refusal distinct-3 check was at ceiling (1.00 vs 1.00). It can fail on repetition loops, but it cannot detect
  non-repetitive incoherence. These cases carry notes in the verdict tables. A fail there is not evidence against the
  paper, and a pass there is weaker evidence than it looks.
- Clustered samples treated as independent: ActAdd's and SAE-features' Wilson intervals count completions from only
  three prompts as independent, so they are too narrow. The IOI CIs (320 prompts from 8 templates) and the greater-than CI
  (1,164 prompts = 97 start years × 12 nouns) are over prompts. The second audit adds template- and year-clustered CIs
  next to them (reported).
- Coarse permutation nulls: emotions (20 permutations), block-sparse (50) and calculator-probes (200, so p ≥ 1/201).
