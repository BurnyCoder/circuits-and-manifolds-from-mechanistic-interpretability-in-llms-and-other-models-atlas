# Experiment: attribution graphs on Gemma-2-2B (public Neuronpedia graphs)

Code [`src/atlas/entries/attribution_graphs.py`](../../../src/atlas/entries/attribution_graphs.py) · site data
`site/public/data/attribution-graphs.json` · page `#/entry/attribution-graphs` · fidelity 🔵 re-rendered from open
replications.

## Question

Do the open Gemma-2-2B attribution graphs (circuit-tracer + GemmaScope transcoders, hosted on Neuronpedia) show the two
structural patterns from the Biology paper ([Lindsey et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)):
two-hop factual recall through an intermediate concept, and language-independent features in the middle layers?

## Setup

- **Data source:** public featured graphs fetched read-only from Neuronpedia (`GET /api/graph/gemma-2-2b/{slug}`; we do
  not generate or upload graphs). Feature labels from `GET /api/feature/gemma-2-2b/{layer}-{source}/{index}`.
- **Pruning:** curated graphs keep their human-labelled supernodes; uncurated graphs keep the 30 features with the
  smallest influence (most important) score. Only 4 of the 9 graphs are curated (Dallas and the English, French and
  Chinese antonym graphs); Oakland, Shanghai, rabbit-habit, addition and Michael Jordan have no supernodes and are cut
  to their top-30 features with Neuronpedia auto-interp labels. An edge is kept if it is ≥ 5% of the strongest incoming
  edge of its target.
- **Two-hop test:** strength of the best positive path embedding → intermediate supernode → answer logit (the weakest
  edge along the path, a bottleneck score; Ameisen et al. use products) for the Dallas→Austin, Oakland, and Shanghai
  graphs.
- **Multilingual test:** Jaccard overlap of the features present in the pruned graphs of the English, French and
  Chinese antonym graphs, split into early (layers 0–7), middle (8–17) and late (18–25) bands. The bands are not
  thirds: the middle band spans 10 layers, the early and late bands 8 each. The published "20 of 27 features shared"
  (table above) counts features active on all three prompts; the Biology paper adds that only 10/27 appear in the
  pruned attribution graphs for all three, and our measure (presence in the pruned graph) corresponds to that 10/27
  figure in kind, not in feature set: their 27 are the features in curated multilingual supernodes, while our Jaccard
  covers every feature in the pruned graphs.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Two-hop factual recall goes through an intermediate concept | Dallas → Texas → Austin path plus a direct shortcut (Claude 3.5 Haiku) | positive embedding → intermediate → answer path in 3/3 public Gemma-2-2B graphs (Dallas, Oakland, Shanghai) | path present in all checked graphs (in ≥ 1 = partial) | ✅ pass (post-hoc: criteria written after three runs had moved this result from 0/3 to 3/3) · confirmatory re-test: ❌ fail |
| Multilingual circuits share language-independent features in the middle | 20 of 27 features active on all three prompts, 10 of 27 in all three pruned graphs; language-specific features early and late (Claude) | overlap of the features present in the 3 pruned graphs (Jaccard): early 0.06, middle 0.17, late 0.07; the 22 shared middle features sit on the adjective in all three languages (4), on the final position, where the answer is predicted (9), on the first token (5) or on mixed positions (4) (reported) | middle-layer overlap higher than both early and late | ✅ pass (post-hoc: criteria written after the runs had been seen) · confirmatory re-test: ✅ pass |
| Confirmatory: the two-hop path runs through the right intermediate | Dallas → Texas → Austin (Claude 3.5 Haiku); the path should not appear for a wrong intermediate | path specific to the intermediate (label-permutation p < 0.05) in 0/3 graphs (p: Dallas 0.122, Oakland 0.561, Shanghai 0.621); paths through wrong intermediates found in 0/9 checks | specific in all 3 graphs and wrong-intermediate paths in ≤ 1 of 9; partial if specific in 1–2 graphs (pre-stated 2026-11-28) | ❌ fail · ⚠ the test could not discriminate: with 8 labelled groups the Dallas graph's permutation p cannot fall below about 1/8 (Texas carries its strongest path), the bottleneck path score ties across groups in the other graphs, and none of the wrong-intermediate labels occurs in any graph |
| Confirmatory: middle-layer overlap is specific to the multilingual graphs | language-independent features concentrate in the middle layers (Claude) | middle-band Jaccard: multilingual 0.17 vs unrelated-graph control 0.03 (multilingual early 0.06, late 0.07) | middle > early and late, and ≥ control middle + 0.05; partial if one holds (pre-stated 2026-11-28) | ✅ pass · ⚠ the control graphs differ in template and task as well as language (and the Dallas graph is pruned at a different threshold), so the test cannot fully separate language-independent concepts from a shared template; the row-2 text shows where the shared features act (second audit) |
<!-- /table:replication -->

## Interpretation

Exploratory only; both rows are post-hoc. Three full runs moved the two-hop result from 0/3 to 1/3 to 3/3 while the
analysis code was being edited, and the criteria were written after the passing run. In two of the three graphs
(Oakland, Shanghai) there are no curated supernodes: the "intermediate" is any of the top-30 features whose
Neuronpedia auto-interp label contains "California" or "China" (e.g. a feature about news on economic or political
issues in China). The test accepts any positive path with up to one extra hop on each side and has no negative control,
so it is close to unfalsifiable as written. The multilingual comparison uses one graph per language and no null. These
are structural checks on graphs built by others, not interventions. Details: [methods review](../../reviews/methods-review.md), C1.

**Confirmatory tests (pre-stated 2026-11-28, commit `3090314`).** Two new rows test the same claims with controls.
- *Two-hop specificity fails.* Under a label-permutation null (1,000 random permutations of all feature-group labels),
  the correct-intermediate path is not stronger than the path through a randomly labelled group: see `label_null_p`
  in the summary values (none below 0.05). Wrong-intermediate labels produce no path (`wrong_paths_found` of
  `wrong_paths_total`), but entirely because none of those labels occurs in the graphs, so that half of the test cannot
  discriminate. The permutation half cannot either: the Dallas graph has 8 labelled groups, so p cannot fall below
  about 1/8 (and Texas carries the strongest path of all 8 groups), and in the other two graphs the bottleneck path
  score ties across groups that share an edge. Conclusion: in these graphs, positive multi-step paths from the city to the answer are common, and the
  path check cannot show that they run through the state or country concept. A real test needs interventions
  (inhibit the intermediate feature and check the answer), as in Lindsey et al.
- *Multilingual specificity passes.* The middle-band Jaccard of the three antonym graphs (`overlap_middle`) is well above
  that of three unrelated graphs (`overlap_ctrl_middle`) and above the multilingual early and late bands. With one
  graph per condition this is an existence check, not a population estimate. The control has confounds: the control
  graphs (Dallas, addition, Michael Jordan) differ in task and template as well as language, the Dallas graph is pruned
  at node_threshold 0.6 vs 0.7 for the others, and the middle band spans 10 layers vs 8 for the early and late bands.
  Where the shared features act (second audit, reported): of the `n_shared_middle` middle-band features shared by the
  three antonym graphs, `n_shared_middle_on_adjective` sit on the adjective (small / petit / 小) in all three,
  `n_shared_middle_final` on the final position, `n_shared_middle_first` on the first token and
  `n_shared_middle_other` on mixed positions. The final position is where the answer is predicted (where Lindsey et
  al.'s language-independent features act) but also the same quote token in all three prompts, so those features
  could be concept or template features. Only the adjective features are clearly on the concept word. (An earlier
  version of this report called all non-adjective positions "template tokens", and a later one called the final
  position "not template"; neither can be decided without a same-template, different-concept control.)

## Limitations

- No interventions (feature inhibition/injection) performed here.
- Until the second audit the label-permutation p-values were not exactly reproducible: nodes were grouped in Python set
  order, which depends on the per-process hash seed, so group order and the permutations changed between runs (Oakland
  0.574 → 0.554 → 0.588 at `cd88a13`, `3614d7d` and the first rerun of the second audit; all far above 0.05). Groups are
  now built in sorted order (an independent code review found the cause).
- Only 4 of the 9 graphs have human supernodes (Dallas; the antonym graphs have 5–7 each). For the two-hop test,
  Dallas uses the human supernode label "Texas"; Oakland and Shanghai (like the rabbit-habit, addition and Michael
  Jordan graphs) are cut to their top-30 features and use Neuronpedia's auto-interp labels (fixed outside this
  analysis).
- One graph per language and condition; no uncertainty across prompts.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `n_graphs` | 9 |
| `n_shared_middle` | 22 |
| `n_shared_middle_on_adjective` | 4 |
| `n_shared_middle_final` | 9 |
| `n_shared_middle_first` | 5 |
| `n_shared_middle_other` | 4 |
| `two_hop_found` | 3 |
| `two_hop_total` | 3 |
| `overlap_early` | 0.057634 |
| `overlap_middle` | 0.170543 |
| `overlap_late` | 0.071895 |
| `error_share_median` | 0.244004 |
| `two_hop_specific` | 0 |
| `wrong_paths_found` | 0 |
| `wrong_paths_total` | 9 |
| `label_null_p` | Dallas 0.122, Oakland 0.561, Shanghai 0.621 |
| `overlap_ctrl_early` | 0.022031 |
| `overlap_ctrl_middle` | 0.026738 |
| `overlap_ctrl_late` | 0.003003 |
<!-- /table:summary -->
