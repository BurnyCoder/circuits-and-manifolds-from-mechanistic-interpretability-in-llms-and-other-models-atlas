# Independent audit #3 (2026-12-05)

Status: complete. The pre-registered changes are in [`../planned-runs.md`](../planned-runs.md), section "Independent
audit #3" and its addendum, both pushed before the rerun. Branch `audit/independent-3-2026-12-05`, base `1964b43`.

## Summary

The audit asked three questions:

1. Do the results follow from the code and the data?
2. Do the verdicts follow the pre-stated criteria?
3. Are the claims about the literature right and cited?

It did not use the earlier reviews as evidence. It used no GPU and reran one entry on the CPU.

- **No error found invalidates a counted verdict.** The counted tally is unchanged: 76 pre-stated rows (50 pass /
  12 partial / 14 fail). There are now 108 rows, 32 of them post-hoc. The only new row is a post-hoc re-analysis.
- **Most important finding: a flawed control.**
  - The copy-suppression confirmatory row (counted, partial 15/24) picks its control token by token id.
  - So in 4 of the 9 failing prompts, the control is the prompt's own word in another form: `' Alice'` when the prompt
    begins "Alice", `' King'` for "king", and the plurals `' doors'` and `' passwords'`.
  - With a word-level control, pre-stated before the rerun, the copy falls below the control on 19 of 24 prompts. That
    is 79% (Wilson 95% CI 60–91%): a pass as a point estimate, but the interval includes values below the 75% bar.
  - The counted row keeps its pre-stated control and its partial verdict. The new row is shown but not counted.
- **Two audits compared the wrong copy-suppression QK statistic.**
  - The authors' notebook prints 95.72% as the share of rows whose diagonal is among the row's top 10. It prints 71.24%
    for the share where the diagonal is the row maximum.
  - §3.2's text calls the 95.72% "the largest in their respective rows".
  - Like for like, ours is 80.3% vs 71.24% (diagonal-max) and 97.4% vs 95.72% (top 10).
  - The same notebook shows that the published §3.1–3.2 numbers come from the self-attention effective embedding, not
    from the App. I text's attention-ablated definition. The second audit had this the wrong way round.
- **Four pre-stated rules turned out to be insensitive.** Each is now disclosed in a note on its row; no verdict
  changes:
  - the sae-manifolds regime rule cannot register fine shattering;
  - the number-helix shuffled control overfits;
  - the calendar random-plane control never fires;
  - the grokking-runs H2 ratio is ill-conditioned.
- **Stored wording was wrong in places; no number changed.**
  - 35 criterion strings in 21 entries left out the pre-stated partial clause (the code always applied it); 34 were
    patched without a rerun, and copy suppression's came with its rerun.
  - 13 published strings misdescribed their source.
  - One list was printed as a Python repr.
  - The site templates rounded twice, which put five displayed values one unit off.
- **Text errors outside the result rows:**
  - three overstated novelty claims;
  - two wrong citations in the Methods glossary;
  - evidence labels that followed two definitions;
  - three wrong model specs;
  - four presentation problems on the redraw pages, the worst being a line joining five separate data points;
  - in the literature and state-of-the-art reviews, about 150 problems in about 1,500 claims, about 15 of them outright
    errors and none a wrong headline number.

All of these are corrected, with sources linked. The verdict and label changes are listed in the generated tables
below.

## Scope and method

- **Code and data.**
  - I read every entry module, `common/stats.py`, `common/geometry.py`, the stored
    `results/<slug>/{metrics,replication}.json` and the site data.
  - In two passes over all 107 stored rows, I re-derived each verdict from its code and its stored numbers, and checked
    each `ours` string against `metrics.json`.
- **Sources.**
  - For each entry I read the primary paper in full, and the released code where it exists.
  - For the literature and SoTA reviews, the redraw pages, the README, the docs and the site, read-only fact-check
    agents with web access each took a disjoint slice. Each returned a ledger of file:line, claim, verdict, source and
    section.
  - I re-checked every ledger item against the code line, the stored JSON or the source before editing. Items I
    rejected are listed below.
- **Reruns.** CPU only:
  `CUDA_VISIBLE_DEVICES="" uv run python -m atlas.run --entries copy_suppression --device cpu`.
  - The rule was to rerun only entries that take under about 30 minutes on the CPU.
  - No fix needed a heavier rerun, so no row is waiting for a GPU.
- **Policy.**
  - Every change was pre-registered before the rerun.
  - No figure, visualization or table was removed. The redraw edits added 136 lines and removed 30 across three viz
    files, and every data point was kept.
  - Old values are kept in the generated tables.

## Checks that found no problem

- **Tally.** Before the audit there were 107 rows: 76 pre-stated (50 pass / 12 partial / 14 fail) and 31 post-hoc.
  About a third of rows carry a CI.
- **Statistics helpers.**
  - Wilson interval.
  - Percentile and cluster bootstrap.
  - Permutation p with the +1 correction ([Phipson & Smyth 2010](https://arxiv.org/abs/1603.05766)).
  - Exact cyclic-order p = 2n/n!.
  - Jammalamadaka circular correlation ([Jammalamadaka & SenGupta 2001](https://doi.org/10.1142/4031)).
- **Metric definitions.**
  - Hanna et al.'s probability difference (`greater_than.py`).
  - KL(base‖ablated) (`refusal_direction.py`).
  - The Bhattacharyya distance to the nearest manifold point (`manifold_steering.py`).
- **Verdict logic.**
  - Every stored verdict follows from its code and stored numbers.
  - No threshold, inequality or layer-index error. In transformers 5.24, `hidden_states[i]` is the input to block i,
    and the J-lens is applied to `hidden_states[ℓ + 1]`, as it was fitted.
- **Templates.** Every `{{template}}` in the 25 data-backed pages resolves.
- **Pre-registration timing.**
  - Commit `3090314` was pushed before its runs.
  - The J-lens confirmatory test was committed before its run but pushed after it (already disclosed).
  - All rerun entries record `src_dirty_at_start = false`.
- **Cross-cutting facts confirmed exactly:**
  - library versions against `uv.lock` and `package-lock.json`;
  - install commands and repository paths;
  - the "how it works" data flow;
  - every number in the README's plain-language section;
  - the Hugging Face model cards and collection.

## Findings

Severity codes:

- **V**: affects how a verdict should be read.
- **F**: factual error in a label or text.
- **M**: undisclosed analysis detail or minor methods issue.

### V: verdict interpretation

| # | Where | Finding | Evidence | Fix |
|---|---|---|---|---|
| V1 | copy-suppression, confirmatory row (counted, partial) | The control token is the most probable next token whose *token id* is not in the prompt, so a prompt word in another tokenization, case or number passes the filter. L10H7 also attends to "Alice", so `' Alice'` is itself a copied word. | 4 of the 9 failing prompts (stored `examples`); the token-id filter in `copy_suppression.py` | Note on the counted row. Pre-registered post-hoc re-analysis with a word-level control (`word_level_control`, tested): 19/24 = 79% [60, 91], pass, not counted. The control changes on 5 prompts. CPU rerun. |
| V2 | copy-suppression, row 2 and the full-vocabulary audit row | The published "95.72% diagonal-max" is the notebook's top-10 rate; its diagonal-max rate is 71.24%. | Printed outputs of the authors' [`section_41_42.ipynb`](https://github.com/callummcdougall/SERI-MATS-2023-Streamlit-pages/blob/main/transformer_lens/rs/callum2/ov_qk_circuits/section_41_42.ipynb) | `published` strings state both. QK top-10 now reported: 96.2% on 5,000 tokens; 97.4% / 98.7% on the full vocabulary for the two variants. Row 2's criterion (ours: > 50% diagonal-max) is unchanged. |
| V3 | sae-manifolds rows 2 and 4 (row 4 counted, fail) | The regime rule counts shattering only if more than k_i + 2 atoms each fire on ≥ 10% of rows, so fine tiling reads as capture. Shattering is 0% at every k. Row 2's restated thresholds were never written down. | Regime rule in `sae_manifolds.py`; stored per-k shares | Note on both rows. Disclosed in planned-runs and the page's limitations. The fail may reflect the rule rather than the SAE. |
| V4 | number-helix row 2 (partial) | The shuffled-helix control has a cross-validated R² of −0.107, so "≥ 0.1 above shuffled" holds for almost any fit with R² > 0. | Stored `metrics.json` | Note. |
| V5 | calendar-circles causal row (partial) | The random-plane control never produces the target answer (0% at all 7 layers; it moves up to 7% of answers to another day). The partial rule therefore reduces to "> 20% at some layer". | Stored per-layer rates | Note. |
| V6 | grokking-runs H1, H2 (post-hoc) | H1 has an unstated rule: a seed counts if its test loss never drops (never applied). The H2 ratio divides by an excluded loss that is below 1.5e-4 in 7 of 11 seeds. | Companion `ckpt_metrics.npz` | Note and disclosure. The rise itself is large: 5.5–14.5 nats at t2, vs ln 113 = 4.73. |

### F: factual errors in labels and text

| # | Where | Finding | Fix |
|---|---|---|---|
| F1 | `criterion` strings of 21 entries | 35 strings left out the pre-stated partial clause; the code applied it. The calculator row printed `hits [2]`. | Fixed in the code; stored rows patched (generated label table below). |
| F2 | `published` strings of 11 entries | 13 strings misdescribed their source. Examples: IOI's §4.1 tests completeness, not a whole-circuit knockout. Greater-than's 89.5% is stated relative to the unpatched PD (72.7/81.7 = 89.0%). Othello's 99.0% is at x4, the residual stream after 4 layers. Kantamneni & Tegmark's Fig. 2 is GPT-J's layer-0 output, not its embeddings. The J-lens 76/192 is top-1 over 12 swap pairs × 16 functions. | Fixed in the code; 13 exact-match patches (label table below). |
| F3 | site data | `site/public/data/*.json` stored the template summary at 4 decimals, and the page rounded again. Five shown values were one unit off: IOI 90.6 vs 90.7, neuron-basis 34.2 vs 34.1 and 328.8 vs 328.7, refusal 6.2 vs 6.3, induction 0.924 vs 0.925. | `write_entry` writes 6 digits; site summaries resynced from `metrics.json`; test added. |
| F4 | README | Overstated novelty claims. Emotion vectors and steering in small open models already exist: [Jeong 2026](https://arxiv.org/abs/2604.04064) (9 models of 124M–3B) and [Venkatesh 2026](https://arxiv.org/abs/2605.05653). Cross-size sinusoidal number probes exist ([Kadlčík et al. 2025](https://arxiv.org/abs/2506.08966)), as do counting probes on small models (T-Tech). The ericzhou12 replication uses a different keep rule. Other errors: "computed exactly as the paper's code does" (copy suppression); filters by model and by evidence, which do not exist; 25 GB of disk (39 GB measured); Node ≥ 22 (vitest needs 22.12+); "regenerates every number". | Each claim narrowed and cited; facts corrected. |
| F5 | Methods glossary | Ablation was cited to Wang et al. "§4"; mean ablation is defined in §2.1. DLA was sourced only to Elhage et al., whose framework has the decomposition but not the term ([Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) defines it). Steering as a "difference of means" was cited to ActAdd, which uses one prompt pair; the mean difference is CAA's ([Panickssery et al. 2023](https://arxiv.org/abs/2312.06681)). The SAE formula lacked its biases ([Bricken et al. 2023](https://transformer-circuits.pub/2023/monosemantic-features)). Steering along vs across a manifold comes from [Wurgaft et al. 2026](https://arxiv.org/abs/2605.05115). | Corrected; a second source is shown where needed. |
| F6 | evidence labels | `types.ts` defines the label as the original work's evidence, but some pages labelled our own run's evidence. Grokking, copy suppression, both linebreak pages and three Claude redraws have both correlational and interventional evidence in their papers, so they are now `mixed`. | 8 labels changed. The entry tag now says "evidence (original work)". |
| F7 | model specs and metadata | attn-only-2l "~4M": TransformerLens counts 2.1M non-embedding parameters (~52M with embeddings). FLUX VAE "see paper": 83.8M ([HF](https://huggingface.co/diffusers/FLUX.1-vae)). Qwen3-1.7B was listed for attribution graphs, which use Gemma-2-2B. The entry footer named the wrong module for two entries. Copy suppression is a MATS project, so it belongs in the Redwood / MATS collection. | Corrected. |
| F8 | redraw pages | The blackmail rates were joined by a line, implying a curve; they are five points from one scenario at ±0.05. One J-lens chart mixed four metrics. Some prompts were paraphrases shown as quotes. The phylogeny caption claimed something the page's own toy does not show: at k = 6, r(tree, along-manifold) = 0.66 vs r(tree, straight-line) = 0.69. | Markers-only chart. J-lens bars split by metric, all 8 bars kept, with Haiku 4.5 and Opus 4.5 added from the paper. Prompts flagged as exact or paraphrased. Caption states what the toy shows. Open item: redesign the toy. |
| F9 | report and page prose | See the list after this table. | Corrected in place. |
| F10 | literature and SoTA reviews | About 150 problems in about 1,500 claims, about 15 of them outright errors. Examples: Kantamneni & Tegmark do release code ([subhashk01/LLM-addition](https://github.com/subhashk01/LLM-addition)). Engels et al. cluster at Mistral layer 8 only. The absorption example is "starts with S". Neuronpedia hosts J-lenses for Qwen2.5-7B-Instruct and GPT-OSS-20B. The SoTA novelty statement left out ARENA, the Neuronpedia Interpretability Explorer and Barez et al. 2611.08438. | Applied after re-verification; see "Literature and SoTA reviews" below. |
| F11 | quote policy | Two pages (neuron-basis, linebreak-manifold) had a second verbatim excerpt, against the one-quote-per-entry rule. Three quotes lacked a location. | Paraphrased; `where:` added. |

F9 covers these prose corrections:

- Stale p values: the sugar difference was called "not significant", but the sign-flip p is 0.027.
- "18 confirmatory tests" should be 19.
- The belief-fractal criterion was "near its ceiling"; it is unattainable (random-init R² is 0.932).
- Manifold-steering ranges; "nothing worked" (it is ≤ 7%).
- Othello: residual-stream index vs block index.
- Calendar: Fig. 1 vs Fig. 15.
- Pythia's checkpoint schedule is fixed by [Biderman et al. 2023](https://arxiv.org/abs/2304.01373).
- The grokking optimiser source is
  [progress-measures-paper `transformers.py` L470–471](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/main/transformers.py#L470-L471).
  The previously cited `neelnanda-io/Grokking` has no such file.
- Lucent PR #51 (closed, not merged) states TensorFlow LRN parameters and converts them to PyTorch's convention
  (`size 10, α = 1e-3, k = 2`).
- The stories RSA comparison is between the behaviour and activation manifolds, not "UMAP and PCA"
  ([Kriegeskorte et al. 2008](https://doi.org/10.3389/neuro.06.004.2008)).
- SimpleStories authors: Finke et al., [arXiv 2504.09184](https://arxiv.org/abs/2504.09184).

### M: undisclosed analysis details and minor methods issues

| # | Where | Detail | Fix |
|---|---|---|---|
| M1 | 10 rows | Undisclosed analysis details, listed in the "Documentation corrections" table of planned-runs and after this table. | Documented; threats updated in [`docs/replication-protocol.md`](../../docs/replication-protocol.md). |
| M2 | J-lens audit row (post-hoc) | A partial branch that was never pre-stated and never fired. | Removed; no verdict can change. |
| M3 | J-lens swap rows | Our swap edits one position at one layer; the paper clamps the swapped vector at every position across a band of layers. | Disclosed on the page and in the experiment report. |
| M4 | protocol | Four more rows have no control: emotions row 3, calendar row 2, linebreak row 2, sae-features row 2. | Listed in the protocol. |
| M5 | copy-suppression memory | The CPU rerun ran out of commit memory on a full [5,000 × 50,257] block; other processes on the machine held most of it. | OV ranks computed in chunks. A test shows the chunked ranks equal the one-block ranks. |

The M1 details:

- the colour-bicone hue subset;
- the grokking 2% cluster threshold;
- induction "total rise" is the peak minus the step-0 score;
- J-lens swap rates count the prompt the unswapped model already gets wrong;
- the neuron-basis CI is over consecutive, not independent, chunks;
- linebreak per-count means have no noise floor;
- attribution-graph supernodes are curated for Dallas only, with live auto-interp labels elsewhere;
- the calculator split is by prompt, so 57 of 294 test prompts share a pair with training (28 of them identical).

## Generated tables

### Verdict rows added (generated)

<!-- table:audit -->
| Entry | Audit re-analysis | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|---|
| copy-suppression | Audit: L10H7 suppresses the copied token below a word-level control token | copy suppression lowers the logit of tokens that appear earlier in the context (McDougall et al.) | direct effect lower on the copied token than on the word-level control (most probable next token whose word form, ignoring case, leading space and a plural 's', is not in the prompt) on 79% [60, 91] of 24 prompts (token-id control: 15/24; the control changes on 5 prompts); negative on 100% [86, 100] (Wilson 95% CIs) | both ≥ 75% of the 24 prompts; partial if one holds (as the confirmatory row; pre-stated 2026-12-05, third audit) | ✅ pass |
<!-- /table:audit -->

### Changes to existing rows since `1964b43` (generated)

This table lists value and verdict changes. Copy suppression was the only rerun, and none of the numbers it shares with
the earlier run changed. The rows listed here gain newly reported statistics (QK top-10) or corrected list formatting.

<!-- table:audit-changes -->
| Entry | Row | Before the audit (`1964b43`) | After the audit (`77baf73`) | Verdict |
|---|---|---|---|---|
| calculator-probes | Confirmatory: base-10 periods stand out at a fixed layer with an R² floor and nulls | pythia-2.8b layer 21 (⌊2n/3⌋), split by unordered pair: top-8 peaks with R² > 0.05: 2, 10, 71, 39, 150, 43, 44, 64; base-10 hits 2, 10 (R²(5) -0.01, R²(10) 0.09); label-permutation p 0.005, random-period-set p 0.0318. Other models: pythia-410m L16: hits none; pythia-1.4b L16: hits [2] | pythia-2.8b layer 21 (⌊2n/3⌋), split by unordered pair: top-8 peaks with R² > 0.05: 2, 10, 71, 39, 150, 43, 44, 64; base-10 hits 2, 10 (R²(5) -0.01, R²(10) 0.09); label-permutation p 0.005, random-period-set p 0.0318. Other models: pythia-410m L16: hits none; pythia-1.4b L16: hits 2 | partial (unchanged) |
| copy-suppression | L10H7's QK circuit attends to tokens that are being predicted | 85.6% diagonal-max over 5000 tokens | 85.6% diagonal-max over 5000 tokens; 96.2% among the row's top 10 (reported) | pass (unchanged) |
| copy-suppression | Audit: the paper's OV statistic over the full vocabulary | effective embedding W_E + layer-0 self-attention + MLP0 (no position; a variant some of the paper's scripts use), all 50257 tokens: OV 84.04% top-10, 98.80% bottom 5%; QK diagonal-max 80.26%. With the paper's App. I definition (W_E + MLP0, attention ablated; reported): OV 92.59% top-10, 99.46% bottom 5%; QK 85.09% | effective embedding W_E + layer-0 self-attention + MLP0 (no position; the variant of the authors' notebook that produced §3.1–3.2), all 50257 tokens: OV 84.04% top-10, 98.80% bottom 5%; QK diagonal-max 80.26%, top-10 97.40%. With the App. I text's definition (W_E + MLP0, attention ablated; reported): OV 92.59% top-10, 99.46% bottom 5%; QK diagonal-max 85.09%, top-10 98.66% | pass (post-hoc) (unchanged) |
<!-- /table:audit-changes -->

### Label patches since `1964b43` (generated)

This table lists every `published`, `criterion` and `note` edit in rows that existed at the base:

- the label patches made without rerunning;
- the notes this audit added;
- the copy-suppression wording that came with its rerun.

<!-- table:audit-labels -->
| Entry | Row | Field | Before (`1964b43`) | After |
|---|---|---|---|---|
| actadd | Adding a 'weddings' vector steers the topic | criterion | c = 4 rate ≥ 50% and ≥ 30 points above both the unsteered and random-vector rates | c = 4 rate ≥ 50% and ≥ 30 points above both the unsteered and random-vector rates (≥ 15 points above both = partial) |
| attribution-graphs | Two-hop factual recall goes through an intermediate concept | criterion | path present in all checked graphs | path present in all checked graphs (in ≥ 1 = partial) |
| belief-fractal | Belief states are linearly decodable from the final residual stream | criterion | R² ≥ 0.9 and ≥ 0.3 above the random-init control | R² ≥ 0.9 and ≥ 0.3 above the random-init control (≥ 0.2 above = partial) |
| belief-fractal | The model approaches the optimal predictor | published | validation loss near the theoretical optimum (Fig. S2) | validation loss, normalized to the optimum, falls as the regression MSE falls (Fig. S2); the paper states no final excess loss |
| block-sparse-featurizers | Blocks capture multi-dimensional concepts that single-direction SAEs fragment | criterion | BSF median ≥ 0.8 and ≥ 0.2 above the SAE | BSF median ≥ 0.8 and ≥ 0.2 above the SAE (BSF > SAE = partial) |
| block-sparse-featurizers | InceptionV1 curve responses form an orientation ring described by a few harmonics | criterion | harmonics 1–3 ≥ 50% and above the null's 95th percentile | harmonics 1–3 ≥ 50% and above the null's 95th percentile (above the null only = partial) |
| calculator-probes | Addition results are encoded on base-10 circles (T = 2, 5, 10, …) | criterion | ≥ 3 base-10 periods in the top 8 and R²(T=10) ≥ neighbours + 0.1 | ≥ 3 base-10 periods in the top 8 and R²(T=10) ≥ neighbours + 0.1 (≥ 2 in the top 8 = partial) |
| calculator-probes | Base-10 periods stand out as peaks (amendment: peak score, removes the long-period magnitude trend) | criterion | ≥ 3 base-10 periods among the top-8 peaks and R²(T=10) ≥ neighbours + 0.1 (same thresholds) | ≥ 3 base-10 periods among the top-8 peaks and R²(T=10) ≥ neighbours + 0.1 (≥ 2 among the top-8 peaks = partial; same thresholds) |
| calendar-circles | Days and months are arranged in cyclic order (GPT-2 small, layer 7) | criterion | both p < 0.05 and control false-positive rate ≤ 10% | both p < 0.05 and control false-positive rate ≤ 10% (only one of days/months = partial) |
| calendar-circles | The circle is causally used for day arithmetic (Qwen3-1.7B) | published | circular-probe patching shifts the answer in Mistral 7B / Llama 3 8B (§5) | circular-probe patching shifts the logit difference toward the target in Mistral 7B / Llama 3 8B (§5, Fig. 6); the paper reports no success rate |
| calendar-circles | The circle is causally used for day arithmetic (Qwen3-1.7B) | criterion | some layer reaches ≥ 50% success with its random-plane control ≤ 20% (every layer checked) | some layer reaches ≥ 50% success with its random-plane control ≤ 20% (every layer checked; some layer's success > its random plane + 20 points = partial) |
| calendar-circles | The circle is causally used for day arithmetic (Qwen3-1.7B) | note |  | the random-plane control never produces the target answer (0% at all 7 layers), so the partial rule ('success > random plane + 20 points') reduces to 'success above 20% at some layer' (third audit) |
| colour-bicone | Solid colors occupy a 3-D subspace of the FLUX VAE latent | published | first three PCs explain essentially 100% of variance (Pach et al. 2026, §3.2) | first three PCs "account for 100% of the variance" (Pach et al. 2026, §3.2) |
| colour-bicone | The subspace is HSL-like: lightness axis, hue angle, saturation radius | criterion | all three ≥ 0.8 | all three ≥ 0.8 (lightness and hue only = partial) |
| copy-suppression | L10H7's QK circuit attends to tokens that are being predicted | published | 95.72% of rows have the diagonal as maximum | diagonal is the row maximum for 71.24% of tokens and among the row's top 10 for 95.72% (all tokens; authors' notebook; §3.2 calls the 95.72% 'the largest in their respective rows') |
| copy-suppression | L10H7's QK circuit attends to tokens that are being predicted | criterion | > 50% diagonal-max | > 50% diagonal-max (20–50% = partial) |
| copy-suppression | Confirmatory: L10H7 suppresses the copied token specifically | note |  | the control is filtered by token id, so in 4 of the 9 failing prompts it is a prompt word in another form (' Alice' for 'Alice', ' King' for 'king', plurals ' doors' and ' passwords'); see the word-level audit row (third audit) |
| copy-suppression | Audit: the paper's OV statistic over the full vocabulary | published | 84.70% diagonal among 10 most negative, 98.86% in bottom 5% (OV, §3.1); 95.72% QK diagonal-max (§3.2) | 84.70% diagonal among 10 most negative, 98.86% in bottom 5% (OV, §3.1); QK diagonal the row maximum for 71.24%, among the top 10 for 95.72% (§3.2 text: 'the largest'; authors' notebook) |
| curve-detectors | Curve neurons are tuned to one orientation | published | each curve detector responds to curves in a narrow orientation band (radial tuning curves) | each curve detector has a Gaussian-like bump around one preferred orientation (Joint Tuning Curves) |
| curve-detectors | Curve neurons prefer curves to straight lines | criterion | ≥ 8 of 10 | ≥ 8 of 10 (≥ 5 = partial) |
| emotions | The main axis of emotion space is valence | criterion | \|r\| ≥ 0.6 and above the shuffled-label 95th percentile | \|r\| ≥ 0.6 and above the shuffled-label 95th percentile (above the 95th percentile only = partial) |
| emotions | The second axis is arousal | criterion | \|r\| ≥ 0.4 | \|r\| ≥ 0.4 (≥ 0.25 = partial) |
| emotions | Steering with emotion vectors shifts preferences | criterion | blissful > baseline > hostile, each by ≥ 0.05, with \|random − baseline\| < 0.05 | blissful > baseline > hostile, each by ≥ 0.05, with \|random − baseline\| < 0.05 (ordering only = partial) |
| greater-than | The identified heads + MLPs 8–11 carry the computation | published | patching the circuit with '01' activations destroys PD; circuit alone keeps 89.5% (72.7 of 81.7 points) | patching the circuit with '01' activations destroys PD; circuit-only PD 72.7%, stated as 89.5% of the unpatched PD (§3.2; 72.7/81.7 = 89.0%) |
| greater-than | The identified heads + MLPs 8–11 carry the computation | criterion | patching heads+MLPs drops PD below 30% of full, and circuit-only keeps ≥ 60% of full | patching heads+MLPs drops PD below 30% of full, and circuit-only keeps ≥ 60% of full (first condition only = partial) |
| grokking-runs | Excluded loss rises during circuit formation (progress measure; companion H2, cross-check) | note |  | the ratio is ill-conditioned: the excluded loss at t1 is below 1.5e-4 in 7 of 11 seeds (ratios up to 7.9e5×); the seed with the largest t1 value (0.81) has ratio 12.6. The rise itself is large: 5.5–14.5 nats at t2 in every seed, above uniform guessing (ln 113 = 4.73) |
| induction-heads | A 2-layer attention-only model forms induction heads in layer 1 | published | Induction heads need ≥2 layers (Elhage et al. 2021); score defined by Olsson et al. 2022 | Induction heads need ≥2 layers (Elhage et al. 2021); prefix-matching score of Olsson et al. 2022 (their definition also requires copying, not tested here) |
| induction-heads | Induction heads causally implement in-context copying | published | Ablating induction heads removes in-context learning in small attn-only models (Olsson et al., Argument 3) | Ablating induction heads greatly reduces in-context learning in small attn-only models (Olsson et al., Argument 3) |
| ioi | The 26-head circuit is faithful | criterion | between 60% and 120% of the full model | between 60% and 120% of the full model (40–60% = partial) |
| ioi | Knocking out the circuit breaks the task; random heads don't | published | knocking out circuit classes collapses performance (§4.1, Fig. 6); random whole-model heads: our control, not in the paper | §4.1 / Fig. 6 test completeness (F(C∖K) vs F(M∖K) for subsets K); whole-circuit knockout and random whole-model heads are our tests, not the paper's |
| jlens | The J-lens surfaces unspoken intermediate steps better than the logit lens | published | J-lens beats logit / tuned lens; intermediates (21, 42) become readable in middle layers (Claude) | J-lens more reliable than the logit lens, especially in early layers (the tuned lens is less useful than either); intermediates (21, 42) become readable in middle layers (Claude) |
| jlens | Swapping J-lens coordinates swaps the concept | published | France → China swaps change capital/language/continent answers together (76/192 top-1 across functions, Claude) | swaps (e.g. France → China) change capital/language/continent answers together: 76/192 top-1 over 12 swap pairs × 16 functions in 4 argument categories (Claude) |
| jlens | Swapping J-lens coordinates swaps the concept | criterion | ≥ 50% and ≥ 30 points above the random-direction swap | ≥ 50% and ≥ 30 points above the random-direction swap (≥ 20 points above = partial) |
| jlens | Swapping J-space coefficients (NNLS variant; not the paper's gradient-pursuit decomposition) swaps the concept | criterion | ≥ 50% and ≥ 30 points above the random-vector swap (amendment 2026-11-27, same thresholds) | ≥ 50% and ≥ 30 points above the random-vector swap (≥ 20 points above = partial; amendment 2026-11-27, same thresholds) |
| manifold-steering | Steering along the manifold stays on the behaviour manifold | criterion | manifold E_BC < 0.7 × linear E_BC | manifold E_BC < 0.7 × linear E_BC (< linear = partial) |
| manifold-steering | Manifold paths pass through the intermediate days | criterion | manifold ≥ linear + 15 points | manifold ≥ linear + 15 points (> linear = partial) |
| manifold-steering | Audit: steering along the manifold with the paper's behaviour simplex (7 days + 'other') | criterion | manifold E_BC < 0.7 × linear E_BC (pre-stated 2026-11-29, audit re-analysis) | manifold E_BC < 0.7 × linear E_BC (< linear = partial; pre-stated 2026-11-29, audit re-analysis) |
| neuron-basis | Most neuron activations can be zeroed per token with little damage | criterion | relative loss increase < 25% and KL < 1.0, and the random-480 control at least 3× worse in loss increase | relative loss increase < 25% and KL < 1.0, and the random-480 control at least 3× worse in loss increase (random condition only = partial) |
| neuron-basis | The few large activations carry the computation | published | ablating only the top 12.5% per expert → loss 4.587 (bottom-448 control) | Bottom-448 control (12.5% ablated) → loss 4.587; reading it as dropping the top 64 per expert is our inference (the post does not define it) |
| neuron-basis | Gate-open quadrants carry causal weight although most activations are gate-closed | criterion | ≥ 80% of top cells gate-open and ≥ 50% of all activations gate-closed | ≥ 80% of top cells gate-open and ≥ 50% of all activations gate-closed (≥ 60% of top cells = partial) |
| neuron-basis | Audit: at Goodfire's matched sparsity, most neuron activations can be zeroed with little damage | criterion | loss increase < 25%, KL < 1.0, random ≥ 3× worse in loss increase (pre-stated 2026-11-29, audit re-analysis) | loss increase < 25%, KL < 1.0, random ≥ 3× worse in loss increase (random condition only = partial; pre-stated 2026-11-29, audit re-analysis) |
| number-helix | Number embeddings are periodic with periods 2, 5, 10 | published | Fourier peaks at T = 2, 5, 10 in GPT-J (Kantamneni & Tegmark Fig. 2); 2, 2.5, 5, 10 (Zhou et al. 2024) | token embeddings: periods 2, 2.5, 5, 10 (Zhou et al. 2024, §4.1); Kantamneni & Tegmark's Fig. 2 (T = 2, 5, 10) is GPT-J's layer-0 output, not its embeddings (audit row) |
| number-helix | Numbers lie on a generalized helix (T = 2, 5, 10, 100) | criterion | held-out helix R² ≥ 0.5 and ≥ 0.2 above the shuffled control (control fix 2026-11-28: CV, controls max-selected too) | held-out helix R² ≥ 0.5 and ≥ 0.2 above the shuffled control (≥ 0.1 above = partial; control fix 2026-11-28: CV, controls max-selected too) |
| number-helix | Numbers lie on a generalized helix (T = 2, 5, 10, 100) | note |  | the shuffled-helix control overfits (cross-validated R² −0.107), so the partial bar '≥ 0.1 above the control' is met by almost any fit with R² above 0; the helix's own R² (0.4998) is just under the 0.5 bar |
| number-helix | Patching along the helix recovers most of the full-layer effect | criterion | helix ≥ 50% of the full-layer recovery and ≥ linear-only; full-layer recovery ≥ 50% (m7 guard, 2026-11-28) (needs ≥ 20 correctly solved prompts, else n/a) | helix ≥ 50% of the full-layer recovery and ≥ linear-only; full-layer recovery ≥ 50% (m7 guard, 2026-11-28); helix > linear-only = partial (needs ≥ 20 correctly solved prompts, else n/a) |
| othello-gpt | The board is linearly decodable relative to the current player | published | linear mine/theirs probes ≥ 99% from layer 4 (99.0%), peak 99.6%; black/white ≈ 75% (Nanda et al. Table 1) | linear mine/theirs probes ≥ 99% from x4, the residual stream after 4 layers (99.0%), peak 99.6%; black/white ≈ 75% (Nanda et al. Table 1) |
| othello-gpt | Editing the linear board representation changes predicted legal moves | criterion | intervention error < 50% of the no-intervention error and below the random-direction error | intervention error < 50% of the no-intervention error and below the random-direction error (below the no-intervention error only = partial) |
| refusal-direction | Ablating one direction removes refusal | criterion | ablation cuts refusal by ≥ 50 points while the random direction changes it by < 15 | ablation cuts refusal by ≥ 50 points while the random direction changes it by < 15 (cut ≥ 25 points = partial) |
| refusal-direction | Adding the direction makes the model refuse harmless requests | criterion | addition raises refusal by ≥ 50 points while the random direction changes it by < 15 | addition raises refusal by ≥ 50 points while the random direction changes it by < 15 (rise ≥ 25 points = partial) |
| sae-features | Adding an SAE feature's direction steers generation toward its concept (a bridge feature; Golden Gate analogue) | criterion | ≥ 50% on-topic and ≥ 30 points above baseline and random | ≥ 50% on-topic and ≥ 30 points above baseline and random (≥ 15 points above both = partial) |
| sae-features | Feature steering generalizes across concepts | criterion | ≥ 3 of 5 concepts | ≥ 3 of 5 concepts gain ≥ 30 points (≥ 2 = partial) |
| sae-manifolds | Sparsity moves the SAE from shattering (small k) to dilution (large k) | note |  | the regime rule calls a manifold shattered only if more than k_i + 2 atoms each fire on ≥ 10% of its rows, so fine tiling by many atoms that each cover less reads as capture; shattering is 0% at every k |
| sae-manifolds | Confirmatory: low k shatters, high k dilutes (fresh seeds) | note |  | the fail comes from a zero shattering drop, and the regime rule cannot register fine shattering (more than k_i + 2 atoms each firing on ≥ 10% of the rows are needed); shattering is 0% at every k, so this is not evidence against the paper's low-k regime |
| stories-in-space | The model's running emotional reading is linearly decodable | criterion | R² ≥ 0.5 | R² ≥ 0.5 (≥ 0.3 = partial) |
| stories-in-space | Behaviour and activation geometry agree | criterion | r ≥ 0.6 (amendment 2026-11-27: computed over prefixes, not 3–6 emotion centroids) | r ≥ 0.6 (≥ 0.3 = partial; amendment 2026-11-27: computed over prefixes, not 3–6 emotion centroids) |
| world-model | Distances along the manifold match distances in the world; straight lines don't | criterion | manifold r ≥ 0.9 and > chord r | manifold r ≥ 0.9 and > chord r (> chord only = partial) |
<!-- /table:audit-labels -->

## CPU rerun of copy-suppression

- **Run.** From commit `d059f95` with a clean `src/` tree (`device=cpu`, `src_dirty_at_start` false), 251 s. Log:
  `logs/20261205_134146_run_copy_suppression.log` (not committed).
- **Drift.** Every summary value shared with the 2026-11-29 GPU run is identical to 6 digits.
- **New values.** `n_below_control_word` 19, `n_control_changed_word` 5, `qk_top10` 0.962, `full_qk_top10` 0.974,
  `full_noattn_qk_top10` 0.987.
- **Memory.**
  - The first attempt failed with "The paging file is too small" (os error 1455), then with a Windows access violation.
  - Free commit memory on the machine was down to a few tens of MB. The processes holding it belong to the user's other
    work and were not touched.
  - Chunking fixed the rerun (M5). The same shortage briefly stopped `npm` and the site build during the audit; both
    passed once memory was free again.

## Literature and SoTA reviews

One fact-check agent with four sub-checkers read the primary sources for every section of
[`literature-review.md`](../literature-review.md) and [`state-of-the-art-review.md`](../state-of-the-art-review.md).

- **Applied:** items the agent verified itself, and items it re-verified against the source before editing.
- **Rejected:** two sub-checker findings were wrong, and the text they targeted was right. One concerned the review's
  "not recovered vs refuted" wording, the other its description of Goodfire's result as "partial".
- **Volatile facts:** package releases and NDIF HOT/COLD status keep their dates, with newer values added next to them.
- **Unverifiable facts:** snapshot-only facts (past NDIF status, star counts) and JavaScript-only pages are marked as
  such, not removed.

## Rejected candidates

- **Copy-suppression "84.0%" in the README.** The number is right for the notebook's variant. Only the wording ("exactly
  as the paper's code does") changed.
- **J-lens row 2 comparator.** The code's 76/192 top-1 is the right published comparator. The "59% top-5" in the
  batch-5 pre-registration belongs to the J-space component swap (erratum below).
- **Block-sparse TopK baseline**, decoded from its 4 most active atoms (per-concept R² 0.62–0.67).
  - Fel et al. instead match the SAE by its b_i best-fitting atoms and report each featurizer at its best budget. This
    is disclosed.
  - A synthetic check would need new training, which the CPU-only constraint ruled out for this audit.
- **Copy-suppression QK over 5,000 keys.** Already disclosed; the full-vocabulary row covers it.
- **SAE-features steering strength.** 0.7× is right for Golden Gate against Neuronpedia's max activation (56.9). Across
  the five features it is 0.67–1.47×, which is now stated.
- **Correction counts in the README and progress** ("about 70", "22"). They cannot be verified from the repository, so
  they are left as written.
- **Evidence labels based on our runs.** One definition had to be chosen. The original work's evidence applies to all 33
  pages, including the redraws, so it was kept.

## Errata to the historical pre-registration lines

[`planned-runs.md`](../planned-runs.md) keeps these lines as written. Their `published` texts are corrected in the code
and in the stored rows.

| planned-runs line | Says | Correct |
|---|---|---|
| batch 1, IOI knockout row | "Circuit knockout breaks the task" (§4) | §4.1 / Fig. 6 test completeness, F(C∖K) vs F(M∖K). The whole-circuit knockout and the random-heads control are ours. |
| batch 1, grokking row | "train ~100% by ~1.4k epochs, test at ~10k" | Nanda et al. end the loss-defined memorization phase at about 1.4k epochs, and the cleanup phase runs 9.4k–14k. They do not give the epoch at which train accuracy reaches 100%. |
| batch 2, copy-suppression QK row | "95.72% diagonal-max" | 95.72% is the top-10 rate; the diagonal-max rate is 71.24% (V2). |
| batch 2, copy-suppression behaviour row | "Table 1 examples" | Fig. 1 (§1) examples. |
| batch 2, Othello row | "≈ 99.5% from L4" | 99.0% at x4 (the residual stream after 4 layers), peak 99.6% (Nanda et al. Table 1). |
| batch 3, number-helix row | "GPT-J Fourier peaks 2, 5, 10" as an embedding claim | Kantamneni & Tegmark's Fig. 2 is GPT-J's layer-0 output. The embedding periods 2, 2.5, 5, 10 are from Zhou et al. 2024. |
| batch 5, J-lens row | "(59% top-5)" | 59% is the J-space component swap. The closest published design to our coordinate swap is 76/192 top-1. |
| batch 5, emotions row | "80 emotions" | 79 emotion words, 71 of them with Warriner norms (1,704 stories). |

## Errata to earlier reviews

The earlier reviews stay as historical records. These statements in them are wrong:

- **[First audit](independent-audit-2026-11-28.md), audit-row table:** "95.72% QK diagonal-max (§3.2)". 95.72% is the
  top-10 rate (V2).
- **[Second audit](independent-audit-2-2026-11-29.md), finding "copy-suppression, audit row (F)":**
  - It calls the attention-ablated embedding "the paper's" and the self-attention one "a variant some scripts use". The
    notebook that printed §3.1–3.2 uses the self-attention variant.
  - Its "neither reproduces both published numbers" compared our diagonal-max with the top-10 rate. Like for like, the
    top-10 statistic is within 1.7 points (notebook variant) and 2.9 points (App. I text), and the notebook variant
    reproduces OV within 0.7 points.
- **Second audit, correction to `progress.md`:** "2 of 9 failing control tokens are variants". It is 4 of 9 once
  tokenization (`' Alice'`) and plural (`' passwords'`) variants are counted (V1).
- **Second audit:** it accepted the confirmatory row's token-id control without checking word forms (V1).

## Open items

- **Phylogeny redraw toy.** The toy does not show the published effect: straight-line distance correlates with the tree
  as well as along-manifold distance does, for k ≤ 12. It needs a redesign. The caption now says what the toy shows.
- **Word-level control row.** Its pass is a point estimate whose CI includes values below the bar. A larger,
  independently written prompt set would settle it.
- **Block-sparse TopK baseline.** A run matched to Fel et al.'s b_i-atom evaluation needs training (GPU).
- **Copy-suppression QK.** Ours is 9 points above the notebook's diagonal-max. The cause is not isolated (candidates: the
  b_V and b_O terms, details of key normalisation).
