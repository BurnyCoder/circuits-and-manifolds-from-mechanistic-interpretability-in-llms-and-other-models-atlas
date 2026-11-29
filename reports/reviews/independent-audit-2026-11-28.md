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
- Every cited arXiv ID was resolved on the arXiv API: 133 IDs, none missing. `uv run python -m atlas.linkcheck` now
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
    undocumented and partly drove verdicts or their reading: block-sparse baseline, greater-than normalisation,
    refusal hooks, copy-suppression embedding, emotions steering strength, sae-manifolds budget. Several fails came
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
| A5 | M | block-sparse row 2, world-model row 2 | Counted passes that later controls undercut, with no marker | block-sparse null "cannot fail" by its own code comment, random-init control fails; world-model untrained encoder equally isometric | `note` on both rows (verdicts kept) |
| A6 | M | calendar-circles `cyclic_order_pvalue` | Monte Carlo p without +1 correction; months printed "p = 0.0000" | Phipson & Smyth 2010 ([arXiv 1603.05766](https://arxiv.org/abs/1603.05766)) | Exact p = 2n/n! for a perfect order (days 0.0028, months 5.0e-8), otherwise `perm_pvalue`; tests added |
| A7 | m | ioi confirmatory CI | Numerator CI ÷ point denominator | — | Paired bootstrap of the ratio of means; test added |
| A8 | m | refusal rows 2–3 | Addition-side control checks one-sided; criterion says "< 15 points change" | `planned-runs.md` | `abs()`; verdicts unchanged |
| A9 | m | number-helix row 2 | Printed "helix 0.50" next to 🟡 partial (stored 0.4998 < 0.5) | `results/number-helix/metrics.json` | Three decimals |
| A10 | m | world-model row 2 CI; sae-manifolds confirmatory bootstrap | Deviated from the pre-registration's wording (200 resamples over rollouts vs 2,000 over bins; crossed vs "seeds, then instances") | code vs `planned-runs.md` | Documented as deviations: rollouts are the more independent unit, and a crossed (pigeonhole) bootstrap ([Owen 2007](https://doi.org/10.1214/07-AOAS122)) suits the shared instances; no rerun |
| A11 | m | `planned-runs.md` headings | "01:35 WET" and "04:40 UTC" are later than the commits that added the sections | git: `8d1376e` 00:24 UTC, `3090314` 04:38:59 UTC | Headings give the commit times (old text kept here) |
| A12 | M | belief-fractal row 1 | ❌ read as "did not replicate" | Our R² criterion is near ceiling (current token alone gives R² 0.83; untrained 0.93); the paper has no random-init control; our MSE (4.0e-3) is about 10× the paper's (Fig. S1, 4e-4 pre-LN), consistent with shorter training and a different estimand | `note` + prose: the test was insensitive, not a refutation |
| A13 | M | number-helix row 1 | ❌ read as "no 2/5/10 peaks" | Kantamneni & Tegmark §4.1 use the layer-0 output over a = 0…360 and only high-frequency peaks; our embedding spectra show isolated T = 10, 5, 2 peaks in all five models, and the four smaller models pass the same top-4 rule | `note`, prose, and audit re-analysis row (paper's method) |
| A14 | M | calculator-probes row 1 | ❌ | Long periods act as a magnitude code (already in the amendment) | `note` |
| A15 | M | attribution-graphs confirmatory row 3 | Prose: "a randomly labelled group carries a path at least as strong" | Dallas graph: 8 groups → p cannot fall below ~1/8, and Texas carries the strongest of the 8 paths; the min-based path score ties across groups; none of the 9 wrong labels occurs in any graph | `note` + prose: the test could not discriminate; needs interventions |
| A16 | M | neuron-basis row 3 | ❌ "gate-open pattern weaker than reported" | Goodfire's Q1 39–50% + Q2 43–57% are the top-100 RelP cells per prediction; their top-8,000 set is ≈ 51–57% gate-open, like our 55.7% (top 1% ≈ 8,800 cells) | Prose: no evidence of a weaker pattern (verdict kept) |
| A17 | m | ActAdd, SAE features | Wilson CIs on 24/48 completions from 3 prompts treated as independent | — | Labelled in row text, pages and protocol |
| A18 | m | emotions, block-sparse, calculator | Coarse permutation nulls (20, 50, 200) | — | Disclosed in protocol threats |
| A19 | m | 8 rows | Best-of-layers selection without correction | — | Disclosed in protocol threats and per entry |

### Method fidelity (deviations from the source paper)

| ID | Sev | Entry | Was | Evidence | Now |
|---|---|---|---|---|---|
| B1 | M | copy-suppression | "Paper ranks columns; we rank rows; comparable in spirit, not identical"; comment "skip-listed to word-like tokens" | §3.1 Eq. 1: columns of W_U·W_OV·MLP0(W_E) are source tokens, ranked over outputs: the same statistic. Real differences: our mean positional term and 5,000 contiguous ids (300–5,299); zero- vs mean-ablation; paper code `get_effective_embedding` "W_E (including MLPs)" | Docstring, row text, page and report corrected; audit row with the paper's embedding over all 50,257 tokens |
| B2 | M | block-sparse | TopK baseline "paper's setup" | Fel et al. App. H and `bsf/vanilla.py`: absolute-TopK (signed codes); ours applies ReLU first, favouring the BSF on spheres; the paper's toy is 128 mixed factors, averaged | Deviation documented; audit row with absolute-TopK |
| B3 | M | greater-than | PD renormalised over the 100 year tokens; "MLPs 8–11 compute greater-than" | Hanna et al. code `probs = rc.softmax(...)` (full vocabulary); §3.3/§4: MLPs 9–11 compute it, MLP 8 mostly indirectly; paper data: centuries 11–17, 120 nouns, 10k prompts | Prose and docstring corrected; audit row with raw PD |
| B4 | M | refusal-direction | Ablation at embedding + block outputs; last-token directions; no KL filter; 4 refusal tokens | `andyrdt/refusal_direction` `get_all_direction_ablation_hooks` (block-input pre-hooks, attention and MLP outputs); `select_direction.py` (eoi positions, KL ≤ 0.1, induce ≥ 0); `QWEN_REFUSAL_TOKS = ['I', 'As']` | Documented; audit row with the paper's hooks and the KL value |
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

(Filled in from the reruns; numbers come from `results/` via the tables.)

## New compared with the earlier reviews

(Filled in after comparison.)
