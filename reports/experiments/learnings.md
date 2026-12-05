# Learnings (running log)

What we tried, what went wrong, why, and how it was fixed. Newest last. Per-entry details live in
`reports/experiments/<slug>/learnings.md`.

## 2026-11-27: environment

- **TransformerLens 4.x removed `HookedTransformer`.** circuit-tracer 0.5.5 pins `transformer-lens<4`, SAELens 6.56 needs
  `>=3`; we pinned TL 3.9.0, which also works with transformers 5.24. Source: the libraries' PyPI metadata and the TL
  v4 migration guide (https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v4.html).
- **transformers 5 renamed `torch_dtype` → `dtype`** in `from_pretrained`; fixed in the Pythia loader.
- **C: drive almost full** → all Hugging Face / torch / uv caches on `D:\AI\circuits-atlas\` via `.env`; uv needs
  `UV_LINK_MODE=copy` across drives.

## 2026-11-27: quick smoke tests (`--quick`), before full runs

- **Induction / ICL score noise.** With 8 contexts, the single-position ICL score (loss at token 500 − token 50,
  Olsson et al.) gave an implausible −0.05 nats for the final Pythia-160M checkpoint vs −1.13 at step 2,000. Per-token
  loss has a standard deviation of a few nats, so a mean over 8 contexts is too noisy. Fix: 128 contexts and 11-token
  windows around tokens 50 and 500. This changes the estimator, not the induction-score criterion used for the verdict.
- **Greater-than faithfulness method bug.** Our first "circuit-only" test patched all non-circuit heads *and MLPs 0–7*
  with activations from the "1701" prompt and got PD −53% (vs +90% clean). Cause: at the YY token, early MLPs are part of
  the token's embedding pathway (cf. the "effective embedding" W_E + MLP0 of McDougall et al. 2023), so patching them
  deletes the start year (the circuit's input) rather than testing the circuit. Fix: circuit-only = patch the 137
  non-circuit heads, leave MLPs clean. The pass criterion (≥ 60% of full PD) is unchanged and was recorded in
  `planned-runs.md` before the full run.
- **Browser quirk.** `useEffect(() => window.scrollTo(0, 0))` crashed React ("destroy is not a function") in the
  desktop app's Chromium, where `scrollTo` returns a Promise; effects must return nothing or a cleanup function.

## 2026-11-27: batch 3–5 smoke tests and site QA

- **Small Pythia models cannot add.** In the few-shot `a+b=` prompt, Pythia-410m solved 1 of 59 prompts (e.g.
  23+45 → "53"). The NeoX tokenizer was checked and has single tokens for 0–99, so this is a capability limit, not a
  bug. Patching needs correctly solved prompts, so the patching claim now requires ≥ 20 of them; otherwise it is
  n/a (dated amendment in `planned-runs.md`). Kantamneni & Tegmark used GPT-J-6B, which is why that model is in the
  RunPod tier.
- **Attention-sink outliers distort geometry.** In Qwen3-1.7B the first token carries "massive activations" (Sun et
  al. 2024, arXiv 2402.17762). Including it put 99.9% of the per-count-mean variance in 3 PCs. Position 0 is now
  excluded from the linebreak analysis.
- **Fixed ridge strength overfits wide probes.** α = 10 on 2,048 standardized features gave negative held-out R² in
  late layers. `ridge_r2` now accepts a grid and picks α on held-out *training* groups (documents/stories), never on
  test data (cf. sklearn `RidgeCV`). There is a unit test.
- **Moving HF_HOME hides the login token.** With `HF_HOME` on `D:` the pipeline sent unauthenticated requests. Setting
  `HF_TOKEN_PATH` to the token written by `hf auth login` fixed it without copying the secret. Even authenticated,
  `black-forest-labs/FLUX.1-schnell` is gated by click-through terms on the user's account. We switched to the ungated
  `diffusers/FLUX.1-vae` (same FLUX.1 VAE config) rather than accept terms on the user's behalf.
- **Compare losses on the same data.** The Mess3 model's "final loss" (mean of noisy training batches) came out below
  a separately sampled entropy-rate estimate. Both are now computed on the same held-out sequences (model vs exact
  Bayes predictor).
- **Read the method off the primary source.** For neuron sparsity, Goodfire's layer top-320 keeps neurons by
  absolute activation and *zeroes* the rest (their band experiments mean-ablate). ericzhou12's KL ≈ 0.80 uses a gentler
  rule (distance from mean, mean-fill). Our pre-stated threshold leaned on that number, so the gentler rule is now
  evaluated as a labelled post-hoc comparison.
- **Random-init controls can be strong.** For Mess3, a random-init transformer's residual already predicts beliefs
  with R² ≈ 0.93, because single tokens are informative about the hidden state. The pre-stated "≥ 0.3 above random
  init" criterion will likely fail. It stays as written; the MSE ratio is reported post-hoc.
- **Viz medians.** Three visualizations picked `sorted[floor(n/2)]`, the upper-middle element for even n, and showed
  2.49 where the pipeline's `np.median` gave 2.48. They now use `d3.median`.
- **Browser cache.** Re-generated JSON did not show until a hard reload. Data fetches now use `cache: 'no-cache'`
  (ETag revalidation).
- **Simulation fidelity.** The linebreak "particle" redraw used linear springs, which settle into a smooth arc with no
  ringing. Fitting the paper's ideal similarity (1 within ±w, 0 outside) by gradient descent reproduces ringing, as the
  Gibbs phenomenon of a truncated box kernel predicts. This was checked numerically before changing the site.
- **Pages never deployed.** The first Actions run failed because data files were not committed yet, and the content
  test requires them. Entries awaiting full runs are now flagged `status: pending`. The page shows a notice and the
  test skips only those entries.
- **VRAM spill makes runs 10× slower without an error.** GPT-2 XL in fp32 (6.4 GB) plus activations filled the 8 GB GPU,
  and Windows silently spilled to shared memory: the ActAdd smoke test took 54 min. Loading in bfloat16 and batching
  samples with the KV cache fixes it. The steering hook now fires on the prompt pass only, which is token-identical to
  recomputing the steered positions every step (checked with greedy decoding).
- **Tokenizers decide which probes are possible.** Qwen3 splits numbers into digits, so "21" and "42" are not single
  tokens ("42" and "49" share the first token "4"). The J-lens arithmetic example therefore cannot be scored by token
  rank in this model and stays as a picture only.
- **Simplified interventions can understate an effect.** Exchanging projections on two non-orthogonal unit directions
  is weaker than the paper's coefficient swap in a sparse non-negative J-space decomposition. Both are now reported
  (dated amendment) rather than replacing the pre-stated one.
- **Log what the models say.** Story generation logged only a sample, so every prompt and output is now logged in full.
  The one deliberate exception is refusal-ablated completions of harmful prompts: only the prompt and the refusal flag
  are logged.
- **Picking SAE features by hand-written probes is fragile.** One focus token picks word-sense features: French " pain"
  (bread) gave a violence feature. Requiring activation on three probes picked broad features: a place-name feature
  beat the bridge feature. Neuronpedia's explanation search over auto-interp labels (independent of the steering test)
  finds the intended features: bridge #17608, DNA, Harry Potter, French, Python/Django. It is cached for reproducibility.
- **Windows console encoding.** Log lines with "α" raised `'charmap' codec can't encode` on the console handler, so
  terminal output was lost while the file log was fine. `sys.stdout.reconfigure(encoding="utf-8")` fixes it.
- **Check a verdict cannot pass on degenerate data.** SAE manifolds printed "capture peaks at k = 3: pass" while capture
  was 0% at every k (argmax of zeros). Peak-type claims now use a metric with real variation (restricted R²).
- **Evaluate in distribution.** Showing a manifold alone to a TopK SAE always activates k atoms, so "few atoms per
  manifold" was impossible by construction. The paper evaluates on superposed inputs and attributes rows by ground-truth
  masks. A thresholded support statistic also needs enough instances (48, not 16) so co-occurring manifolds stay under
  the threshold.
- **Re-read the paper before stating a directional claim.** We had pre-stated "larger k shatters". The paper says
  small k shatters and large k dilutes. The amendment records the error.
- **Quick mode hides memory blow-ups.** Caching reference log-probs is 0.5 GB in quick mode but ~7 GB in full mode
  (48 × 512 tokens × 152k vocabulary). The OOM then crashed the runner's cleanup and ended the whole batch. Now the
  reference is recomputed per sequence, parameters are frozen for gradient × activation, the cleanup is exception-safe,
  and each remaining entry runs in its own process.

## 2026-11-28: adversarial methods review and fact-check

The full audit is in [`../reviews/methods-review.md`](../reviews/methods-review.md) and
[`../reviews/fact-check.md`](../reviews/fact-check.md). What we learned:

- **Iterating an analysis until it passes is the main risk, even with good intentions.** Attribution-graphs went 0/3 →
  1/3 → 3/3 across three full runs while the path search was edited; sae-manifolds and manifold-steering changed a
  metric or a layer after a full run; sae-features changed its selection rule after smoke tests that logged steering
  rates. Each change had a stated reason, but the reasons were found after seeing the outcome. Fix: one auditable list
  of post-hoc rows (`src/atlas/common/post_hoc.py`), shown with the reason and excluded from the tally. Next time:
  commit the analysis before every non-quick run and have the runner refuse to start with a dirty tree.
- **Smoke tests leak outcomes.** A smoke test that prints the verdict metric is a peek. Smoke tests should check
  shapes, timing and degenerate values, not log the number the criterion is about.
- **Check that a control is actually random.** `HookedTransformer(model.cfg)` on a pretrained config builds an
  uninitialised network: TransformerLens sets `init_weights=False` for pretrained configs, so the parameters are raw
  `torch.empty` memory, which behaved as all-zero here (second audit: "all-zero" is what we observed, not a guarantee).
  The saved data showed it
  (the Othello "random-init" probe equalled the shuffled-label probe at every layer, and induction scores sat at the
  uniform-attention value), but we read it as a finding. Properly initialised, the Othello control rises from 54% to
  72%; the verdicts survive.
- **A control must be able to fail.** Projecting out a random unit direction removes about 1/d of the variance;
  shuffling orientations destroys the smoothness that any vision network has; a random plane without norm matching
  moves the activation 1–2 orders of magnitude less than the real patch. Three new controls were added; two of them
  fail and change the reading of a "pass": random InceptionV1 channels are nearly as orientation-harmonic as the curve
  neurons (block-sparse featurizers), and an untrained encoder gives the same spline isometry as the trained world model.
- **Dimension-match baselines.** The helix patch looked good against a 1-D linear patch, but a 9-D PCA patch does as
  well, unlike in the paper.
- **Check keyword metrics against the outputs.** "Golden Gate" steering counted any "bridge"; 0 of 24 (now 0 of 48) steered
  completions mentioned Golden Gate or San Francisco. The specific rate is now reported separately.
- **Read the replication you cite, not its abstract.** Five "replicated by others" rows overstated the source (e.g.
  the Goodfire greater-than post reports clear differences from the original mechanism, and zroe1's phase diagrams only
  roughly match theory). Quotes found in a lab's blog post were attributed to its arXiv paper.
- **Promise only the statistics you compute.** The README promised 95% bootstrap CIs everywhere; three entries had
  them. Wilson intervals (`common.stats.wilson_ci`) are now added to rate-based rows as entries are rerun.

## 2026-11-28: review follow-ups: confirmatory tests, controls and CIs

18 new tests and 9 control fixes were written into [`../planned-runs.md`](../planned-runs.md) and pushed (commit
`3090314`) before any of their numbers existed; code in `b4059db`; smoke tests of all 21 entries, then full runs from a
clean `src/`. Numbers are in the regenerated tables; what we learned:

- **Re-testing a weak pass with a real control is the most informative thing we did.** Five new controls changed how
  an earlier pass reads: the two-hop attribution path is not specific to the intermediate (label-permutation null); a
  piecewise-linear path through the same day centroids does about as well as the "manifold" spline (manifold steering;
  after the audit's E_BC bug fix the spline is better at one layer of three); an
  untrained InceptionV1 is *more* orientation-harmonic than the trained one; the "danger" emotion signal also rises for
  sugar (about 70% as much as for Tylenol; whether the difference is significant depends on the test: paired sign-flip
  p = 0.027, condition swap p = 0.215); the copied token is singled out against a
  strict control token on only 62% of prompts (partial). Two controls
  confirmed a pass that had looked fragile: the multilingual overlap beats unrelated graphs, and the bicone is absent
  in a random-init VAE.
- **Seeds can rescue a claim as well as sink it.** The SAE-manifold "sweet spot" looked like single-seed noise; with six
  seeds, k* chosen on three and tested on the other three, the interior optimum at k = 6 is small but its CI excludes
  zero. Without the seed sweep we would have reported it as noise.
- **Leakage hides in splits by row.** In the calculator probes, splitting by unordered pair {a, b} instead of by row
  cut R²(T = 10) by more than half at the same layer, because duplicate and commuted prompts sat on both sides.
- **A CI rule turns "pass by 0.02" into what it is.** Both linebreak rows and the stories decodability row are now
  "inconclusive": the 95% CI straddles the bar. The original argmax-of-test-R² rows passed or failed by hundredths.
- **Fresh data for confirmatory tests.** Where the earlier analysis had seen the data (linebreak documents, stories),
  the re-tests use documents and stories the main run never touched, so a re-test cannot inherit the earlier peek.
- **Hypotheses from the review can be wrong too.** The review suspected IOI faithfulness was inflated by keeping heads
  at every position; with the paper's (head, position) nodes faithfulness is slightly *higher*. The test settled it.
- **A null can be predicted to be uninformative, and that is a result.** The per-channel circular-shift null was
  expected to reproduce the observed harmonic share (shifts change only phase), and it did: the share measures how
  smooth each channel is, so the InceptionV1 analysis cannot detect a learned curve block.
- **Make permutation nulls cheap by caching what does not depend on labels.** The Fourier-probe ridge solves depend only
  on the activations, so 200 label permutations cost matrix products instead of 200 × 149 × 7 solves (`ProbeBank`).
- **Batch sampling instead of a loop.** Generating 16 samples of one prompt as one batch made 48 completions per steering
  cell (was 12) cheaper than the old loop.
- **Safety in logs needs a rule per condition, not per experiment.** Only the refusal-ablated condition withheld text;
  a control condition that happened to comply was logged in full (locally; logs are gitignored). The logger now
  withholds every non-refusing completion of a harmful prompt, and run-output `.txt` files in `logs/` are gitignored too.
- **Benign controls must stay benign over the whole range.** The review suggested water for the dose sweep, but 8–16
  litres of water is dangerous; sugar was used instead (stated in the pre-registration).

## Lessons from the independent audit (2026-11-29)

Full findings and evidence: [`../reviews/independent-audit-2026-11-28.md`](../reviews/independent-audit-2026-11-28.md).

- **One operator-precedence slip can invert a verdict.** `-np.log(bc).min()` is `-(np.log(bc).min())`: the distance to the
  *farthest* point of the behaviour manifold, not the nearest. The manifold-steering E_BC verdicts rested on it for two
  review rounds. A three-line unit test with a point on the manifold would have caught it. The E_BC distance now has
  one. (Second audit: many hand-written metrics still have none, e.g. the J-lens readout indexing, the copy-suppression
  OV ranking, the colour hue measure, the world-model isometry, curve selectivity, greater-than PD, the emotions slopes
  and the neuron-basis quadrants. The second audit added tests for the verdict-logic fixes and the wrap ratio.)
- **Check which activation a borrowed tool was fitted on.** The pre-fitted J-lens maps the output of block ℓ, which is
  Hugging Face `hidden_states[ℓ + 1]`; the code applied it one block early. Off-by-one conventions between libraries
  (TransformerLens hooks, HF hidden states, a paper's "layer ℓ") need an explicit check against the tool's source.
- **Read the matrix orientation before calling two statistics different.** "The paper ranks columns, we rank rows" was
  the same statistic for a transposed matrix. Recomputed with the effective embedding of the authors' §3.1–3.2
  notebook, the copy-suppression OV statistic lands within 0.7 points of the published 84.70%.
- **Find the call site that produced a published number, and the exact statistic it printed** (third audit). The
  copy-suppression notebook calls `get_effective_embedding` with a non-default flag, and it prints both a diagonal-max
  share (71.24%) and a top-10 share (95.72%); the paper's text reports the second as "the largest". We had compared our
  diagonal-max with 95.72% for two audits. Reading the notebook's printed outputs settled both questions.
- **Filter controls at the level the claim is stated.** The copy-suppression control was filtered by token id, so
  " Alice" counted as a token absent from a prompt that begins "Alice". A word-level filter (case, leading space,
  plural) changes the control on 5 of 24 prompts and the pass count from 15 to 19 (post-hoc row, third audit).
- **A pre-stated test can be insensitive, and a fail then says little.** Several fails came from tests that could not
  detect the effect: a criterion at its ceiling (belief fractal), a global ranking dominated by a magnitude trend
  (number helix, calculator), a permutation null whose minimum p was above the threshold (attribution graphs), a
  fixed-width replication compared with mixed-width data (linebreak), a prefix-level RSA compared with a 15-pair
  centroid correlation (stories). Before pre-registering, compute the attainable range of the statistic under the
  hypothesis and under the null.
- **Follow the paper's own method before concluding.** Run as Kantamneni & Tegmark did (layer-0 output over 0–360,
  high-frequency band), the number spectrum peaks at T = 5, 10 and 2 in small Pythia models; with our variant it
  "failed".
- **Baselines must be the paper's baselines.** A ReLU TopK SAE is a weaker baseline than the paper's signed absolute-TopK
  on sphere-shaped concepts; it was undocumented and pushed the result toward the claim. Not every suspected deviation
  matters: renormalising greater-than's probabilities over the year tokens looked like an inflating step, but the audit
  row shows the year tokens already hold almost all the probability, so PD is unchanged. Test the suspicion before
  writing it into the prose.
- **Like-for-like comparisons need the denominator.** Goodfire's "92.2% ablated" counts routed neurons with a dense
  shared expert kept (82% of active neurons zeroed); their gate-open shares are for the top-100 cells, not our top-1%.
- **Prose drifts from results unless it is templated or audited.** About 50 hand-written statements no longer matched
  the result files (counts, verdict words, stale runtimes, a dropped prompt template still quoted in two visualizations).
- **Headlines must carry their re-tests.** A bare first-row verdict showed ✅ where the confirmatory re-test of the same
  claim was partial or failed; tables now show both.

## Lessons from the second independent audit (2026-11-29)

- **A test must be able to fail in the direction the claim is about.** The calendar cyclic-order score gives 1.0 to any
  monotone angular order, so an ordered arc passes as a "circle". Before running, ask what the statistic would say for
  the nearest alternative (here: an ordered, non-cyclic code), and simulate it.
- **Read a metric's definition, not its name.** "Li et al.'s error count" was implemented as half of it (false positives
  only). A constant factor is invisible in a ratio criterion but doubles every comparison with the paper.
- **Library defaults change results silently.** Three defaults mattered:
  - TransformerLens `to_tokens` truncates to the context length;
  - TransformerLens pretrained configs set `init_weights=False`;
  - the paper's `get_effective_embedding` defaults to no layer-0 attention, while one of its scripts uses attention.

  Check the default and the call site.
- **Encode verdict logic as small tested functions.** Six entries had drifted from their pre-stated wording, among them: "some layer"
  checked at one layer; a partial branch wider than the text; a partial that was never pre-stated. Two lines of code per
  rule plus a planted-case test catch this.
- **Treat float-precision differences as ties.** A post-hoc verdict had rested on R² 1.0 vs 0.999998.
- **A control that never changes the outcome is not a control.** The Othello random direction left the mean error
  unchanged (it moved as many cases up as down), and the calendar random plane never changed an answer. A disruption baseline (how often the answer moves to some other value) says
  more.
- **Compare like with like.** Our "top 1% of cells" (~880,000 per sequence) was compared with Goodfire's top 100, and
  our output-probability AUC with the paper's geometric-classifier AUC.
- **Clustered prompts.** CIs over 320 prompts from 8 templates, or 1,164 prompts from 97 years × 12 nouns, are
  conditional on those clusters. Report the clustered interval next to them.
- **Do not inherit an audit's conclusions.** Several notes from the first audit were themselves imprecise or wrong:
  - "criterion near its ceiling" (it was unattainable);
  - "the paper sets low frequencies aside" (it is cautious of them);
  - "periods longer than the range of a+b" (they are shorter);
  - "the distinct-3 half could not fail" (it can).

  Re-derive from code, results and sources.
