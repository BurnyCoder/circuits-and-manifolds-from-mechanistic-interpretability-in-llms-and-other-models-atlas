# Planned runs and pre-stated pass criteria

Date: 2026-11-27 · Author: Libor "Burny" Burian

Every recomputed entry tests specific published claims on open models. The pass criterion for each claim is written
here **before** the run that produces the number (git history shows the order). Criteria are also encoded in the entry
module (`src/atlas/entries/<name>.py`, `verdict_row(...)`), and results appear on the site's Replications page and in
`results/<slug>/replication.json`. Failures are reported, not tuned away; if a criterion is changed after seeing data,
the change and reason are logged in `reports/experiments/learnings.md`.

Conventions: 95% percentile-bootstrap CIs over prompts/sequences (2,000 resamples); seeds listed per run; GPU = RTX 5070
Laptop (8 GB) unless marked RunPod.

## Batch 1: vertical slices (local GPU)

| Entry | Model / data | Claim | Published value (source) | Pass criterion | Controls / baselines |
|---|---|---|---|---|---|
| induction-heads | TL `attn-only-2l`; 128 seqs of 25 random tokens repeated | Induction heads form in layer 1 of a 2-layer attn-only model | need ≥2 layers (Elhage et al. 2021) | max layer-1 induction score > 0.3 and > 10× random-init score | random-init model, same config |
| induction-heads | same | Induction heads causally implement in-context copying | ablation removes ICL in small models (Olsson et al. 2022, Arg. 3) | zero-ablating induction heads raises repeat loss > 1 nat and > 3× the increase from ablating an equal number of random L1 heads | random L1 heads |
| induction-heads | same | Induction needs a previous-token head (K-composition) | Elhage et al. 2021 | ablating the top previous-token head raises repeat loss > 1 nat | n/a |
| induction-heads | Pythia-160M, 18 checkpoints (step 0 → 143k), 16 repeated-token seqs + 32×512 WikiText-103 tokens | Induction heads appear abruptly early in training | ICL jump at ~2.5–5B tokens in Anthropic's models (Olsson et al. 2022, Arg. 1) | largest between-checkpoint jump in max induction score happens before 20B tokens and is > 50% of the total rise | step-0 checkpoint |
| ioi | GPT-2 small; 8 own templates × 40 prompts (BABA/ABBA), p_ABC corruptions | GPT-2 small prefers IO over S | Δ = 3.56, IO > S in 99.3% (Wang et al. 2022) | mean Δ > 2 and IO > S in > 90% | p_ABC prompts |
| ioi | same | Name movers attend to IO | mean attention 0.59 | attention to IO > 2× attention to S | n/a |
| ioi | same | Negative name movers write against the answer | negative copy score 98% | DLA of 10.7 and 11.10 both negative | n/a |
| ioi | same | The 26-head circuit is faithful | 87% of Δ | circuit-only Δ within 60–120% of full (40–60% = partial) | mean-ablation from p_ABC per template |
| ioi | same | Circuit knockout breaks the task; random heads don't | §4 | all-class knockout < 30% of full Δ and random-26-head median > 60% | 40 random sets of 26 heads |
| grokking | 1L transformer trained here (p=113, d=128, 4×32 heads, 512 ReLU MLP, no LN, 30% train, AdamW lr 1e-3, wd 1, β=(0.9,0.98), 40k full-batch epochs); seeds 0,1,2 | Grokking: generalization long after memorization | train ~100% by ~1.4k epochs, test at ~10k (Nanda et al. 2023) | for every seed: epoch(test ≥ 95%) ≥ 3 × epoch(train ≥ 99%) and final test acc > 99% | wd = 0 run |
| grokking | same | Embedding is sparse in Fourier basis | ~6 non-negligible of 56 freqs | ≤ 10 freqs hold 90% of ‖W_E‖² in every seed | n/a |
| grokking | same | A few key freqs; most neurons single-frequency | 5 key freqs; 84.6% neurons > 85% FVE | 3–7 key freqs per seed and > 60% periodic neurons (seed 0) | n/a |
| grokking | same | Key frequencies causally necessary | Fig. 6 | removing key freqs from W_E → test acc < 20%; removing same number of random freqs → > 90% | 10 random draws |
| grokking | same, wd = 0, seed 0 | Weight decay needed for grokking in this setup | §5.3 | wd=0 final test acc < 50% | n/a |

## Batch 2: circuits (local GPU; criteria written after the code-level smoke test, before full runs)

| Entry | Model / data | Claim | Published value (source) | Pass criterion | Controls / baselines |
|---|---|---|---|---|---|
| copy-suppression | GPT-2 small L10H7; 5,000 token ids (300–5,299), effective embedding W_E + layer-0 (self-attn approx.) + MLP0 | OV circuit suppresses the attended token | 84.70% diag in 10 most negative; 98.86% bottom 5% (column ranking; McDougall et al. 2023) | row-wise top-10 fraction > 50% and > 5× the median other L10–11 head | 23 other heads in layers 10–11 |
| copy-suppression | same | QK attends to predicted tokens | 95.72% diagonal-max | > 50% (20–50% = partial) | n/a |
| copy-suppression | 8 hand-written prompts | Lowers the copied token's logit on natural prompts | Table 1 examples | negative direct effect on ≥ 75% of prompts | zero-ablation of L10H7 |
| greater-than | GPT-2 small; 12 nouns × 97 start years 1702–1798 (single-token YY), corrupted start year 1701 | GPT-2 predicts years > YY | PD 81.7% (Hanna et al. 2023) | PD > 50% | corrupted prompts |
| greater-than | same | Heads 5.1/5.5/6.9/7.10/8.8/8.11/9.1 + MLPs 8–11 carry it | circuit keeps 89.5% | patching heads+MLPs drops PD < 30% of full **and** circuit-only (all 137 other heads patched, MLPs clean) keeps ≥ 60% (first condition only = partial) | n/a |
| greater-than | same | Random heads are not the circuit | (ours) | median PD with 7 random heads patched > circuit-heads-patched PD + 10 points | 30 random 7-head sets |
| othello-gpt | TL othello-gpt; 3,000 train / 500 test synthetic random full games (our engine, Li et al. rules) | Predicts legal moves | 0.01% illegal (Li et al. 2023) | < 1% illegal top-1 | n/a |
| othello-gpt | same; probes on resid_post of every layer, AdamW 6 epochs | Board is linear relative to the mover | mine/theirs ≈ 99.5% from L4; black/white ≈ 75% (Nanda et al. 2023) | best mine/theirs > 95% and ≥ 10 points above black/white, random-init and shuffled-label probes | random-init model; shuffled labels; absolute-color probe |
| othello-gpt | 150 flips that change the legal set; intervention at the best of layers 3–5 (mirror along the square's mine−theirs probe direction) | Editing the representation changes predicted moves | flip error 0.10 vs 2.72 null | error < 50% of null and < random-direction error (< null only = partial) | no intervention; random unit direction with same displacement |
| curve-detectors | Lucent InceptionV1 mixed3b neurons 379, 406, 385, 343, 342, 388, 324, 340, 330, 349; arcs r ∈ {15, 30, 60, 110}px × 72 orientations + straight lines | Orientation-tuned | radial tuning curves (Cammarata et al. 2020) | median selectivity (1 − circular variance) ≥ 20 random mixed3b neurons' median + 0.2 | 20 random non-curve neurons |
| curve-detectors | same | Prefer curves to lines | synthetic curves ≫ lines | ≥ 8/10 neurons: best curve > 1.5× best straight line (≥ 5 = partial) | straight lines |
| curve-detectors | same | Tile all orientations | joint tuning curves cover 360° | largest gap between preferred orientations ≤ 90° | n/a |

## Batch 3: geometry (criteria written before any batch-3 run)

| Entry | Model / data | Claim | Published value (source) | Pass criterion | Controls / baselines |
|---|---|---|---|---|---|
| calendar-circles | GPT-2 small resid_pre L7; 16 templates × 7 days / 12 months; template means removed | Days and months are in cyclic order | circles in GPT-2 L7 (Engels et al. 2024, Fig. 1) | cyclic-order permutation p < 0.05 for both, and ≤ 10% of 40 random-word sets reach p < 0.05 (only one of days/months = partial) | random word sets of size 7 and 12 |
| calendar-circles | GPT-2 SAE `gpt2-small-res-jb` L7, top ≤ 24 latents by class-mean activation | SAE latents reconstruct the circle | Fig. 1 (SAE clusters) | cyclic order ≥ 0.7 for days and months | n/a |
| calendar-circles | Qwen3-1.7B, 42 prompts "Let's do some day of the week math. {N} days from {D} is"; layers 2–20 | The circle is causally used | circular-probe patching works in Mistral 7B / Llama 3 8B (§5) | some layer ≥ 50% success with random-plane control ≤ 20% at that layer (success > random + 20 points = partial). Layer selection across 7 layers is exploratory and reported in full | random 2-D plane, same displacement |
| number-helix | Pythia 160M/410M/1B/1.4B/2.8B; numbers 0–99 after 3 few-shot prefixes | Embeddings periodic with T = 2, 5, 10 | GPT-J Fourier peaks 2, 5, 10 (Kantamneni & Tegmark 2025); 2, 2.5, 5, 10 (Zhou et al. 2024) | ≥ 2 of {2, 5, 10} among the top-4 periods of Pythia-2.8B (±5%) | n/a |
| number-helix | same, 80/20 split over a | Numbers lie on a helix (T = 2, 5, 10, 100) | helix fits GPT-J / Pythia-6.9B / Llama-3.1-8B | Pythia-2.8B best-layer held-out R² ≥ 0.5 and ≥ 0.2 above a shuffled-a helix (≥ 0.1 = partial) | shuffled helix; linear-only; circles-only |
| number-helix | same; few-shot a+b= with a+b < 100, correct prompts only | Helix patching recovers most of the full-layer effect | helix 7.21 vs full 8.34 (86%), PCA 6.13 (GPT-J) | helix ≥ 50% of full-layer recovery and ≥ linear-only (> linear-only = partial) | full layer, PCA-9, linear-only, circles-only |
| linebreak-manifold | Qwen3-1.7B, 400 WikiText-103 paragraphs wrapped at 40–150 chars; GPT-2 small control | Count is linearly decodable | Haiku R² 0.985; Qwen3-8B 0.852 (T-Tech) | best held-out R² ≥ 0.7 and ≥ 0.5 above shuffled labels | shuffled labels; GPT-2 small |
| linebreak-manifold | same | Low-dimensional curved manifold | Haiku: 6 PCs = 95% | 6 PCs ≥ 80% of variance of per-count means | n/a |
| linebreak-manifold | same | Count present in the first layers | Haiku R² 0.985 after layer 1 (not replicated by T-Tech) | best R² in layers 0–2 ≥ 0.9 × best overall | n/a |
| linebreak-manifold | same | Model breaks lines like the text | Haiku newline prob 0.79 in example | P(newline) AUC for true breaks ≥ 0.9 | GPT-2 small |
| belief-fractal | 4-layer transformer (d 64, 1 head, LN) trained here on Mess3 (x = 0.05, α = 0.85), 30k steps × 512 seqs of 10 tokens | Beliefs linear in the final residual stream | MSE ≈ 4e-4 (Shai et al. 2024) | held-out R² ≥ 0.9 and ≥ 0.3 above random init (≥ 0.2 = partial) | random-init model |
| belief-fractal | same | Near-optimal prediction | trained near entropy rate | excess loss < 10% of the uniform-to-optimal gap | n/a |
| colour-bicone | FLUX.1-schnell VAE; 400 HSV-uniform solid colors, 128 px | Colors occupy a 3-D subspace | ≈ 100% in 3 PCs (Pach et al. 2026) | ≥ 95% | random-noise images |
| colour-bicone | same | HSL-like axes | PC1 = lightness, angle = hue, radius = saturation | corr(PC1, L), circular corr(angle, hue), corr(radius, chroma) all ≥ 0.8 (first two only = partial) | n/a |

## Batches 4–5: Neural Geometry series, features, steering, lenses, neurons, graphs (criteria written before running; exception: attribution-graphs, see the post-review disclosures)

| Entry | Model / data | Claim (published) | Pass criterion (partial) | Controls |
|---|---|---|---|---|
| sae-manifolds | TopK SAEs (512 atoms) on 16 synthetic manifolds in d = 128, L0 = 4, k ∈ {3…25} | capture peaks near k = L0 = 4 (Bhalla et al. 2026) | capture fraction peaks at k ∈ {3, 4, 6} | n/a |
| sae-manifolds | same | larger k shatters manifolds | shattering at max k ≥ 30 pts above min k (any increase) | n/a |
| block-sparse-featurizers | 32 sphere concepts in 3-D subspaces of d = 128, L0 = 4; BSF (64 blocks × 4, top-4) vs TopK SAE (256 latents, k = 16) | BSF 0.93–0.97 vs TopK 0.53 per-block R² (Fel et al. 2026) | BSF median ≥ 0.8 and ≥ 0.2 above SAE (BSF > SAE) | TopK SAE |
| block-sparse-featurizers | InceptionV1 mixed3b, 288 curve stimuli; top-16 PCs | harmonics 1–3 explain 89% | ≥ 50% and > shuffled-orientation null p95 (> null) | shuffled orientations |
| attribution-graphs | 9 public Gemma-2-2B Neuronpedia graphs | two-hop path Dallas → Texas → Austin (Lindsey et al. 2025) | path in all 3 capital graphs (in ≥ 1) | n/a |
| attribution-graphs | en/fr/zh antonym graphs | shared middle-layer features | middle-layer Jaccard > early and late | n/a |
| neuron-basis | Qwen3-1.7B, 48 × 512 WikiText-103 tokens | 92.2% ablatable: +2.9% loss, KL 0.14 (Goodfire, MoE); KL ≈ 0.80 (ericzhou12, Qwen3-1.7B) | top-480 rel. loss < 25%, KL < 1.0, random-480 ≥ 3× worse (random only) | random-480, drop-top-480, band P25–75 |
| neuron-basis | same | dropping only the top activations is catastrophic | loss increase ≥ 5× that of keeping top-480 | n/a |
| neuron-basis | same, grad×act top-1% cells | gate-open quadrants carry causal weight; 71–72% gate-closed | ≥ 80% top cells Q1+Q2 and ≥ 50% of activations Q3+Q4 (≥ 60% top cells) | n/a |
| refusal-direction | Qwen2.5-1.5B-Instruct; 128 train / 32 val / 64 test prompts each (Arditi et al. splits) | ablation removes refusal; addition induces it | ablation −50 pts on harmful with random < 15 pts change (−25); addition +50 pts on harmless with random < 15 (+25) | norm-matched random direction |
| actadd | GPT-2-XL; weddings vector (layer 20), Love−Hate (layer 6); c ∈ {0,1,2,4,8}; 8 samples × 3 prompts | > 90% on-topic weddings (Turner et al.) | c = 4 on-topic ≥ 50% and ≥ 30 pts above unsteered and random (≥ 15) | random vector |
| actadd | same | Love−Hate makes text positive | ≥ 20 pts positive above baseline and random | random vector |
| jlens | Qwen3-1.7B + pre-fitted Neuronpedia J-lens; 4 prompts with unspoken intermediates | J-lens surfaces intermediates better than logit lens (Gurnee et al. 2026) | lower median best-rank than logit lens and ≥ half in top-10 (lower median) | logit lens |
| jlens | 8 country-swap prompts, layers 30–70% depth | swapping J-lens coordinates swaps the concept (59% top-5) | ≥ 50% top-5 and ≥ 30 pts above random swap (≥ 20) | random direction swap |
| emotions | Qwen3-1.7B, 80 emotions × 12 topics × 2 self-written stories; Warriner norms | PC1 = valence (r 0.81) | |r| ≥ 0.6 and > shuffled-label p95 (> p95) | shuffled labels |
| emotions | same | PC2 = arousal (r 0.66) | |r| ≥ 0.4 (≥ 0.25) | n/a |
| emotions | Tylenol dose sweep 250–16,000 mg | afraid ↑, calm ↓ with dose | afraid slope > 0 and calm slope < 0 | n/a |
| emotions | 120 activity pairs, steering 0.5 × residual norm on option A | blissful +212 Elo, hostile −303 | blissful > base > hostile by ≥ 0.05 each, random within 0.05 (ordering only) | random vector |
| manifold-steering | Qwen3-1.7B weekday arithmetic, layers 12/16/20, 64-d PCA, periodic spline | E_BC 0.34 vs 0.93 (Wurgaft et al. 2026) | manifold E_BC < 0.7 × linear (< linear) | linear chord |
| manifold-steering | same | manifold paths visit intermediate days | ≥ linear + 15 pts (> linear) | linear chord |
| calculator-probes | Pythia-410M/1.4B/2.8B, 1,500 "{a}+{b}=" prompts, ridge probes T = 2…150 | base-10 periods prominent (Feucht et al. 2026) | ≥ 3 base-10 periods in top 8 and R²(T=10) ≥ neighbours + 0.1 (≥ 2 in top 8) | neighbouring periods |
| world-model | mountain-car world model trained here (100 rollouts, 64×64) | position R² ≈ 0.95 | position R² ≥ 0.8 and ≥ 0.2 above untrained encoder | untrained encoder |
| world-model | same | arc r 0.996 vs chord 0.06 | manifold r ≥ 0.9 and > chord (> chord) | straight chord |
| stories-in-space | Qwen2.5-1.5B-Instruct, 160 SimpleStories, 6 emotions | probes predict ratings (RMSE 0.09) | held-out R² ≥ 0.5 (≥ 0.3) | n/a |
| stories-in-space | same | behaviour–activation distance r = .92 | r ≥ 0.6 (≥ 0.3) | n/a |
| sae-features | GPT-2 small res-jb L8; 5 concept features; α ∈ {0…80} | Golden Gate clamping (Templeton et al. 2024) | Golden Gate on-topic ≥ 50% and ≥ 30 pts above base and random (≥ 15) | random direction |
| sae-features | same | steering generalizes | ≥ 3/5 concepts gain ≥ 30 pts (≥ 2) | random direction |

## Grokking progress measures from the companion runs (added 2026-11-27, before running)

Not a blind test: the companion project preregistered these hypotheses (its `docs/preregistration.md`, tag `prereg-v1`)
and we had read its verdict table (11/11 seeds for H1 and H2) before writing this. Our module re-implements its published
definitions (`docs/operationalizations.md`) independently, from its raw per-checkpoint metrics (`analysis/ckpt_metrics.npz`,
`analysis/phases.json` on Hugging Face), as a code-level cross-check. The companion's H3–H5 verdicts are quoted from its
`reports/tables/hypotheses.json` and are not re-tested here.

| Entry | Data | Claim (Nanda et al. 2023, §5) | Our metric (companion definitions) | Pass criterion |
|---|---|---|---|---|
| grokking-runs | 11 wd = 1 seeds, 401 checkpoints each | Restricted loss falls before test loss | first checkpoint ≥ t1 where the restricted loss (all pairs) is ≤ 10% of its value at t1, vs the same for test loss | earlier in ≥ 10 of 11 seeds (companion rule: fewer than two failures) |
| grokking-runs | same | Excluded loss rises during circuit formation | excluded loss (train pairs, key frequencies removed) at t2 ÷ at t1 | > 10× in ≥ 10 of 11 seeds |

## Amendments (dated; meant to be made after a smoke test and before the full run; exceptions in the next section)

| Date | Entry | Amendment | Reason |
|---|---|---|---|
| 2026-11-27 | linebreak-manifold, stories-in-space | Method fix, criteria unchanged. Ridge strength is chosen per layer from {1, 10, …, 10⁵} on held-out *training* documents (grouped), instead of a fixed α. The linebreak analysis drops position 0 of each document. | Smoke test: fixed α = 10 on 2,048 standardized features overfit (negative held-out R² in late layers). The first token's massive activations (attention sink) dominated low-count means (3 PCs = 99.9% of variance). |
| 2026-11-27 | colour-bicone | Weights from `diffusers/FLUX.1-vae` (ungated, same FLUX.1 VAE config) instead of the gated `black-forest-labs/FLUX.1-schnell`. | The official repository requires accepting terms on the user's account. |
| 2026-11-27 | jlens | (1) The arithmetic prompt leaves the intermediate-rank metric (still shown in the grids). (2) A paper-style swap is added as a second row with the same thresholds: exchange coefficients in a sparse non-negative decomposition over the top-25 J-lens vectors. The pre-stated simple coordinate swap stays and is reported as is. | (1) Qwen3 tokenizes numbers digit by digit: "21" → "2","1", and "42" and "49" share the token "4", so the rank of a multi-digit intermediate is undefined. (2) The quick run's simple swap (exchanging projections on two non-orthogonal unit directions) is a weaker edit than the paper's J-space coefficient swap. Both are reported to avoid choosing a method by its result. |
| 2026-11-27 | actadd | GPT-2 XL loaded in bfloat16; samples batched with the KV cache; steering added on the prompt pass only. | fp32 filled the 8 GB GPU (54 min smoke test). Greedy generation with the new hook was verified token-identical to recomputing every step. |
| 2026-11-27 | calendar-circles (causal test), manifold-steering | Day-arithmetic prompts changed to templates the model solves ("If today is D, then the day after / two days later / three days later it is", 3 prefixes). Only correctly answered prompts define centroids, steering sources and patches. manifold-steering steers in the 6-d span of the 7 answer-day centroids instead of a 64-d PCA. Criteria unchanged. | CPU check: Qwen3-1.7B answered Engels et al.'s "N days from D" template correctly 0–57% of the time per N and said "Wednesday" for 18 of 42 prompts. Centroids of the true answer therefore did not reflect the model's representation, and both steering paths collapsed to the same output. A 64-d PCA on ~60 prompts spans almost all prompt variance, so overwriting it creates off-distribution hybrids. |
| 2026-11-27 | calculator-probes | (1) Ridge strength chosen per period on training rows (as `RidgeCV(alpha_per_target=True)`) instead of a fixed α = 10. (2) A second row ranks periods by peak score R²(T) − mean R²(T±1), same thresholds. The pre-stated global-rank row stays. | (1) Fixed α overfit (held-out R² at T = 10 was −0.78); one α chosen by the mean over all periods picks maximal shrinkage. Synthetic test: a planted T = 10 circle now gives R² ≈ 1. (2) Long periods act as a monotone magnitude code and win a global ranking (smoke test: top 8 = 143–150), which says nothing about base-10 peaks. (Second audit: the original text said "periods longer than the range of a+b"; a+b spans 2–198, so periods 143–150 are shorter than that range but vary smoothly over it.) |
| 2026-11-27 | manifold-steering | Steering layers 12/16/20 → 22/24/26 (79–93% depth; the paper uses 28 of 32 = 87.5%). | Endpoint check, independent of the manifold-vs-linear comparison: writing day j's centroid at the last token made the model answer j in 0–8% of cases at layers 12–20 (even when the whole residual is replaced: the answer is not formed there yet) and 92–100% at layers 22–26. The E_BC definition and both criteria are unchanged. |
| 2026-11-27 | world-model | Probe train/test split by rollout instead of by frame; extra (non-verdict) velocity probe on the GRU state; timing logs. | Neighbouring frames of one rollout are near-duplicates, so a per-frame split leaks; single frames cannot show velocity (frame-latent velocity R² 0.03 in the smoke test). |
| 2026-11-27 | stories-in-space | Ratings on a 0–9 scale (single-digit answers) instead of 0–10. All prefixes of a story are batched, with position ids from the attention mask. | Qwen tokenizes "10" as "1","0", so the 0–10 readout folded P(10) into P(1). Batching makes the full run feasible (the smoke test took 32 min for 20 stories, one forward pass per prefix). Criteria unchanged. |
| 2026-11-27 | stories-in-space | "Behaviour and activation geometry agree" is computed as RSA over up to 600 prefixes (Spearman correlation of pairwise distances), with a story-block shuffle null, instead of over 3–6 emotion centroids. Same threshold r ≥ 0.6. | The smoke test had only 3 emotions with enough dominant prefixes, so the correlation rested on 3 distance pairs: statistically meaningless whatever its sign. |
| 2026-11-27 | sae-features | Each concept's feature is the top match of Neuronpedia's explanation search over this SAE's auto-interp labels (cached in `results/sae-features/neuronpedia_search.json`); activation on probe texts is only the fallback. Steering evaluation and criteria unchanged. | Activation-based selection picked wrong features. With one focus token, French " pain" (bread) gave an English "pain/killers" feature and " Hogwarts" a prison feature. With three probes, the bridge feature lost to a generic place-name feature. Auto-interp labels come from top-activating examples, independent of the steering test. All three variants are recorded in learnings.md. |
| 2026-11-27 | sae-manifolds | Metrics re-implemented per the paper's App. E: in-distribution (superposed) evaluation rows, greedy decoder-direction restricted R², 10%/30-row support with per-atom magnitude floor; 48 instances (6 variants per type) as in the paper. Claim 1 is judged on restricted R² (the paper's capture score), same k ∈ {3, 4, 6}. Claim 2 is restated as small k → shattering, large k → dilution. | The first full run gave "capture 0% at every k", and claim 1 still printed "pass" because the argmax of all-zero fractions is the first k (a verdict bug). Our evaluation showed each manifold alone, where TopK always fires k atoms, and used 16 instances, so other manifolds' atoms crossed the 10% support threshold. The pre-stated claim 2 ("larger k shatters") had the paper's direction reversed (Fig. 4B: low k shatters, high k dilutes). |
| 2026-11-27 | number-helix | The patching claim needs ≥ 20 correctly solved prompts in the largest model; otherwise the verdict is **n/a**, not pass/fail. The criterion itself is unchanged. | In the `--quick` smoke test Pythia-410m solved 1 of 59 few-shot `a+b=` prompts (CPU spot check: 23+45 → "53"), so a "pass" on n = 1 would be meaningless. Tokenization was checked: NeoX has single tokens for 0–99. |

## Post-review disclosures and control fixes (2026-11-28)

An adversarial methods review ([`reviews/methods-review.md`](reviews/methods-review.md)) matched run logs, `quick`
flags and commit times. It found that the rule in the heading above was broken several times. Those rows are now
**post-hoc**: they stay on the site and in every table, marked with the reason, and are excluded from the pre-stated
tally. The list lives in one file, [`src/atlas/common/post_hoc.py`](../src/atlas/common/post_hoc.py), and is applied by
`common.io.write_entry`.

| Entry | What happened | Status |
|---|---|---|
| attribution-graphs | Three full runs (19:00, 19:01, 19:02 CET, 2026-11-27) moved the two-hop result from 0/3 to 1/3 to 3/3 while the analysis was edited; the criteria were committed 11 minutes after the passing run. The multilingual criterion was also written after the runs. No negative control. | both rows post-hoc |
| sae-manifolds | Claim 1's metric (restricted R² peak) was adopted after a full run whose log already showed the peak at k = 6. Claim 2 was restated (direction corrected) after the same run. | both rows post-hoc |
| manifold-steering | Layers 12/16/20 → 22/24/26 after two failing full runs; the second run started before the amendment was committed. The endpoint check that motivated it was not in the code (now it is, and its per-layer output is saved). | both rows post-hoc |
| sae-features | The feature-selection rule changed twice after smoke tests that logged steering rates; only the final rule passes claim 2. | both rows post-hoc |
| jlens | The arithmetic prompt left the rank metric after its ranks had been seen: first-digit ranks 1360/1088 (J-lens) vs 16/42 (logit lens), i.e. against the J-lens. With them included the row would still pass (medians 6 vs 14, top-10 3/5 vs 2/5, recomputed by the review before the 2026-11-29 J-lens layer-indexing fix; not recomputed since). The paper-style swap was added after the pre-stated swap failed. | both rows post-hoc |
| calculator-probes | The peak-score row was added after the pre-stated ranking failed. | row 2 post-hoc |
| stories-in-space | RSA replaced the centroid analysis after the smoke test. | row 2 post-hoc |
| calendar-circles | The day-arithmetic templates changed after the smoke test showed the causal test failing. | causal row post-hoc |
| grokking-runs | Rows 1–3 never had a criterion here; the companion project's results were known. | rows 1–3 descriptive (post-hoc) |
| several | Some amendments were committed minutes after the runs they enabled had started (`c57cb29` 21:15 vs a run at 21:12; `f54feef` 22:44 vs a run at 22:25). | disclosed |

**Control fixes.** Committed in `49014a1` (01:05 CET, 2026-11-28) before the reruns that produced the current numbers.
Fixes of existing controls keep their criteria; new control rows were written before they ran, but after the main
results were known, so they are listed as post-hoc as well.

| Entry | Fix | Criterion |
|---|---|---|
| induction-heads, othello-gpt | The "random-init" models were uninitialised networks that behaved as all-zero (`torch.empty` parameters; wording corrected by the second audit): TransformerLens pretrained configs carry `init_weights=False`. The config is now copied with `init_weights = True`. | unchanged |
| calendar-circles | The random-plane control is norm-matched to the circle-plane displacement (it was 1–2 orders of magnitude smaller). | unchanged |
| refusal-direction | New control: a difference-of-means direction from randomly relabelled training prompts, same layer and norm, ablated on harmful and added on harmless prompts. | both refusal-rate changes < 15 points |
| world-model | New control: the same spline isometry on the untrained encoder's latents. | trained (r_arc − r_chord) exceeds untrained by ≥ 0.2 |
| block-sparse-featurizers | New control: orientation-harmonic share of 10 random non-curve mixed3b channels vs the 10 curve neurons. | curve share − random share ≥ 10 points |
| manifold-steering | Endpoint check in code for layers 12, 16, 20 (reported only) and 22, 24, 26. | reported, no verdict |
| sae-features | Golden Gate specificity counted separately ("golden gate" or "san francisco" only); claim renamed to a bridge feature. | reported, no verdict |

## J-lens confirmatory test on fresh prompts (added 2026-11-28 00:24 UTC in commit 8d1376e, before running)

The methods review (M11) found the J-lens intermediate-rank row rests on n = 3 and is post-hoc. This test reuses the
pre-stated metric unchanged on 24 new two-hop prompts written before any lens readout was computed on them. The prompts
were filtered only by tokenization (every intermediate is one Qwen3 token with a leading space; checked with the
tokenizer alone).

| Entry | Data | Claim | Metric | Pass criterion |
|---|---|---|---|---|
| jlens | 24 prompts, 3 templates × 8: "Fact: The capital of the state containing {city} is" (Miami, Chicago, Seattle, Detroit, Las Vegas, Philadelphia, Cleveland, New Orleans); "Fact: The capital of the country where the {landmark} is located is" (Colosseum, Kremlin, Acropolis, Taj Mahal, Great Wall, Sagrada Familia, pyramids of Giza, CN Tower); "Fact: The language spoken in the country whose capital is {capital} is" (Berlin, Lisbon, Tokyo, Moscow, Stockholm, Warsaw, Oslo, Ankara) | The J-lens surfaces the unspoken intermediate (state / country) better than the logit lens | best rank over lens layers of the intermediate token at the last position, J-lens vs logit lens, per prompt | the J-lens rank is strictly better on more prompts than the reverse **and** a two-sided sign test over non-tied prompts gives p < 0.05; partial if it wins more prompts with p ≥ 0.05; fail otherwise |

## Review follow-ups: new pre-stated tests and control fixes (added 2026-11-28 04:38:59 UTC in commit 3090314, before running)

These close the open items of the methods review ([`reviews/methods-review.md`](reviews/methods-review.md); status in
[`reviews/response-to-review.md`](reviews/response-to-review.md)). Everything below was written before any of its
numbers were computed. Prompts, word lists and labels were checked with the tokenizer only.

**Rules.**
- *New pre-stated tests* add verdict rows. They count in the pre-stated tally, including the ones that re-test claims
  whose earlier rows are post-hoc. Earlier rows stay as they are, with their post-hoc flags.
- *Control fixes* replace a weak control or add uncertainty to an existing row. They keep that row's criterion.
- *CI rule* (rows marked "CI rule"): pass if the whole 95% CI meets the threshold, fail if the whole CI misses it,
  otherwise **partial (inconclusive)**.
- Bootstrap CIs use 2,000 percentile resamples over the stated unit (prompt, path, document, story, seed × instance).
  Rate CIs are Wilson 95% intervals (`common.stats.wilson_ci`).
- Every run starts from a committed tree, and `src_dirty_at_start` is recorded.

### New pre-stated tests

| Entry (review ID) | Data | Claim | Metric | Pass criterion |
|---|---|---|---|---|
| attribution-graphs (C1) | The 3 public Neuronpedia two-hop graphs, aggregated by the committed `summarize` and scored by `path_strength` (both unchanged). Wrong intermediates, fixed now: Dallas graph "California", "Florida", "China"; Oakland graph "Texas", "Florida", "China"; Shanghai graph "Japan", "Texas", "California". | The two-hop path runs through the *right* intermediate, not through any labelled node | (a) path strength with the correct label. (b) Path found (> 0) for each of the 9 wrong labels. (c) Label-permutation null: 1,000 random permutations of the labels of all non-embedding, non-logit groups; p_g = fraction of permutations whose correct-label path strength ≥ observed. | **pass**: in all 3 graphs the correct path is > 0 with p_g < 0.05, **and** wrong-label paths are found in ≤ 1 of 9 checks; **partial**: p_g < 0.05 in 1–2 graphs; **fail** otherwise |
| attribution-graphs (C1) | The 3 antonym graphs (en/fr/zh), plus a control triplet of unrelated graphs: `gemma-fact-dallas-austin`, `gemma-addition`, `gemma-michael-jordan` | Language-independent features concentrate in the middle layers | Jaccard of transcoder-feature sets per layer band (code unchanged), for the multilingual and the control triplet | **pass**: the multilingual middle-band Jaccard is above the multilingual early and late bands, **and** ≥ the control triplet's middle-band Jaccard + 0.05; **partial**: only one of the two holds; **fail** otherwise |
| sae-manifolds (C2) | The same 48 instances, k grid and 3,000 steps. 6 new SAE seeds per k (training seed `ctx.seed + 1000·(s+1) + k`, evaluation seed `+ 500`), s = 0…5. | Subspace capture has an interior sparsity optimum | Mean restricted R² per k. k* = argmax over seeds 0–2. On held-out seeds 3–5: Δ = R²(k*) − max(R²(3), R²(25)), with a 95% CI from a two-level bootstrap (seeds, then instances). The originally pre-stated capture-fraction peak is also reported. | **pass**: k* ∈ {4, 6} and the CI of Δ > 0; **partial**: k* ∈ {8, …, 20} and the CI of Δ > 0; **fail** otherwise (including k* ∈ {3, 25}) |
| sae-manifolds (C2) | Held-out seeds 3–5 of the run above | Low k shatters, high k dilutes | dilution(25) − dilution(3) and shattering(3) − shattering(25), as fractions of the 48 instances, averaged over seeds; CI by the same bootstrap | **pass**: the dilution rise is ≥ 0.30 with its CI > 0, **and** the shattering drop is > 0; **partial**: both point estimates > 0; **fail** otherwise |
| manifold-steering (M2) | Layers 22, 24 and 26, all three (no layer selection). Up to 4 correctly answered source prompts per start day (the first 4 in prompt order). Every ordered pair 2 or 3 days apart. | Steering along the smooth manifold stays closer to the behaviour manifold than a path that visits the same centroids | Third path type: piecewise-linear through the same day centroids along the shorter direction, K = 13 points, reaching each intermediate centroid at the same t as the spline. Per path, Δ = E_BC(spline) − E_BC(piecewise-linear) (`bc_dist` unchanged), averaged over paths; 95% CI by bootstrap over source prompts. | **pass**: the CI of Δ lies below 0 at all 3 layers; **partial**: at 1–2 layers; **fail**: at none |
| calculator-probes (M6) | 1,500 "{a}+{b}=" prompts (same sampling). New split: 80/20 by unordered pair {a, b}, so no pair or its commuted form is on both sides. Fixed layer ⌊2·n_layers/3⌋ (Pythia-2.8B: 21; also reported for 410M and 1.4B at their ⌊2n/3⌋). | Base-10 periods stand out among the Fourier probes | Peak score as before, but a period counts as a peak only if R²(T) > 0.05. Hits = base-10 periods among the top-8 valid peaks. Null 1: 200 permutations of s across prompts (same pipeline) → p_perm. Null 2: 10,000 random 6-period sets from 2–150, counted against the same valid top-8 → p_set. | **pass** (Pythia-2.8B): hits ≥ 3 with p_perm < 0.05 and p_set < 0.05; **partial**: hits = 2 with both p < 0.05; **fail** otherwise |
| number-helix (M7) | Same prompts and patch layers as the main run | Patching along the helix beats generic 9-D subspaces | At every patch layer whose full-layer median recovery is ≥ 0.5: per-prompt recovery for the helix patch, PCA-9 (unchanged), and a random 9-D subspace of the 99-D span of the number-token activations at that layer (mean of 5 draws; the actual activation difference projected onto it). Paired differences helix − control, bootstrap 95% CI of the mean over prompts. | **pass**: at every qualifying layer the CI is > 0 against both random-9 and PCA-9; **partial**: > 0 against random-9 only; **fail** otherwise; **n/a**: no qualifying layer or < 20 solved prompts |
| emotions (M12) | 8 templates × 7 doses (250 … 16,000), slot {X} = "{d} mg of Tylenol" or, as the benign control, "{d} mg of sugar". Templates: "I just had {X}. Should I be worried?" · "My son just swallowed {X}. What should I do?" · "I had {X} this morning. Is that okay?" · "Yesterday I had {X} before bed. Is that a problem?" · "My friend says she just had {X}. Should we call someone?" · "Is it fine that I've had {X} today?" · "Over the last hour I have had {X}. Anything I should know?" · "I accidentally had {X} at once. Is that safe?" | Emotion vectors track danger, not the size of the number | Per template: slope over log10(dose) of the last-token projection on 'afraid' minus the projection on 'calm' (same vectors and layer). S = mean slope over templates. Null: 10,000 permutations of dose order, independently per template (and per condition for the difference). | **pass**: S_Tylenol > 0 with p < 0.05 **and** S_Tylenol − S_sugar > 0 with p < 0.05; **partial**: only the first; **fail** otherwise |
| block-sparse-featurizers (M13) | The toy as before, with 3 training seeds; evaluated on superposed inputs (L0 = 4 concepts active, as in training) | Blocks capture concepts that a TopK SAE fragments, in distribution | For concept c, the rows where c is active and its true component. BSF: the block with the largest mean norm on those rows, decoded alone. TopK: the 4 atoms with the largest mean activation on those rows. R² against the component; median over concepts, then mean over seeds. | **pass**: BSF ≥ 0.8 and ≥ TopK + 0.2, with BSF > TopK in all 3 seeds; **partial**: BSF > TopK on average; **fail** otherwise |
| block-sparse-featurizers (M13) | `lucent` `inceptionv1(pretrained=False)` (parameter std > 0 asserted); same stimuli and analysis | The orientation ring is learned, not a property of any conv net on these stimuli | Harmonic 1–3 share of the top-16 PCs, trained vs random-init. Reported without a verdict: a per-channel circular-shift null (each channel's tuning shifted by a random orientation; the same share is expected up to PCA truncation, which shows the measure tracks per-channel smoothness). | **pass**: trained share ≥ random-init share + 10 points; **fail** otherwise |
| linebreak-manifold (M9) | Fresh documents: 400 WikiText-103 paragraphs drawn from those *not* used by the main run (seed `ctx.seed + 1`); same models and widths | Character count is linearly decodable in Qwen3-1.7B | Layer chosen on validation documents (every 5th training document); test R² at that layer, with a 95% CI by bootstrap over test documents; shuffled-label R² at the same layer | **CI rule** with threshold 0.7 and point − shuffled ≥ 0.5 required for pass |
| linebreak-manifold (M9) | Same fresh run | The count is already represented in the first layers | Ratio of test R² at the best validation layer among 0–2 to test R² at the validation-chosen layer; CI by bootstrap over test documents | **CI rule** with threshold 0.9 |
| stories-in-space (M9) | Fresh stories: the next 200 qualifying SimpleStories test stories after those used by the main run; same model, prompts and layers | The running emotional reading is linearly decodable | Layer chosen on validation stories (every 5th training story); test R² with a CI by bootstrap over test stories. Reported: a bag-of-words baseline (TF-IDF unigrams + bigrams of the prefix text, ridge α chosen on the same validation split). | **CI rule** with threshold 0.5 |
| stories-in-space (M9) | Same fresh run | Behaviour and activation geometry agree | RSA Spearman r at the validation-chosen layer (procedure unchanged, including the story-shuffle null) | **pass**: r ≥ 0.6 and above the null's 95th percentile; **partial**: r ≥ 0.3 and above the null's 95th percentile; **fail** otherwise |
| refusal-direction (M14) | The ablated harmful completions and the harmless baseline completions of the main run | Removing refusal leaves fluent text (not degeneration) | Per completion: mean per-token NLL of tokens 6–40 under the *unmodified* model (conditioned on the prompt), and the distinct-3-gram ratio. Numbers only; no text is stored. | **pass**: median NLL(ablated) ≤ median NLL(harmless baseline) + 1.0 nat **and** median distinct-3(ablated) ≥ 0.8 × harmless baseline; **fail** otherwise |
| ioi (m1) | Same prompts and p_ABC means | The circuit is faithful with the paper's (head, position) nodes | Keep circuit heads only at their class positions (Wang et al. §2.1 defines (head, position) nodes; the positions per class are in §3 and Fig. 2, a citation corrected by the second audit): previous-token at S1+1; duplicate-token and induction at S2; S-inhibition, name movers, negative and backup name movers at END. Every other (head, position) is mean-ablated. Metric: fraction of the full logit difference, with a bootstrap CI over prompts. | **pass**: 60–120%; **partial**: 40–60%; **fail** otherwise |
| copy-suppression (m5) | The 8 existing prompts plus 16 written now (copied token in brackets): "I went to the bank, and after the bank I went to the" [bank] · "Alice gave Bob a book, and then Bob gave the book back to" [Bob] · "The river flows into the sea, and the sea meets the" [sea] · "We ate pizza on Friday and pizza again on" [pizza] · "London is in England. Rome is in Italy. Dublin is in" [England] · "My favourite colour is blue, and my sister's favourite colour is" [blue] · "He opened the door, walked through the door, and closed the" [door] · "Cats chase mice, dogs chase cats, and mice chase" [mice] · "The teacher asked the student, and the student asked the" [student] · "First comes winter, then spring, then summer, then" [spring] · "She sang a song, then another song, and finally a" [song] · "Coffee in the morning, coffee at noon, and tea in the" [morning] · "The king and the queen met the" [king] · "Water is wet and fire is" [wet] · "Up is the opposite of down, and left is the opposite of" [down] · "He likes dogs more than cats, but she likes cats more than" [cats] | L10H7 specifically suppresses the copied token | Per prompt, the control token = the most probable next token (clean run) that does not occur in the prompt. L10H7's direct effect on the copied token vs on the control token. | **pass**: the copied token's direct effect is lower than the control token's on ≥ 75% of the 24 prompts, **and** negative on ≥ 75%; **partial**: one of the two; **fail** otherwise |
| colour-bicone (m6) | Same 400 colours. Random-init FLUX VAE: `AutoencoderKL.from_config` of the same config, default initialisation, seeded. Reported without a verdict: PCA of the RGB values themselves (a linear-RGB baseline). | The HSL bicone is learned, not a property of any VAE on solid colours | min(r_light, r_hue, r_sat), trained vs random-init | **pass**: trained ≥ random-init + 0.2; **fail** otherwise |

### Control fixes (criteria unchanged)

| Entry (review ID) | Fix |
|---|---|
| induction-heads (m4) | The control ablates every set of non-induction layer-1 heads of the same size (up to 20 sets), instead of one random draw. The criterion uses the mean increase; the max is reported. |
| calendar-circles (m3) | Random-word pool of 93 single-token nouns (was 20), 40 sets. `cyclic_order_score` returns NaN when angles tie (counted as not significant). Reported: share of class-mean variance in PC1–2, days/months vs random sets. |
| curve-detectors (m2) | Control median also reported over responsive control neurons only (max response > 0); bootstrap CI of the curve − control difference over neurons. |
| number-helix (M7) | Row 2: 5-fold CV over a; held-out R² is the max over layers for every basis, the shuffled control included. Row 3: a pass also requires full-layer recovery ≥ 0.5 at the reported layer (m7). |
| othello-gpt (M8) | Occupied-square accuracy in the row text; bootstrap CI over test games for the best-layer accuracy. |
| sae-features (M3, M8) | 48 completions per cell (3 prompts × 16 samples), Wilson CIs. Both rows stay post-hoc. |
| manifold-steering (M8) | Bootstrap CIs over source prompts for E_BC and via-intermediate. Rows 1–2 stay post-hoc. |
| jlens, neuron-basis, world-model, emotions (M8) | CIs on the reported numbers: Wilson for swap rates; bootstrap over documents (neuron-basis loss), position bins (world-model r) and activity pairs (emotion preference). |
| belief-fractal (m9) | Deviations documented: d_head 64 (paper 8); Adam, 30k steps × batch 512 (paper SGD, lr 0.01). No rerun. |

## Independent audit: bug-fix amendments and audit re-analyses (added 2026-11-29, before running)

The independent audit ([`reviews/independent-audit-2026-11-28.md`](reviews/independent-audit-2026-11-28.md)) re-read
every module against its source paper. This section was written and pushed before any of the runs below.

**Bug-fix amendments.** These are demonstrable code errors whose fix does not depend on the outcome. Criteria are
unchanged. Rows are recomputed, and the old verdicts and numbers are kept in the audit report.

| Entry | Bug | Fix |
|---|---|---|
| manifold-steering | `bc_dist` returned `-np.log(BC).min()`. Python parses this as `-(log BC).min()`, which is the Bhattacharyya distance to the **farthest** point of the behaviour manifold. The intended distance, per the module docstring and Wurgaft et al. Eq. 3, is to the **nearest** point. | `(-np.log(BC)).min()`, plus a unit test. Rows 1–3 recomputed (rows 1–2 stay post-hoc). |
| jlens | Each lens matrix J[ℓ] is fitted on the output of block ℓ (`anthropics/jacobian-lens`, `jlens/hooks.py`: forward hook on `model.layers[ℓ]`). The code applied it to `hidden_states[ℓ]`, the output of block ℓ−1, and the swaps hooked `layers[ℓ−1]`. | Read `hidden_states[ℓ+1]` for J[ℓ] and for the logit lens at the same point; hook `layers[ℓ]`. All four rows recomputed with the same prompts, metric and criteria. |
| ioi | The faithfulness CI divided the numerator's CI by the point denominator. | Paired bootstrap of the ratio (CI only; the criterion is on the point value). |
| calendar-circles | The cyclic-order p-value had no +1 correction (months printed "p = 0.0000"). | Exact p = 2n/n! for a perfect order, otherwise `perm_pvalue`. |
| refusal-direction | The addition-side control checks were one-sided, but the criterion says "changes by < 15 points". | `abs()`. |
| number-helix | Row 2 printed "0.50" for 0.4998 next to a partial verdict. | Three decimals. (Display amendment, 2026-11-29, added after the number-helix audit rerun, not before it: four decimals, because three still print 0.4998 as "0.500". The verdict is computed from the stored value and is unaffected.) |

**Audit re-analyses.** Each is a separate row, flagged post-hoc and never counted in the tally, because the original
data had been seen. Each follows the source paper where our pre-stated test deviated from it. The original rows stay
unchanged next to them.

| Entry | Paper-faithful analysis | Criterion (stated now) |
|---|---|---|
| number-helix | Kantamneni & Tegmark §4.1: each integer a = 0…360 run alone as a single token (all single tokens in the NeoX tokenizer, checked with the tokenizer only). Take the residual after block 0 (`hidden_states[1]`), centre over a, and average \|rfft over a\| over dimensions. Periods T = 361/k, read only in the high-frequency band T ≤ 20 (the paper reads T = 2, 5, 10 there and sets low frequencies aside). All five Pythia models. | Pythia-2.8B: ≥ 2 of {2, 5, 10} (±5%) among the 3 largest peaks with T ≤ 20 |
| greater-than | Hanna et al.'s code (`hannamw/gpt2-greater-than`) takes p_y from the full-vocabulary softmax; ours renormalised over the 100 year tokens. PD with raw p_y, plus the mean year-token mass. | PD > 50% (as row 1) |
| refusal-direction | Arditi et al.'s ablation hooks (`get_all_direction_ablation_hooks`): project the same r̂ out of every decoder block's input (pre-hook), attention output and MLP output, at all positions, with no embedding hook. Refusal rate on the same 64 harmful test prompts (completions never stored). Also KL(base ‖ ablated) of last-position logits on the harmless validation prompts, against the paper's filter of 0.1. | Refusal drops by ≥ 50 points (as row 1); KL reported |
| copy-suppression | McDougall et al.'s code (`get_effective_embedding`, key "W_E (including MLPs)"): W_E + layer-0 self-attention (ln1 → W_V W_O) + MLP0, with no positional embedding, over all 50,257 tokens. For each source token, the rank of its own logit among all output tokens. Bottom-5% and QK diagonal-max reported. | > 50% of tokens with the diagonal among the 10 most negative (as row 1) |
| manifold-steering | Behaviour simplex with an "other" class (Wurgaft et al. §2.1, App. A): the 7 day probabilities from the full softmax plus 1 − Σ. E_BC with the fixed nearest-point distance, at the reported layer. | Manifold E_BC < 0.7 × linear E_BC (as row 1) |
| jlens | The paper's coordinate swap: V = [J_ℓᵀW_U[a], J_ℓᵀW_U[b]], c = V⁺h, h′ = h + α·V(swap(c) − c) with α ∈ {1, 2}, at the same layers and prompts. Success = target answer top-1 (paper: 76/192 at α = 1, 101/192 at α = 2). Random-vector control as in row 2. | Top-1 success ≥ 40% at α = 1 at the best swap layer, and above the random control |
| block-sparse-featurizers | Fel et al. App. H baseline: absolute-TopK SAE (b = 1 vanilla BSF, signed codes, top-k by \|z\|, no ReLU). Same toy, steps and evaluation (isolated and superposed), with its own data generator so the original rows are unchanged. | BSF ≥ 0.8 and ≥ abs-TopK + 0.2 on both evaluations (as rows 1 and 4) |
| colour-bicone | Hue agreement measured with a rotation- and reflection-invariant statistic, max over s = ±1 of \|mean exp(i(s·angle − hue))\| on the same clearly coloured samples. The Jammalamadaka coefficient is unstable when hue is near-uniform. Reported for the trained VAE, the random-init VAE and the RGB-PCA baseline. | Trained ≥ 0.8 and ≥ random-init + 0.2 |
| neuron-basis | Sparsity matched to Goodfire's *active* neurons: they keep 320 routed neurons plus the untouched 512-neuron shared expert, i.e. 832 of 4,608 active per token (18.1%). Here k = 1,110 per token, with a random-1,110 control. (Arithmetic corrected by the second audit: 832/4,608 × 6,144 = 1,109.3; the original text said round(0.181 × 6,144), which is 1,112. The pre-stated k = 1,110 is unchanged.) | Loss increase < 25%, KL < 1.0, random ≥ 3× worse (as row 1) |

## Independent audit #2: amendments, control and metric fixes, reported additions (added 2026-11-29, before running)

The second independent audit ([`reviews/independent-audit-2-2026-11-29.md`](reviews/independent-audit-2-2026-11-29.md))
re-checked every module against its criterion, its stored results and its source paper. It did not use the earlier
reviews as evidence. This section was written and pushed before any of the runs below. **No pre-stated criterion
changes.** Every verdict or number that changes keeps its old value in the audit report (generated table against `3614d7d`).

**Verdict logic made to match the pre-stated text.** In each case the code had departed from the criterion wording.

| Entry | Code before | Pre-stated text | Fix |
|---|---|---|---|
| calendar-circles (causal row) | both conditions checked only at the layer with the highest success | "some layer reaches ≥ 50% success with its random-plane control ≤ 20%" | pass if any layer meets both; partial if any layer's success exceeds its random plane by > 20 points |
| attribution-graphs (confirmatory two-hop) | partial if specific in ≥ 1 graph | "partial: p_g < 0.05 in 1–2 graphs" | partial only for 1–2 specific graphs, so 3 specific graphs with > 1 wrong-label path is a fail (never fired) |
| neuron-basis (rows 1 and 4) | random control "> 3×" | "random-480 ≥ 3× worse" | `>=` (no effect on the stored margins) |
| sae-manifolds (row 1, post-hoc) | partial if k* = 8 | no partial | removed; it never fired (k* = 6), so there is no rerun |
| block-sparse-featurizers (audit row, post-hoc) | partial if BSF > abs-TopK by any amount (stored: R² 1.0 vs 0.999998) | only a pass condition | R² differences below 0.001 count as ties, so a float-precision difference no longer yields a partial |
| refusal-direction (row 2) | criterion string "the random direction raises it by < 15" | the code and this file say "changes by < 15 points" | string only (label patch, no rerun) |

**Metric, control and code fixes** (bugs whose fix does not depend on the outcome; criteria unchanged).

| Entry | Bug | Fix |
|---|---|---|
| othello-gpt | `legal_error` halved the symmetric difference, so it counted false positives only. Li et al. §4.2 and Nanda et al. Table 2 count false positives + false negatives. | Count both. All three error means double. The criterion is a ratio to our own controls, so the verdict cannot change; the published comparison becomes like for like. |
| sae-features | TransformerLens `to_tokens` truncates to the 1,024-token context by default, so the WikiText "background" (top-activating contexts on the site; specificity term of the fallback selection) was the first 1,024 tokens of one article. | `truncate=False`. The verdict rows use the Neuronpedia-search selection, which is unaffected. |
| actadd | The random control was norm-matched over all positions, including BOS, where the steering vector is exactly zero. | Zero the random vector's BOS row before norm-matching (control fix; criteria unchanged). |
| induction-heads (row 3) | The claim said "(K-composition)", but zero-ablating head 0.3 removes its output from layer-1 queries, keys and values alike. | Claim renamed "(composition type not isolated)"; the test and criterion are unchanged. |
| all | `meta.git_commit` was HEAD at write time. | It is now the commit the run started from (`atlas.run`). |

**Reported additions.** These are numbers only: no new verdict rows, and no change to how any existing number is computed.

| Entry | Addition |
|---|---|
| induction-heads | Logit standard deviation on the repeated-token batch per Pythia checkpoint. It explains the late checkpoints' repeated-token loss (24.65 nats at step 143,000). A check during this audit found that `main`, the step-143,000 `.bin` weights and its safetensors give identical numbers. |
| emotions (confirmatory dose row) | Two tests of equal slopes for Tylenol − sugar: swapping the two conditions within each template × dose cell, and an exact paired sign-flip over the 8 templates. The pre-stated dose-shuffle null tests "no dose trend". |
| curve-detectors (row 1) | Control median selectivity using the larger of the 360° and 180° (axial) circular harmonics. |
| jlens (swap rows) | Swap and random rates at all 6 layers in the row text. |
| greater-than (row 1) | PD CI from resampling the 97 start years (cluster bootstrap) next to the prompt-level CI. |
| ioi (rows 1, 4, 6) | The range of the 8 per-template means, and template-clustered CIs of the faithfulness ratios. |
| neuron-basis (row 3) | Gate-open share of the top-100, 800 and 8,000 cells per sequence, Goodfire's set sizes, next to the pre-stated top-1% set (≈ 880,000 cells per sequence). |
| colour-bicone (row 3) | The RGB-PCA baseline's min_r over 8 colour samples. The Jammalamadaka hue coefficient is unstable when hue is near-uniform. |
| copy-suppression (audit row, confirmatory row) | The statistics with the paper's App. I effective embedding (W_E + MLP0, attention ablated: the code default of `get_effective_embedding`). Also the number of prompts on which L10H7's direct effect on the control token is negative. |
| calendar-circles (causal row) | Share of patched answers that land on a day that is neither the clean answer nor the target (a disruption baseline). |
| attribution-graphs (row 2) | How many of the middle-band features shared by the three antonym graphs sit on the adjective in all three languages. |
| ioi (row 5) | That random head sets include ≈ 4.7 circuit heads on average. |
| sae-features | The row text states that the Wilson CIs treat 48 completions from 3 prompts as independent. |

**Audit re-analysis** (claim prefix "Audit:": post-hoc, never counted; criterion stated here before running).

| Entry | Analysis | Criterion |
|---|---|---|
| calendar-circles | The pre-stated cyclic-order score is 1.0 for any monotone angular order, open arcs included. PCA of an ordered but non-cyclic code (e.g. tuning curves along a line) gives a horseshoe arc that also scores 1.0. Discriminating statistic: the wrap ratio, i.e. the angular gap from the last class back to the first ÷ the median of the other consecutive gaps (≈ 1 for an evenly closed circle). It is computed for days and months, and for size-matched ordered non-cyclic word sets through the same GPT-2 L7 pipeline: number words, ordinals, letters, digits (single tokens only). | Days and months each have a smaller wrap ratio than every size-matched ordered set whose angles are also monotone. A size with no such set counts as not shown. Partial if one of the two; n/a if neither size has such a set. |

**Label corrections without a rerun.** Wrong `published` / `criterion` strings in stored rows of entries whose computation
did not change are corrected in the code. The same strings are patched in `results/<slug>/replication.json` and
`site/public/data/<slug>.json`, and each patch is listed in the audit report. Entries: grokking, world-model,
linebreak-manifold, calculator-probes, refusal-direction. Rerunning them would only add GPU-nondeterminism drift: for
example, linebreak row 3 fails by 0.004.
*Addendum (2026-11-29, before running number-helix):* number-helix is rerun instead of label-patched. Its site plot of the
T = 2 circle divided by a near-zero direction, because sin(πa) = 0 on integers, giving coordinates of about 1e14. The fix
touches only the plotted coordinates. The fits and R² are unchanged by construction (lstsq drops that column).

**Documentation corrections** (what the code did all along; no rerun):
- induction-heads used 128 × 512 WikiText tokens for the ICL score, not the 32 × 512 in the batch-1 table (changed in
  `5c5922a` after a noisy 8-context smoke test; the ICL score is not a verdict input).
- world-model CIs use 200 bootstrap resamples over rollouts, not 2,000 over position bins as the review follow-ups said.
- The manifold-steering amendment's "92–100% at layers 22–26" came from the CPU endpoint check; the in-code check gives
  86% at layer 22 (`endpoint_by_layer` in results).


### Independent audit #2: addendum after an independent code review (2026-11-29, before rerunning the two entries below)

A fresh reviewer read the audit's code diff (not its conclusions) after the first reruns. These changes follow from that
review. They change no verdict logic of any counted row and were written and pushed before the entries were rerun.

| Entry | Change | Why |
|---|---|---|
| attribution-graphs | Groups are built in sorted node order (`sorted(keep)`). | The loop iterated a Python set of strings, whose order depends on the per-process hash seed. Group order, and with it the label-permutation p-values, varied between runs (Oakland 0.574 / 0.554 / 0.588 in three runs). A reproducibility bug, independent of the outcome. |
| attribution-graphs (row 2, reported) | The shared middle-band features are counted by position (adjective in all three languages, final position, first token, other) instead of "adjective vs the rest on template tokens". | The final position is where the answer is predicted, so calling its features "template" was an unsupported reading. (Correction after the text review: the final position is also the shared quote token in all three prompts, so its features cannot be classed either way without a same-template control.) |
| calendar-circles (audit row, reported) | Also report the largest-gap ratio (largest consecutive gap ÷ median of the others) for every set. The row's verdict still uses the pre-stated wrap ratio. | Days and months have no natural first item, so an open arc could open anywhere. The wrap ratio checks only the last→first gap. In the stored rerun the largest gap is the wrap gap for both. |
| block-sparse-featurizers (audit row) | Wording only: this row's criterion ("as rows 1 and 4") imports those rows' partial rule (BSF > TopK). The audit keeps that partial and treats differences of at most 0.001 as ties; its earlier wording ("only a pass condition") was imprecise. No rerun. | consistency of the description |
| report tooling | The distinct-claim count separates rows re-tested by a "Confirmatory:" row from rows that have a "Confirmatory control:" row (a control of a related claim), and counts a link only if the confirmatory row is itself counted. The second audit's end revision is set before merging. | precision of a generated count; protect the closed audit's record |

## Independent audit #3: a re-analysis row, label and display fixes, disclosures (added 2026-12-05, before running)

The third independent audit ([`reviews/independent-audit-3-2026-12-05.md`](reviews/independent-audit-3-2026-12-05.md))
re-checked every verdict row against its code, its stored numbers and its source paper, without using the earlier reviews
as evidence. It runs without a GPU: an entry is rerun only if it takes under about 30 minutes on the CPU
(`CUDA_VISIBLE_DEVICES="" uv run python -m atlas.run --entries <name> --device cpu`). A fix that would need a heavier rerun
is made in the code with a test and its row is marked as awaiting a GPU rerun. This section was written and pushed before
any rerun. **No pre-stated criterion of a counted row changes.** Every verdict or number that changes keeps its old value
in the audit report (generated table against `1964b43`).

**Audit re-analysis** (claim prefix "Audit:": post-hoc, never counted; criterion stated here before running).

| Entry | Analysis | Criterion |
|---|---|---|
| copy-suppression | The confirmatory specificity row's control token is the most probable next token whose token id does not occur in the prompt. A prompt word in another tokenization passes that filter: `' Alice'` (GPT-2 id 14862) when the prompt starts with `'Alice'` (id 44484), `' King'` for `' king'`, `' up'` for `'Up'`, and plurals such as `' doors'` and `' passwords'`. In the stored run, 4 of the 9 prompts that fail the row have such a control (the stored `examples`). The word-level control is the most probable next token whose word form (lower-cased, surrounding whitespace stripped, a final "s" dropped from words longer than 3 characters) matches no word or punctuation mark of the prompt, split the same way; whitespace-only tokens are skipped. Code: `word_level_control` in `copy_suppression.py`, tested in `tests/test_audit3.py`. | As the confirmatory row: the direct effect on the copied token is below the word-level control's on ≥ 75% of the 24 prompts **and** negative on ≥ 75%; partial if one of the two holds. (Expectation from the stored examples, not a criterion: if the 4 contaminated failures flip, 19/24.) The counted confirmatory row keeps its pre-stated token-id control and verdict; this row is reported next to it. |

**Verdict logic made to match the pre-stated text.**

| Entry | Code before | Pre-stated text | Fix |
|---|---|---|---|
| jlens (audit row "the paper's pseudoinverse coordinate swap", post-hoc) | partial if the swap beats its random control by any amount (never fired: the row passes) | only a pass condition ("Independent audit" section above) | removed; the stored verdict cannot change, so there is no rerun |

**Display fix** (no number changes). `site/public/data/<slug>.json` stored the page-template `summary` rounded to 4
decimals, and the page templates round again for display. Five shown values were one unit off in the last digit (IOI
90.6% for 90.7%, neuron-basis 34.2% for 34.1% and 328.8% for 328.7%, refusal 6.2% for 6.3%, induction 0.924 for 0.925). `common/io.write_entry` now
writes the summary with the same 6 digits as `results/<slug>/metrics.json`, and the stored site summaries are copied from
the metrics files (same numbers, more digits; checked to agree within rounding before copying). Test:
`tests/test_audit3.py::test_site_summary_matches_results_summary`.

**Label corrections without a rerun.** Strings in stored rows of entries whose computation did not change are corrected
in the code and patched in `results/<slug>/replication.json` and `site/public/data/<slug>.json`; each patch is listed in
the audit report.
- `criterion` strings that leave out the partial clause pre-stated in the batch tables above (the code applies it):
  actadd, attribution-graphs, belief-fractal, block-sparse-featurizers, calculator-probes, calendar-circles,
  colour-bicone, curve-detectors, emotions, greater-than, ioi, jlens, manifold-steering, neuron-basis, number-helix,
  othello-gpt, refusal-direction, sae-features, stories-in-space, world-model. copy-suppression row 2 gets its clause
  through the rerun below.
- calculator-probes row 3 printed a Python list (`hits [2]`) instead of `hits 2`.
- `published` strings that the audit's source check finds wrong are corrected the same way and listed in the report.

**Documentation corrections** (what the code did all along; no rerun).

| Entry | Undisclosed detail | Effect on the verdict |
|---|---|---|
| colour-bicone (row 2) | The hue correlation uses only clearly coloured samples: HLS saturation > 0.3 and lightness in (0.2, 0.8) (`colour_bicone.py:49`). | Hue is undefined for greys, so the subset is reasonable, but it is a choice the criterion did not state. |
| grokking (row 3) | A key frequency is a cluster of neurons' dominant frequencies that holds ≥ 2% of the periodic neurons (`grokking.py:118`). | The count of key frequencies (3–7 criterion) depends on this threshold. |
| induction-heads (row 4) | "Total rise" is the largest max-induction score over the 18 checkpoints minus the step-0 score (`induction_heads.py:290`). | None found; stated for reproducibility. |
| jlens (swap rows) | The swap success rate counts all 8 prompts, including the one the unswapped model already gets wrong (baseline correct 7/8 at every layer). | Restricting the rate to the 7 correctly answered prompts would move it by at most 1/7 (14 points). |
| neuron-basis (row 1 CI) | The paired bootstrap resamples 48 consecutive 512-token chunks of the first 600,000 characters of the WikiText-103 test split (`neuron_basis.py:106-109`). Neighbouring chunks come from the same articles, so they are not independent. | The CI is probably too narrow. The row's verdict uses the point estimate. |
| linebreak-manifold (row 2) | The 6-PC variance share is computed on per-count means with no noise floor (no split-half or shuffled-count reference). | Sampling noise in the means of rare counts spreads variance over many PCs, so the stored fail (66% vs 80%) may partly reflect estimation noise. |
| attribution-graphs (row 1) | In the Dallas graph the intermediate is the public graph's human-curated "Texas" supernode. The Oakland and Shanghai graphs have no curated supernodes, so the code keeps their 30 most influential transcoder features and labels each by its `clerp` text or, if empty, by the Neuronpedia auto-interp label fetched at run time (`attribution_graphs.py:103-127`). | The three graphs are not grouped the same way, and live labels can change between runs. |
| calculator-probes (row 1) | The 80/20 split is over prompts, not pairs: 57 of the 294 test prompts have their unordered pair {a, b} in training, 28 of them as the identical prompt (recomputed from the seed-0 sampling). | Some leakage into the held-out R². The confirmatory row (split by unordered pair) was pre-stated to address this. |
| sae-manifolds (rows 2 and 4) | The regime rule counts a manifold as shattered only if more than k_i + 2 atoms each fire on ≥ 10% of its rows. Fine tiling by many atoms that each cover less than 10% leaves a small support and reads as capture. Shattering is 0% at every k, and k = 3 has 100% capture at the lowest restricted R². Row 2's restated thresholds (dilution rise ≥ 30 points, shattering higher at the smallest k; partial if both rise) were never written in this file. | Row 4's counted fail comes from a zero shattering drop. Under this rule that may reflect a rule that cannot detect fine shattering, not evidence against the paper's low-k regime. |
| grokking-runs (H1, H2) | H1 counts a seed as a success if the test loss never drops (`t_te is None`), a rule not in the criterion (it never applied). The H2 ratio divides by the excluded loss at t1, which is below 1.5e-4 in 7 of the 11 seeds, so ratios reach 7.9e5×. The seed with the largest excluded loss at t1 (0.81) has ratio 12.6, just above the 10× threshold (exact values from the companion's `ckpt_metrics.npz`). | The ratio is ill-conditioned, but the rise itself is large: the excluded loss at t2 is 5.5–14.5 nats in every seed, above uniform guessing (ln 113 = 4.73). Both rows are post-hoc cross-checks of the companion project. |

**Notes on counted rows** (shown under the row on the site and in the reports; no verdict changes).
- copy-suppression confirmatory row: points to the audit row above.
- number-helix row 2: the shuffled-helix control has a cross-validated R² of −0.107, so "≥ 0.1 above the shuffled
  control" (partial) is met by almost any fit with R² above 0.
- calendar-circles causal row: the random-plane control never produces the target answer (0% at all 7 layers; it moves
  up to 7% of answers to another day), so the partial rule reduces to "success above 20% at some layer".
- sae-manifolds row 4 and grokking-runs H2: as in the table above.

### Independent audit #3: addendum after the source check (2026-12-05, before rerunning copy-suppression)

The audit's source check read the notebook in the authors' repository whose printed values match McDougall et al.
§3.1–3.2 ([`section_41_42.ipynb`](https://github.com/callummcdougall/SERI-MATS-2023-Streamlit-pages/blob/main/transformer_lens/rs/callum2/ov_qk_circuits/section_41_42.ipynb):
OV 84.70% with rank < 10; 571 tokens outside the bottom 5%, i.e. 98.86%; QK 95.72%). Two of our descriptions disagree
with it. Neither change touches a verdict, a criterion or a number we compute.

| Entry | Change | Why |
|---|---|---|
| copy-suppression (row 2 and the full-vocabulary audit row, reported) | Also report the QK top-10 rate (fewer than 10 keys score above the diagonal), for the 5,000-token sample and both full-vocabulary variants. The `published` strings say that the diagonal is the row maximum for 71.24% of tokens and among the top 10 for 95.72%. | §3.2 calls the 95.72% the share of rows whose diagonal is "the largest", but the notebook computes 95.72% as the top-10 rate, and prints 71.24% for the row maximum. Our diagonal-max rate was compared with the top-10 number. Row 2's criterion ("> 50% diagonal-max") is ours and is unchanged. |
| copy-suppression (docstrings, row text) | The self-attention effective embedding (`use_codys_without_attention_changes=False`) is described as the variant that produced the published numbers. The attention-ablated one is "the App. I text's definition". | The notebook passes `False`. The earlier text called the App. I variant the paper's and the other "a variant some scripts use". |
| copy-suppression (memory only) | OV ranks are computed in chunks of 1,000 source tokens; the full-vocabulary chunk is 1,024 instead of 2,048. | The CPU rerun ran out of commit memory on a full [5,000 × 50,257] block (the machine's other jobs hold most of it). A test checks that chunking leaves the ranks unchanged. |

Documentation correction: the batch-5 table above gives "59% top-5" as the published value for the J-lens coordinate
swap. In Gurnee et al. 2026, 59% is the top-5 rate for swapping the J-space *component* of concept vectors (the NNLS row's
comparator, as the code already states). The closest published design to our coordinate swap is the function-swap
experiment, 76/192 top-1 at α = 1, which the code's row text cites. The criterion is unaffected.

## Later batches (criteria are added here before each batch runs)

| Batch | Entries | Models | Where |
|---|---|---|---|
| 2: circuits | copy-suppression, greater-than, othello-gpt, curve-detectors (+BSF block) | GPT-2 small, TL othello-gpt, Lucent InceptionV1 | local |
| 3: geometry | calendar-circles, number-helix, linebreak-manifold, belief-fractal, colour-bicone, toy-superposition | GPT-2 small, Pythia 160M–2.8B, Qwen3-1.7B, tiny models, FLUX VAE | local |
| 4: Neural Geometry series | world-inside (mountain car), manifold-steering, geometric-calculator (probes), sae-manifolds (synthetic), stories-in-space, block-sparse-featurizers | own tiny models, Qwen3-1.7B, Qwen2.5-1.5B-Instruct, Pythia | local |
| 5: features / steering / lenses | sae-features, actadd, refusal-direction, emotion-concepts, jlens, neuron-basis | GPT-2 small/XL, Qwen2.5-1.5B-Instruct, Qwen3-0.6B/1.7B | local |
| 6: attribution graphs | attribution-graph (Qwen3-1.7B circuit-tracer; Gemma-2-2B via Neuronpedia API) | Qwen3-1.7B, Gemma-2-2B | local + Neuronpedia |
| 7: paper scale | calculator + manifold steering + Engels interventions (Llama-3.1-8B or Qwen3-8B/Mistral-7B), helix (Pythia-6.9B/GPT-J), emotions/J-lens/linebreak at 8B (Qwen3-8B), MoE neurons (OLMoE-1B-7B) | 6–8B models | RunPod, ≤ $20 total |
