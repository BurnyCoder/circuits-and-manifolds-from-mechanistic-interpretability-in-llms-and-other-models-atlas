---
slug: geometric-calculator
title: A geometric calculator (base-10 circles)
category: circuit
collection: goodfire-geometry
models: [Llama-3.1-8B (paper), Pythia-410M/1.4B/2.8B (our probes)]
fidelity: recomputed
evidence: mixed
order: 640
summary: Asked what month comes six months after August, Llama turns August into 8, adds 6 on base-10 circles like a calculator, and maps 14 back to a month (February). Fourier probes in Pythia show only weak parity and mod-10 signals.
viz: geometric-calculator
data: calculator-probes.json
locations:
  - { model: llama-3.1-8b, part: mlp, layer: 18, label: 28 shared neurons compute the sum on circles of period 2, 5, 10 (Feucht et al.) }
  - { model: pythia-160m, part: resid, layers: [3, 9], label: "Fourier probes for (a+b) on base-10 circles (drawn on Pythia-160M; our probes ran on Pythia-410M, 1.4B and 2.8B at ¼, ½, ⅔ and ¾ depth)" }
tags: [arithmetic, Fourier features, circles, cyclic concepts]
related: [number-helix, calendar-circles, grokking, manifold-steering]
citations:
  - id: feucht2026
    title: "Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts"
    authors: Feucht, Haklay, Bhalla, Wurgaft, Rager, Sarfati, Merullo, McGrath, Lewis, Lubana, Fel, Geiger
    year: 2026
    venue: arXiv (CC BY 4.0)
    url: https://arxiv.org/abs/2605.01148
  - id: calc-blog
    title: A Geometric Calculator Inside a Neural Network (Neural Geometry series)
    authors: Goodfire
    year: 2026
    url: https://www.goodfire.com/research/a-geometric-calculator
  - id: kantamneni2025
    title: Language Models Use Trigonometry to Do Addition
    authors: Kantamneni, Tegmark
    year: 2025
    url: https://arxiv.org/abs/2502.00873
replications:
  - who: This atlas (Fourier probes in small models)
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/calculator_probes.py
    model: Pythia-410M / 1.4B / 2.8B
    outcome: ours
    note: Same probe design (sin/cos of 2π(a+b)/T, T = 2…150) on small models; the paper reports no small-model evidence. Confirmatory test with a fixed layer, a leak-free pair split, an R² floor and two nulls.
---

## In plain words

How would you compute "six months after August"? Feucht et al. found Llama-3.1-8B does something surprisingly
calculator-like. It converts August to the number 8, adds 6 using the same machinery it uses for ordinary addition
(numbers stored on little circles that repeat every 2, 5 and 10, like the ones digit and odd/even), and turns 14 back
into a month (February). A small set of 28 neurons in layer 18 does the adding for months, weekdays, hours and plain
numbers alike.

## How it works (technical)

Adam-trained affine probes on the final token of "{a}+{b}=" (a, b ∈ 1…199) reliably recover
$\sin/\cos(2\pi(a+b)/T)$ for $T \in \{2, 5, 10, 20, 50, 100\}$. These periods are not described as peaks: App. G.1
reports significant $R^2$ for $T \in \{2, 5, 10, 20\}$, and for the larger periods "the signal remains strong but becomes
more diffuse" (50 and 100 are kept for their high $R^2$). Distributed alignment search localizes the subspaces around MLP 18 (the input
just before MLP 18, the offset copied to the last position by layer 15, the output after layer 18; Fig. 2); 28 MLP neurons (≈ 0.2% of the layer) write to those circles. Zeroing them drops weekday accuracy from 91.8% to 40.8% and addition from 94.6% to 24.1%;
patching addition results into calendar prompts converts the calendar answers.

**What we measured** (ridge Fourier probes on a, b ∈ 1…99, {{model}}, layer {{layer}}; this layer was chosen by
the summed held-out $R^2$ at $T = 2, 5, 10$ on the test split, and it equals the pre-fixed ⌊2n/3⌋ layer
{{conf_layer}} of the confirmatory test below, so no verdict changes): the eight best-decoded periods are {{top_periods}},
{{n_base10_in_top8}} of them base-10 periods; $R^2$ at $T = 10$ is {{r2_T10}} vs {{r2_T10_neighbours}} at the
neighbouring periods 9 and 11 ($T = 5$: {{r2_T5}}, $T = 2$: {{r2_T2}}).

**Confirmatory test** (pre-stated 2026-11-28): layer fixed in advance at ⌊2/3⌋ depth (layer {{conf_layer}}), train and
test prompts split by unordered pair {a, b} so that "a+b" and "b+a" never straddle the split, and a period counts only
if its held-out $R^2$ exceeds 0.05. The top-8 such peaks are {{conf_valid_top}}; the base-10 hits are {{conf_hits}}
($R^2$ at $T = 5$ is {{conf_r2_T5}}, at $T = 10$ {{conf_r2_T10}}). Both nulls are passed (label permutation p =
{{conf_p_perm}}, random period sets p = {{conf_p_set}}), but two hits make the row partial. With the leak-free split,
$R^2(T = 10)$ drops well below the row-split value above, consistent with leakage from repeated and commuted pairs (the
two splits also differ in their random partition, so this is not tested separately). Smaller models:
{{conf_other_models}}. The evidence is for parity and a weak mod-10 code, not for a set of base-10 circles. With our
range of $a + b$ (2–198), though, $T = 50$ and $100$ are hard to tell apart from a magnitude code: long periods vary
smoothly over that range, so $R^2(T = 100)$ is high in our data (see the per-period curves), and the test cannot show
whether those two circles are present.

## Limitations

- The mechanism itself (neurons, DAS, cross-task patching) is from the paper on Llama-3.1-8B; we only probe small Pythia
  models for the base-10 circles. The clock in tab 1 is an illustration, not model data.
