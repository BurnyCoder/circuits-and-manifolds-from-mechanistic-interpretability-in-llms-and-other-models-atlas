---
slug: attribution-graphs
title: Attribution graphs (the "biology" of an LLM, on Gemma-2-2B)
category: attribution
collection: anthropic-tc
models: [Gemma-2-2B]
fidelity: replicated
evidence: mixed
order: 200
summary: Feature-level causal graphs of single predictions (multi-hop facts, shared multilingual concepts, a rhyme lookup) on an open model. Our pre-stated re-check finds multilingual middle-layer sharing well above unrelated graphs; the two-hop specificity test fails, but it could not discriminate (a p-value floor and tied path scores), so the question needs interventions.
viz: attribution-graph
data: attribution-graphs.json
locations:
  - { model: claude-3.5-haiku, part: band, depth: [0, 100], label: attribution graphs over a cross-layer transcoder replacement model (Ameisen et al.; Lindsey et al.) }
tags: [circuit tracing, transcoders, multi-hop reasoning, multilingual, planning]
related: [biology-claude, ioi, greater-than]
citations:
  - id: ameisen2025
    title: "Circuit Tracing: Revealing Computational Graphs in Language Models"
    authors: Ameisen, Lindsey, Pearce, Gurnee, Turner, Chen, Citro, et al.
    year: 2025
    venue: Transformer Circuits Thread
    url: https://transformer-circuits.pub/2025/attribution-graphs/methods.html
  - id: lindsey2025
    title: On the Biology of a Large Language Model
    authors: Lindsey, Gurnee, Ameisen, Chen, Pearce, Turner, Citro, et al.
    year: 2025
    venue: Transformer Circuits Thread
    url: https://transformer-circuits.pub/2025/attribution-graphs/biology.html
  - id: circuit-tracer
    title: circuit-tracer (open-source library, MIT)
    authors: Hanna, Piotrowski, et al.
    year: 2025
    url: https://github.com/decoderesearch/circuit-tracer
  - id: np-landscape
    title: "The Circuits Research Landscape: Results and Perspectives"
    authors: Lindsey, Ameisen, Nanda, Shabalin, Piotrowski, McGrath, Hanna, Lewis, et al.
    year: 2025
    url: https://www.neuronpedia.org/graph/info
  - id: anthropic-open
    title: Open-sourcing circuit-tracing tools
    authors: Anthropic
    year: 2025
    url: https://www.anthropic.com/research/open-source-circuit-tracing
replications:
  - who: This atlas
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/attribution_graphs.py
    model: Gemma-2-2B (public Neuronpedia graphs, read-only)
    outcome: ours
    note: Re-renders nine featured graphs (at supernode level for the four with human supernodes, Dallas and the English, French and Chinese antonym graphs; the other five cut to their top-30 features with Neuronpedia auto-interp labels) and checks the two-hop path and multilingual-overlap claims quantitatively, with a label-permutation null and an unrelated-graph control in pre-stated confirmatory tests.
  - who: Neuronpedia / circuit-tracer authors (featured Gemma-2-2B graphs)
    url: https://www.neuronpedia.org/graph/info
    model: Gemma-2-2B + GemmaScope transcoders
    outcome: partial
    note: Two-hop recall (with a Dallas → Austin shortcut) and language-agnostic multilingual circuits replicate on Gemma-2-2B. Rhyme features are found but match the rhyme imperfectly, and planning was not tested. Addition is not tested on Gemma-2-2B; the write-up's Limitations section notes that attribution graphs of addition (the Claude 3.5 Haiku analysis) show lookup-table features rather than the helix, possibly an artifact of transcoders "shattering" geometric structure.
  - who: Jacopin (planning on open models)
    url: https://arxiv.org/abs/2609.18440
    model: seven model × transcoder cells (four open models, 0.6–2.6B; six cross-layer transcoders)
    outcome: partial
    note: The planning "shape" replicates but the plan sits at the final prompt token, not the newline; steering at the newline barely changes the rhyme.
---

## In plain words

An attribution graph is a wiring diagram of *one* prediction. Ask "Fact: the capital of the state containing Dallas
is" and the graph shows which internal concepts fire on which words and how they pass evidence forward until the model
says "Austin". Anthropic used this to study Claude 3.5 Haiku and found readable intermediate steps: "Dallas" lights up
"Texas", "capital" lights up "say a capital", and the two combine, alongside a direct Dallas → Austin shortcut. With
the open-source circuit-tracer library the same analysis runs on open models; here we explore public graphs of
Gemma-2-2B.

## How it works (technical)

The MLPs are replaced by transcoders (sparse, interpretable features that read the residual stream and write MLP
outputs); attention patterns and normalizations are frozen for the prompt, and error nodes absorb what the transcoder
misses, so the replacement model reproduces the original output exactly. Edges are direct effects
(activation × virtual weight); the graph is pruned to the nodes that carry most of the influence on the output, and
in curated graphs features are grouped into human-labelled supernodes. Only 4 of our 9 graphs have them (Dallas and
the English, French and Chinese antonym graphs); the Oakland, Shanghai, rabbit-habit, addition and Michael Jordan
graphs have none, so we cut them to their top-30 features and use Neuronpedia's auto-interp labels. Hypotheses read off a graph are then checked with interventions
(inhibiting or swapping features) on the real model.

**What we measured** ({{n_graphs}} public Gemma-2-2B graphs, GemmaScope transcoders):

- Two-hop recall: in {{two_hop_found}} of {{two_hop_total}} capital-city graphs (Dallas, Oakland, Shanghai) there is a
  positive path from the city token through an intermediate state/country feature to the answer, next to a direct
  shortcut edge (strengths in tab 2).
- Multilingual: the English, French and Chinese antonym graphs share {{overlap_middle|pct}} of the features present in
  their pruned graphs in the middle layers (8–17; Jaccard), versus {{overlap_early|pct}} in early (0–7) and
  {{overlap_late|pct}} in late (18–25) layers. Of the {{n_shared_middle}} middle-band features shared by all three
  graphs, {{n_shared_middle_on_adjective}} sit on the adjective (small / petit / 小) in all three,
  {{n_shared_middle_final}} on the final position, {{n_shared_middle_first}} on the first token (The / Le / ") and
  {{n_shared_middle_other}} on mixed positions. The final position is where the answer is predicted (where Lindsey et
  al.'s language-independent "large"/"opposite" features act), but it is also the same quote token (") in all three
  prompts. So only the adjective features are clearly on the concept; the final-position features could be concept or
  template features, and a same-template, different-concept control would be needed to tell. Their "20 of 27 features shared" counts features active on all three prompts; they add that
  only 10/27 appear in the pruned attribution graphs for all three, and our measure (presence in the pruned graphs)
  corresponds to that 10/27 figure in kind, not in feature set: their 27 are the features in curated multilingual
  supernodes, while our Jaccard covers every feature in the pruned graphs.
- Error nodes supply a median {{error_share_median|pct}} of the direct input to the output logits: the part of the
  computation the replacement model does not explain.

**Confirmatory tests** (pre-stated 2026-11-28 after the methods review flagged the two rows above as post-hoc):

- *Is the two-hop path specific to the intermediate?* The pre-stated test fails: label-permutation p-values are
  {{label_null_p}}, so the path is "specific" (p < 0.05) in {{two_hop_specific}} of 3 graphs. But the test could not
  discriminate. The Dallas graph has only 8 labelled groups, so its permutation p cannot fall below about 1/8; there
  the Texas group actually carries the strongest path of all 8 groups. In the Oakland and Shanghai graphs our path
  score (the weakest edge along the path) ties across groups that share a bottleneck edge, and generic location
  features tie with or beat the intermediate. Paths through wrong intermediates were found in {{wrong_paths_found}} of
  {{wrong_paths_total}} checks, but none of those labels occurs in these graphs, so that half of the test was empty.
  Whether the path runs through the state or country concept needs interventions (inhibit it and check the answer).
- *Is the middle-layer overlap specific to the multilingual graphs?* Yes. Three unrelated graphs (Dallas, addition,
  Michael Jordan) share {{overlap_ctrl_middle|pct}} of their middle-layer features, against {{overlap_middle|pct}} for
  the three antonym graphs. One graph per language, so this is still n = 1 per condition. The control graphs differ in
  task and template as well as language: many shared middle features sit on the final quote token, which all three
  antonym prompts share, so part of the overlap may be template, not concept (a same-template, different-concept
  control would separate the two). The
  Dallas graph is also pruned at node_threshold 0.6 vs 0.7 for the others, and the middle band spans 10 layers vs 8
  for the early and late bands (the bands are not thirds).

## Limitations

- Until the second audit, the label-permutation p-values changed slightly from run to run (always far above 0.05)
  because nodes were grouped in Python set order, which depends on the hash seed; they are now grouped in sorted order.
- These graphs were generated by Neuronpedia/circuit-tracer authors; we re-render and re-analyse them but run no new
  interventions. Two-hop "intermediate concept" matching uses the human supernode label "Texas" for Dallas and
  Neuronpedia's automatic feature labels for Oakland and Shanghai, which have no human supernodes.
- Attribution graphs explain one prompt at a time, through a replacement model; QK (attention-pattern) mechanisms are
  not explained.
- The "rabbit / habit" graph is a chat-style rhyme lookup ("One word that rhymes with rabbit is"), not a poem-planning
  graph; planning was not tested on this model here.
- Our path score is the weakest edge along the path (a bottleneck); Ameisen et al. define path influence as a product
  of edge weights.
- See the separate "Biology of an LLM (Claude 3.5 Haiku)" entry for the original case studies and their intervention
  results.
