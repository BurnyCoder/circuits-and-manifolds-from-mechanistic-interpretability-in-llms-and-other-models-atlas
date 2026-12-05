---
slug: actadd
title: Activation addition (steering vectors)
category: steering
collection: steering
models: [GPT-2-XL]
fidelity: recomputed
evidence: causal
order: 410
summary: Subtract the activations of "I do not talk about weddings" from "I talk about weddings constantly", add the difference while the model writes, and it talks about weddings.
viz: actadd
data: actadd.json
locations:
  - { model: gpt2-xl, part: resid, layer: 5, label: "Love − Hate vector added at blocks.6.hook_resid_pre (residual stream after block 5)" }
  - { model: gpt2-xl, part: resid, layer: 19, label: "weddings vector added at blocks.20.hook_resid_pre (residual stream after block 19)" }
tags: [steering vectors, activation engineering, contrast pairs]
related: [refusal-direction, sae-features, emotions]
citations:
  - id: turner2023
    title: Steering Language Models With Activation Engineering
    authors: Turner, Thiergart, Leech, Udell, Vazquez, Mini, MacDiarmid
    year: 2023
    venue: arXiv (CC BY 4.0)
    url: https://arxiv.org/abs/2308.10248
  - id: zou2023
    title: "Representation Engineering: A Top-Down Approach to AI Transparency"
    authors: Zou, Phan, Chen, Campbell, Guo, et al.
    year: 2023
    url: https://arxiv.org/abs/2310.01405
replications:
  - who: This atlas
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/actadd.py
    model: GPT-2-XL
    outcome: ours
    note: Coefficient sweeps for two vectors, keyword and sentiment-classifier scoring, random-vector control; example completions shown (6 per setting; all are in the run log).
---

## In plain words

You can change what a language model talks about without training it, by nudging its internal activations. Take two
short prompts that differ in one idea ("Love" vs "Hate", or "I talk about weddings constantly" vs "I do not…"), record the
difference in the model's activations, and add a multiple of that difference while the model generates. In our test the
weddings vector steered most of GPT-2-XL's completions toward weddings ({{wedding_c4|pct}} at c = 4), while the
"Love − Hate" vector did not make its text measurably more positive.

## How it works (technical)

ActAdd computes $v = h_\ell(p_+) - h_\ell(p_-)$ for a contrast pair at layer $\ell$ (padded to equal length) and adds
$c\,v$ to the first positions of the user's prompt during the forward pass. In the paper's layer sweep for a
"weddings" − " " topic vector (§4.1.3, Fig. 3), the share of completions with wedding words rises until layer 6 and
then declines, reaching > 90% at the best layer vs ~2% unsteered (our pair, layer 20 and c = 4 differ; they follow
the authors' [LessWrong post](https://www.lesswrong.com/posts/5spBue2z2tw4JuDCx/steering-gpt-2-xl-by-adding-an-activation-vector),
"before attention layer 20 with coefficient +4", and arXiv v1 Table 3). The grid
c ∈ [3, 20], l ∈ [6, 24] in its Reproducibility Statement is for the qualitative examples. Its quantitative sentiment
and toxicity results with a "love − hate" vector are on OPT-6.7B and LLaMA-3 (§4.3–4.4). For GPT-2-XL, "Love − Hate"
appears only as examples: arXiv v1 Table 1 shows it on "I hate you because" but gives no layer; our layer 6 comes from
v1's remark that the Love vector is most effective at layer 6 (the "layer 6, c = 5" setting is from the authors'
LessWrong post).

**What we measured** (GPT-2-XL, {{n_per_prompt}} samples × 3 prompts per setting):

- Weddings vector: wedding words in {{wedding_base|pct}} of completions unsteered → {{wedding_c4|pct}} at c = 4
  (random vector of the same norm: {{wedding_rand_c4|pct}}); the best coefficient reaches {{wedding_max|pct}}.
- Love − Hate vector: completions judged positive {{love_base|pct}} → {{love_c4|pct}} at c = 4 (random:
  {{love_rand_c4|pct}}).
- The random control has the steering vector's norm, all of it on the content positions: the steering vector's BOS row
  is zero (both prompts of a pair start with BOS), and so is the control's. Before the second independent audit
  (2026-11-29), part of the control's norm sat on BOS, about half of it for the 2-position Love − Hate vector.

## Limitations

- Keyword and sentiment-classifier scoring are crude; large coefficients also degrade fluency (see examples). Our
  wedding-word list differs from the paper's (it adds "ceremony", "engaged", "vows").
- Few prompts and samples: 24 completions per setting from only 3 prompts, so the Wilson intervals, which treat
  completions as independent, understate the uncertainty; results vary with seed and coefficient.
