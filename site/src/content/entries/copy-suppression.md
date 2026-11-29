---
slug: copy-suppression
title: Copy suppression (GPT-2 head 10.7)
category: circuit
collection: other
models: [GPT-2 small]
fidelity: recomputed
evidence: causal
order: 25
summary: A late attention head looks back at words the model is about to repeat and pushes them down — a built-in "don't just copy" brake. It replicates in GPT-2, though the head also pushes down close variants of the copied word.
viz: copy-suppression
data: copy-suppression.json
locations:
  - { model: gpt2-small, part: head, layer: 10, head: 7, label: copy-suppression head }
  - { model: gpt2-small, part: head, layer: 11, head: 10, label: second copy-suppression-like negative head }
tags: [negative heads, self-repair, calibration, OV circuit, QK circuit]
related: [ioi, induction-heads]
citations:
  - id: mcdougall2023
    title: "Copy Suppression: Comprehensively Understanding a Motif in Language Model Attention Heads"
    authors: McDougall, Conmy, Rushing, McGrath, Nanda
    year: 2024
    venue: BlackboxNLP 2024 (arXiv 2310.04625, 2023, titled "…Understanding an Attention Head")
    url: https://aclanthology.org/2024.blackboxnlp-1.22/
  - id: wang2022
    title: "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small"
    authors: Wang, Variengien, Conmy, Shlegeris, Steinhardt
    year: 2022
    venue: ICLR 2023
    url: https://arxiv.org/abs/2211.00593
  - id: cs-app
    title: Copy suppression interactive explorer (Streamlit)
    authors: McDougall et al.
    year: 2023
    url: https://copy-suppression.streamlit.app/
replications:
  - who: This atlas
    url: https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/blob/main/src/atlas/entries/copy_suppression.py
    model: GPT-2 small
    outcome: ours
    note: OV and QK weight analysis on 5,000 tokens (and, as an audit re-analysis, on all 50,257 with the paper's effective embedding), every other layer-10/11 head as a control, and 24 worked prompts with zero-ablation and a control token.
---

## In plain words

Language models love to repeat words that already appeared. Often that is right ("Harry … Harry Potter"), but
sometimes it is a trap: after "All's fair in love and", the right continuation is "war", not "love" again. Head 10.7
in GPT-2 small is a specialist brake. When earlier layers start predicting a word that is already in the context, this
head attends back to that earlier copy and **lowers** the word's probability. In the IOI circuit the same head shows up
as a "negative name mover"; copy suppression is its general job.

## How it works (technical)

McDougall et al. describe three steps: (1) earlier layers raise the logit of a token that appears earlier in the
context; (2) L10H7's QK circuit, whose query reads "what is being predicted", attends to that earlier occurrence; (3)
its OV circuit writes the *negative* of that token's unembedding direction. They verify this from the weights, using
the "effective embedding" (the token embedding plus MLP0 with layer-0 attention ablated, since GPT-2's first MLP acts
like an extended embedding; App. I, and the default of `get_effective_embedding` in the paper's code; some of their
scripts add a layer-0 self-attention term):
84.70% of tokens have their own logit among the 10 most negative entries of the OV circuit, and 95.72% of rows of the
QK circuit peak on the diagonal. A copy-suppression-only ablation (CSPA) keeps 76.9% of the head's effect.

**What we measured** ({{n_tokens}} token ids 300–5,299; for each source token, the rank of its own logit among all
outputs, which is the paper's statistic: its matrix has source tokens as columns):

- OV: for {{ov_top10|pct}} of tokens, attending to a token puts that same token among the 10 most suppressed of 50,257
  outputs ({{ov_bottom5|pct}} land in the bottom 5%). The median other head in layers 10–11 scores {{ctrl_top10_median|pct}};
  the strongest other head is {{ctrl_top10_argmax}} ({{ctrl_top10_max|pct}}), IOI's second negative name mover.
- QK: when the query is a token's unembedding, the head attends most to that same token's effective embedding in
  {{qk_diag|pct}} of cases.
- Behaviour: on {{n_neg_direct}} of {{n_prompts}} hand-written prompts the head's direct effect on the repeated token's
  logit is negative, and zero-ablating it raises that token's probability on {{n_ablation_up}} of them (on
  {{n_ablation_up_all}} of all {{n_prompts_all}} prompts). Mean attention to the earlier copy is {{mean_attn_copy}}.
- Audit re-analysis (post-hoc): with no positional term and a layer-0 self-attention term (the variant some of the
  paper's scripts use) over all {{full_n_tokens}} tokens, {{full_ov_top10|pct}} of tokens have their own logit among the
  10 most negative ({{full_ov_bottom5|pct}} in the bottom 5%), and the QK diagonal is the maximum for
  {{full_qk_diag|pct}}. With the paper's App. I definition (attention ablated; second audit) the numbers are
  {{full_noattn_ov_top10|pct}}, {{full_noattn_ov_bottom5|pct}} and {{full_noattn_qk_diag|pct}}.
- Confirmatory control (pre-stated 2026-11-28, {{n_prompts_all}} prompts): the head's direct effect is negative on the
  copied token in {{n_neg_direct_all}} of {{n_prompts_all}} prompts, but lower than on a control token (the most probable
  next token that does not occur in the prompt) in only {{n_below_control}} of them, so the row is partial. The head's
  direct effect is negative on the control token too in {{n_control_negative}} of {{n_prompts_all}} prompts, so a
  negative effect on the copied token alone (row 3) does not single out copy suppression. Among the prompts where the
  control token is pushed down more than the copy, a few controls are variants of prompt words (" King" after "king",
  " doors" after "door"); most are related words (" ocean", " Saturday", " Ireland", " Spain", " passwords", " hot",
  " Alice"). The suppression is real but not limited to the exact copied token.

## Limitations

- The main rows use 5,000 token ids and add the mean positional embedding and a layer-0 self-attention term to the
  effective embedding; the audit row uses the full vocabulary without the positional term, and reports the paper's
  App. I definition (attention ablated) next to it. (An earlier version of this page said we rank rows and the
  paper ranks columns; that is the same statistic written for a transposed matrix.)
- Our main effective embedding approximates layer-0 attention as attending to the token itself (and adds b_V, b_O), as
  some of the paper's scripts do; the paper's App. I and its code default ablate layer-0 attention instead.
- We zero-ablate the head; the paper mean-ablates.
- Our prompt set is small and hand-written; the paper's behavioural statistics use OpenWebText.
