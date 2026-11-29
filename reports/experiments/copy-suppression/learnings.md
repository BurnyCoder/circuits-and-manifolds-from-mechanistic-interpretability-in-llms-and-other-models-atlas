# Learnings: copy suppression

- **Effective embedding.** The paper's App. I defines MLP0(W_E) with layer-0 attention ablated, and
  `get_effective_embedding` defaults to that (`use_codys_without_attention_changes=True`); some of the paper's scripts
  pass False and add a layer-0 self-attention term. We used the attention variant (plus b_V, b_O) and added the mean
  positional embedding; the first audit row drops the positional term and uses all tokens, and the second audit reports
  the attention-free definition next to it. Lesson (second audit): read a helper's defaults, not one call site.
- **Row vs column ranking was a false distinction.** The paper ranks each column of W_U·W_OV·MLP0(W_E), whose columns
  are source tokens, so it ranks each source token's effect over all outputs: the same as our "row" ranking. We had
  described the two as different views; the independent audit (2026-11-29) found they are one statistic. Lesson: check
  the orientation of a matrix before calling two rankings different.
- **Partial behavioural effect.** Zero-ablating L10H7 raised the copied token's probability on only 5/8 prompts, even
  though its direct effect is always negative. This is consistent with compensation by other heads (11.10 has the
  next-highest OV score among layer-10/11 heads). It is a partial result inside a passed claim, whose criterion was the
  direct effect. That criterion is weak: the head's direct effect is negative on most control tokens too (confirmatory
  row), so a negative direct effect alone does not show copy suppression (second audit).
