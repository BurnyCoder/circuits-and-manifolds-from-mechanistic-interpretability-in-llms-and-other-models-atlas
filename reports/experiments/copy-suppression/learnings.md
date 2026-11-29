# Learnings: copy suppression

- **Effective embedding.** The paper's MLP0(W_E) is computed in its code as W_E + layer-0 self-attention + MLP0
  (`get_effective_embedding`, "W_E (including MLPs)"), with no positional embedding. We followed it rather than raw W_E,
  but added the mean positional embedding; the audit row drops it and uses all tokens.
- **Row vs column ranking was a false distinction.** The paper ranks each column of W_U·W_OV·MLP0(W_E), whose columns
  are source tokens, so it ranks each source token's effect over all outputs: the same as our "row" ranking. We had
  described the two as different views; the independent audit (2026-11-29) found they are one statistic. Lesson: check
  the orientation of a matrix before calling two rankings different.
- **Partial behavioural effect.** Zero-ablating L10H7 raised the copied token's probability on only 5/8 prompts, even
  though its direct effect is always negative. This is consistent with compensation by other heads (11.10 has the
  next-highest OV score among layer-10/11 heads). It is an honest partial result inside a passed claim, whose criterion
  was the direct effect.
