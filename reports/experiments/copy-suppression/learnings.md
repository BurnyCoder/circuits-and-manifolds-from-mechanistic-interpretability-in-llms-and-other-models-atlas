# Learnings: copy suppression

- **Effective embedding.** The paper's App. I defines MLP0(W_E) with layer-0 attention ablated, and
  `get_effective_embedding` defaults to that (`use_codys_without_attention_changes=True`). The authors' notebook that
  prints the §3.1–3.2 numbers
  ([section_41_42.ipynb](https://github.com/callummcdougall/SERI-MATS-2023-Streamlit-pages/blob/main/transformer_lens/rs/callum2/ov_qk_circuits/section_41_42.ipynb))
  passes False and adds a layer-0 self-attention term. We used the attention variant (plus b_V, b_O) and added the mean
  positional embedding; the first audit row drops the positional term and uses all tokens, and the second audit reports
  the attention-free definition next to it. The second audit's lesson was "read a helper's defaults, not one call
  site"; the third audit reverses it: the default is not what produced the published number, the notebook's call site
  is. Read the call site that printed the number.
- **QK statistic mismatch (third audit).** The notebook prints two QK numbers: diagonal-max 71.24% and diagonal in the
  row's top 10, 95.72%. The paper's §3.2 reports the 95.72% as "the largest in their respective rows". We compared our
  diagonal-max (80.3% full vocabulary) with 95.72% for two audits and called the gap unexplained; like for like, ours is
  80.3% vs 71.24% and 97.4% vs 95.72%.
- **Token-id controls (third audit).** The confirmatory control is filtered by token id, so in 4 of the 9 failing
  prompts it is the prompt's own word in another form (" Alice" for "Alice", " King", " doors", " passwords"). A
  word-level control gives 19 of 24 (post-hoc row; the counted verdict stays partial).
- **Row vs column ranking was a false distinction.** The paper ranks each column of W_U·W_OV·MLP0(W_E), whose columns
  are source tokens, so it ranks each source token's effect over all outputs: the same as our "row" ranking. We had
  described the two as different views; the independent audit (2026-11-29) found they are one statistic. Lesson: check
  the orientation of a matrix before calling two rankings different.
- **Partial behavioural effect.** Zero-ablating L10H7 raised the copied token's probability on only 5/8 prompts, even
  though its direct effect is always negative. This is consistent with compensation by other heads (11.10 has the
  next-highest OV score among layer-10/11 heads). It is a partial result inside a passed claim, whose criterion was the
  direct effect. That criterion is weak: the head's direct effect is negative on most control tokens too (confirmatory
  row), so a negative direct effect alone does not show copy suppression (second audit).
