# Learnings: The Jacobian lens / global workspace (open model)

- Tokenizers decide which probes are possible: "21" and "42" are not single tokens in Qwen3.
- Two swap implementations agreeing did not make the negative result robust: both shared a layer-indexing bug (the lens
  was applied one block early) and neither was the paper's procedure. With the indexing fixed and the paper's
  pseudoinverse swap, the swap succeeds in most of the 8 prompts at the best of 6 layers (independent audit,
  2026-11-29). Agreement between implementations only helps when they do not share an assumption.
- A bug fix does not move every result the same way. Fixing the layer indexing improved the swaps (1/8 → 2/8 top-5 for
  both the projection and NNLS swaps) but shrank the J-lens's rank advantage (row 1 medians 4 vs 9 → 7 vs 9;
  confirmatory sign test 16 vs 6, p = 0.0525 → 13 vs 8, p = 0.383; `git show f9ff0ec:results/jlens/replication.json`).
- Best-of-layers selection needs disclosing: the swap rows take the best of 6 layers, and only layer 9 reaches the
  partial bar.
