# Learnings: The Jacobian lens / global workspace (open model)

- Tokenizers decide which probes are possible: "21" and "42" are not single tokens in Qwen3.
- Two swap implementations agreeing did not make the negative result robust: both shared a layer-indexing bug (the lens
  was applied one block early) and neither was the paper's procedure. With the indexing fixed and the paper's
  pseudoinverse swap, swaps succeed in most prompts (independent audit, 2026-11-29). Agreement between implementations
  only helps when they do not share an assumption.
