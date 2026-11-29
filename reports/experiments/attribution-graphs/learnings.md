# Learnings: attribution graphs

- **Do not publish on the user's behalf.** Neuronpedia's graph-generation API would create public graphs under the
  user's account, so we only fetch existing public graphs read-only.
- **Path detection needs per-target thresholds.** A global edge threshold found 0 two-hop paths because edge magnitudes
  vary by orders of magnitude across layers. Keeping edges ≥ 5% of each target's strongest incoming edge recovers them.
- **Labels.** Raw graph JSON has feature indices only. Neuronpedia's feature endpoint provides auto-interp explanations.
- **Uncurated graphs.** Graphs without supernodes are pruned to the 30 most influential features, which keeps the
  viewer readable.
- **Error nodes.** Error nodes supply about a quarter of the direct input to the logits (`error_share_median`): the
  replacement model explains only part of the computation. (This is a direct-edge share, not the paper's completeness
  score, which weights all nodes by their influence on the logits.)
- **A permutation test needs enough units.** With 8 labelled groups, a label-permutation p-value cannot go below about
  1/8, so a pre-stated "p < 0.05 in every graph" was impossible for the Dallas graph. Check the attainable minimum of a
  null before pre-registering a threshold on it (independent audit, 2026-11-29).
