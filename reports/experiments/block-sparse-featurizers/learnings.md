# Learnings: Block-sparse featurizers

- Matching block size to concept dimension is what makes BSFs work. Our toy (32 spheres) is simpler than the paper's
  (128 factors, half 1-D atoms, the rest mixed manifolds), and our TopK baseline applies a ReLU before top-k while the
  paper's is a signed absolute-TopK (independent audit, 2026-11-29; the audit row reruns it). The original comparison
  was therefore tilted toward the BSF.
