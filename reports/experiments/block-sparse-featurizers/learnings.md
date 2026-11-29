# Learnings: Block-sparse featurizers

- Matching block size to concept dimension is what makes BSFs work. Our toy (32 spheres) is simpler than the paper's
  (128 factors, half 1-D atoms, the rest mixed manifolds), and our TopK baseline applies a ReLU before top-k while the
  paper's is a signed absolute-TopK (independent audit, 2026-11-29). The audit row reran it: the absolute-TopK SAE
  matches the BSF on our toy (median R² 1.00 isolated, 0.97 superposed), so the pre-stated passes depended entirely on
  the weaker baseline, and a 32-sphere toy is too easy to separate the two methods.
