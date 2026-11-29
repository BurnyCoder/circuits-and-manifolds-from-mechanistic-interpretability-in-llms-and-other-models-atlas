# Learnings: Othello-GPT

- **Relative vs absolute board.** Absolute (black/white) probes plateau around 75% while relative (mine/theirs) probes
  reach ~99%. This reproduces Nanda et al.'s reframing and explains why Li et al. needed non-linear probes for the
  absolute board.
- **Majority-class baseline.** Accuracy over all squares includes many empty squares, so a probe that knows nothing
  scores ~54%. We added occupied-square accuracy (`occ_acc_best`) and two controls (random-init model, shuffled labels)
  to make the baseline explicit.
- **Intervention strength.** A linear flip at one layer roughly halves the error. Editing many layers does much better:
  Li et al.'s gradient edit from layer 4 onward (0.12) and Nanda et al.'s linear addition at every layer (0.10). The
  number of edited layers is a plausible cause of the gap, but our edit also differs in kind (a mirror at one position),
  so the cause is untested. We report the weaker effect as it is.
- **Read the metric's definition, not its name** (second audit). Our "Li et al. error" divided the symmetric difference
  by 2, which counts false positives only; the papers count false positives + false negatives. With k = |legal| the two
  counts are equal, so the halving was invisible in any ratio and the verdict was unaffected, but every comparison with
  the published 0.10 / 0.12 was off by 2×.
- **Engine correctness.** `tests/test_othello.py` checks flips, passes and the opening. The model's near-zero illegal
  top-1 rate on our games is an independent check that our engine matches the training distribution.
