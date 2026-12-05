# Learnings: Emotion vectors (open model)

- Every prompt and story is now logged in full (1,824 generations: 71 emotions × 24 = 1,704 stories plus 120 neutral texts). The first version logged only a sample. The emotion list has 79 words, of which 71 have Warriner norms.
- Quick mode has to include every emotion that later tests need, or those tests silently return NaN.
- A permutation null tests only the hypothesis its shuffle makes exchangeable. Shuffling dose order tests "no dose trend", not "equal Tylenol and sugar slopes" (second independent audit, 2026-11-29). Two valid tests of equal slopes (condition swap within template × dose cells; paired sign-flip over the 8 templates) disagree (sign-flip p = 0.027, condition swap p = 0.215; `dose_p_diff_signflip`, `dose_p_diff_condition_swap`), so whether the difference is significant depends on the test; the pre-stated verdict (partial) stands.
- One principal component is not a whole space: "PC2 does not track arousal" is what was tested, not "there is no arousal direction".
