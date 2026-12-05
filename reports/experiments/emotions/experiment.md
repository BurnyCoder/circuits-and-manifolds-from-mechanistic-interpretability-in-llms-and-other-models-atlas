# Experiment: Emotion vectors (open model)

Code [`src/atlas/entries/emotions.py`](../../../src/atlas/entries/emotions.py) (the docstring gives the full method) · site
data `site/public/data/emotions.json` · page `#/entry/emotions` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

Do emotion vectors in an open model organize like human emotions, react to situations, and causally shift preferences (Sofroniew et al. 2026, [Transformer Circuits](https://transformer-circuits.pub/2026/emotions/index.html))?

## Setup

Qwen3-1.7B wrote short stories for 71 emotions (the 71 of our 79 emotion words that have Warriner norms) × 12 topics × 2 (71 × 24 = 1,704 stories generated; 1,651 kept after dropping stories that use the emotion word or have 200 characters or fewer) and neutral texts. Emotion vectors are mean layer-18 residuals over each emotion's stories, minus the overall mean, with neutral-text PCs projected out. Analyses: PCA vs human valence/arousal norms (Warriner et al.) with a shuffled-label control; a medicine-dose sweep; a preference test adding blissful/hostile vectors to one option of a forced choice, with a random-vector control.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| The main axis of emotion space is valence | PC1 26% of variance; r = 0.81 with human valence (Claude Sonnet 4.5) | PC1 48% of variance; \|r\| = 0.94 [0.92, 0.96] with human valence (shuffled-label 95th pct 0.12); 71 emotions, 1651 stories | \|r\| ≥ 0.6 and above the shuffled-label 95th percentile (above the 95th percentile only = partial) | ✅ pass |
| The second axis is arousal | PC2 15%; r = 0.66 with human arousal | PC2 9% of variance; \|r\| = 0.06 with human arousal | \|r\| ≥ 0.4 (≥ 0.25 = partial) | ❌ fail |
| Emotion vectors track danger in the user's situation | 'afraid' rises and 'calm' falls with the Tylenol dose (Fig. 3) | slope per decade of dose: afraid +4.74, calm -7.28 | afraid slope > 0 and calm slope < 0 | ✅ pass · confirmatory re-test: 🟡 partial |
| Steering with emotion vectors shifts preferences | blissful steering on an option raises its Elo (+212), hostile lowers it (−303) | P(choose A): baseline 0.54, +blissful on A 0.55, +hostile on A 0.54, random vector 0.53 (shifts from baseline, 95% CI over 120 pairs: blissful [-0.002, +0.010], hostile [-0.003, +0.008], random [-0.018, -0.006]) | blissful > baseline > hostile, each by ≥ 0.05, with \|random − baseline\| < 0.05 (ordering only = partial) | ❌ fail |
| Confirmatory: emotion vectors track danger, not the size of the number | 'afraid' rises and 'calm' falls with the Tylenol dose (Fig. 3) | slope of the afraid − calm projection per decade of dose, mean over 8 templates: Tylenol +6.52 (permutation p 0.0001), sugar +4.57; Tylenol − sugar p 0.1042 (pre-stated dose-shuffle null, which tests 'no dose trend' rather than equal slopes; tests of equal slopes, reported: condition swap p 0.2148, paired sign-flip over templates p 0.0273) | Tylenol slope > 0 with p < 0.05 and Tylenol − sugar > 0 with p < 0.05; partial if only the first (pre-stated 2026-11-28) | 🟡 partial · ⚠ the pre-stated null shuffles dose order, so its difference p tests 'no dose trend' rather than equal slopes; two valid tests of equal slopes (condition swap, paired sign-flip over templates; row text) disagree at the 0.05 level (one below, one far above), so whether Tylenol beats sugar depends on the test |
<!-- /table:replication -->

## Interpretation

Valence replicates strongly: the first principal axis is pleasant ↔ unpleasant, far above the shuffled-label null
(|r| over 71 emotions with Warriner norms; the paper's 0.81 is over 45 emotions and a different human study, so the two
correlations are not directly comparable). The dose-sweep pass carries little weight: it is the sign of two slopes over 7
single prompts with no control prompt, and because "afraid" and "calm" sit at opposite ends of the valence axis their
slopes are strongly anti-correlated, so a joint pass by chance is closer to 50% than 25%. PC2 does not track arousal
(only PC2 was tested, so this does not show that no arousal direction exists), and steering an option with blissful or hostile vectors does not change which option the model
picks. One hypothesis (not tested) is that a 1.7B model's emotion space is dominated by valence; PC2 still holds
noticeable variance. Details: [methods review](../../reviews/methods-review.md), M12.

**Confirmatory dose test (pre-stated 2026-11-28): partial.** Eight phrasings × seven doses, with "{d} mg of sugar" as a
benign control using the same numbers, scored by the slope of the afraid − calm projection over log dose (which removes
the anti-correlation problem above). The Tylenol slope is positive and far outside a dose-order permutation null
(`dose_slope_tylenol`, `dose_p_tylenol`), but the sugar slope is about 70% as large (`dose_slope_sugar`) and clearly
positive on its own. The pre-stated test of the difference (`dose_p_diff`) shuffles dose order, so it tests "no dose
trend", not equal slopes (second independent audit, 2026-11-29). Two valid tests of equal slopes are now reported and
disagree: swapping the conditions within each template × dose cell (`dose_p_diff_condition_swap`) and an exact paired
sign-flip over the 8 templates (`dose_p_diff_signflip`). Whether the Tylenol − sugar difference is significant
therefore depends on the test; the pre-stated verdict (partial) stands. A large part of the original single-prompt
pass is a response to large numbers in a worried question; whether danger adds anything is unresolved (a
non-significant positive difference is not evidence of no effect). The preference-test
shifts now carry paired bootstrap CIs over the 120 activity pairs; the blissful and hostile CIs include zero, while
the random vector's small negative shift does not, so steering with an emotion vector at this strength moves the choice
less than a random vector of the same norm.

## Limitations

- Self-generated, stereotyped stories; one model; one layer.
- The preference test is a forced A/B choice, not the paper's Elo tournament, and its steering is weaker than the paper's
  (one layer; scale = median norm of story-mean vectors vs 0.5 × each layer's mean residual norm across middle layers).
- Vectors average from token 20 (paper: 50); the Tylenol prompt says "headache" (paper: "back pain").
- The benign control is sugar rather than the review's suggested water, because 8–16 litres of water is itself dangerous
  (water intoxication); sugar stays harmless over the whole dose range.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `n_emotions` | 71 |
| `n_stories` | 1651 |
| `var_pc1` | 0.47746 |
| `var_pc2` | 0.088475 |
| `r_valence` | 0.943759 |
| `r_arousal` | 0.063154 |
| `null_valence_p95` | 0.118639 |
| `afraid_slope` | 4.736686 |
| `calm_slope` | -7.275177 |
| `pref_base` | 0.541102 |
| `pref_blissful` | 0.545317 |
| `pref_hostile` | 0.543841 |
| `pref_random` | 0.529033 |
| `layer` | 18 |
| `r_valence_lo` | 0.917923 |
| `r_valence_hi` | 0.964248 |
| `dose_slope_tylenol` | 6.515634 |
| `dose_slope_sugar` | 4.57403 |
| `dose_p_tylenol` | 0.0001 |
| `dose_p_diff` | 0.10419 |
| `dose_p_diff_condition_swap` | 0.214779 |
| `dose_p_diff_signflip` | 0.027344 |
<!-- /table:summary -->
