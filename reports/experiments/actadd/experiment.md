# Experiment: Activation addition (ActAdd)

Code [`src/atlas/entries/actadd.py`](../../../src/atlas/entries/actadd.py) (the docstring gives the full method) · site
data `site/public/data/actadd.json` · page `#/entry/actadd` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

Can adding the activation difference of a contrast prompt pair steer GPT-2 XL's topic and sentiment (Turner et al. 2023, [arXiv 2308.10248](https://arxiv.org/abs/2308.10248))?

## Setup

GPT-2 XL in bfloat16; steering vectors from "I talk about weddings constantly" − "I do not …" (layer 20) and "Love" − "Hate" (layer 6), added to the first prompt positions with coefficients 0–8; 8 samples × 3 prompts per setting, the paper's sampling settings; norm-matched random-vector control; topic adherence by keyword, sentiment by a DistilBERT SST-2 classifier.

The random control is norm-matched over the content positions only: the steering vector's BOS row is zero (both
prompts of a pair start with BOS), and the control is zeroed there too. Before the second independent audit
(2026-11-29), part of the control's norm sat on BOS (about half of it for the 2-position Love − Hate vector).

Layer and coefficient sources: arXiv v1 Table 1 shows Love − Hate on "I hate you because" but gives no layer; layer 6
comes from v1's remark that the Love vector is most effective at layer 6 (the "layer 6, c = 5" setting is from the
authors' LessWrong post). The paper's weddings layer sweep (§4.1.3, Fig. 3) rises until layer 6 and then declines;
the grid c ∈ [3, 20], l ∈ [6, 24] in its Reproducibility Statement is for the qualitative examples. The weddings
vector we use ("I talk about weddings constantly" − "I do not talk about weddings constantly", layer 20, c = 4) is the
example from the authors' [LessWrong post](https://www.lesswrong.com/posts/5spBue2z2tw4JuDCx/steering-gpt-2-xl-by-adding-an-activation-vector),
not the paper's quantitative "weddings" − " " sweep.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Adding a 'weddings' vector steers the topic | > 90% of completions with wedding words vs ~2% unsteered at the best layer, for a 'weddings' − ' ' vector (Turner et al. §4.1, Fig. 3) | wedding words in 0% [0, 14] of completions unsteered → 75% [55, 88] at c = 4 (random vector 0% [0, 14]); best 92% (n = 24 per cell from 3 prompts; Wilson 95% CIs assume independent completions) | c = 4 rate ≥ 50% and ≥ 30 points above both the unsteered and random-vector rates (≥ 15 points above both = partial) | ✅ pass |
| A 'Love − Hate' vector makes text more positive | Love − Hate turns 'I hate you because' positive (Turner et al. arXiv v1, Table 1, qualitative; layer 6 from v1's remark that the Love vector works best there) | positive sentiment 54% [35, 72] → 42% [24, 61] at c = 4 (random vector 54% [35, 72]; n = 24 per cell; Wilson 95% CIs) | ≥ 20 points above both baseline and random vector | ❌ fail |
<!-- /table:replication -->

## Interpretation

The weddings vector steers the topic: on-topic completions rise steeply with the coefficient (best coefficient 92%), while the random vector does nothing. The paper's > 90% is for a different vector ("weddings" − " ") at its best layer, so the match is in kind, not a like-for-like number. The Love − Hate vector does not shift classifier-measured sentiment at any coefficient in our setup (fail). For GPT-2-XL the paper shows this vector only as examples (arXiv v1); its quantitative sentiment and toxicity results are on OPT-6.7B and LLaMA-3 (§4.3–4.4).

## Limitations

- Sentiment is measured on prompt + completion; negative prompts ("I hate you because") anchor the classifier.
- 24 completions per setting from 3 prompts; the Wilson intervals treat completions as independent and are therefore too narrow.
- Our wedding-word list differs from the paper's (fn. 4).

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `wedding_base` | 0.0 |
| `wedding_c4` | 0.75 |
| `wedding_rand_c4` | 0.0 |
| `wedding_max` | 0.916667 |
| `love_base` | 0.541667 |
| `love_c4` | 0.416667 |
| `love_rand_c4` | 0.541667 |
| `coef_max` | 8 |
| `n_per_prompt` | 8 |
<!-- /table:summary -->
