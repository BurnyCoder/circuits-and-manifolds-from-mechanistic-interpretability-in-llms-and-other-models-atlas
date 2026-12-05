# Progress

Updated 2026-12-05 (CET), after the third independent audit. Plan: [plan.md](plan.md) · pre-stated criteria and dated amendments:
[planned-runs.md](planned-runs.md) · results: [experiments/experiments.md](experiments/experiments.md) · live site:
https://burnycoder.github.io/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/

## Status at a glance

| Phase | State |
|---|---|
| Repo, environment, site, GitHub Pages | ✅ live |
| Literature + state-of-the-art review | ✅ all external citation URLs resolve; content fact-check of the 33 entries done, 22 fixes applied ([reviews/fact-check.md](reviews/fact-check.md)) |
| Pre-stated criteria + dated amendments (batches 1–5) | ⚠️ the methods review found several analyses changed after results had been seen; those rows are flagged post-hoc and excluded from the tally ([planned-runs.md](planned-runs.md#post-review-disclosures-and-control-fixes-2026-11-28)) |
| Full runs: all 26 recomputed / re-aggregated entries | ✅ results in `results/`; scoreboard in README and experiments.md |
| Experiment reports + learnings for every entry | ✅ |
| Redraws (7: 5 closed models, 2 open models too large for our GPU) | ✅ |
| Model Explorer (General neural network / LLM / transformer views + 15 models) | ✅ |
| Hugging Face collection (grokking ×3, Mess3, world model) | ✅ |
| RunPod paper-scale tier (≤ $20) | ⏳ launcher and spend guard ready; needs `RUNPOD_API_KEY` in `.env` |
| Fact-check, adversarial methods review in `reports/reviews/` | ✅ done; controls fixed (random-init, norm-matched, label-shuffled, untrained encoder, random channels) and 8 entries rerun |
| Review follow-ups (CIs everywhere, larger n, new pre-stated tests for post-hoc rows) | ✅ 2026-11-28: 18 confirmatory tests and 9 control fixes pre-registered (`3090314`), implemented (`b4059db`), smoke-tested and run in full (21 entries, clean `src/`); CIs in all entries except those listed in M8; status per item in [reviews/response-to-review.md](reviews/response-to-review.md) |
| Independent audit (2026-11-28/29) | ✅ every entry, redraw, review and page re-checked against the papers and `results/`; 2 code bugs fixed (manifold-steering E_BC, J-lens layer indexing), 9 paper-faithful audit rows and 6 bug-fix amendments pre-registered (`8590e27`) and run; ~50 prose and ~30 citation corrections; tally corrections; [reviews/independent-audit-2026-11-28.md](reviews/independent-audit-2026-11-28.md) |
| Second independent audit (2026-11-29) | ✅ every verdict row re-derived from code and results (all follow; tally reproduced); eight source-level audits without using earlier reviews; verdict logic made to match the pre-stated text, Othello error metric and SAE-features background fixed, ActAdd control fixed, reported additions and a circularity audit row pre-registered (`b866544`, `5bb7448`) and run on 16 entries; label patches for 5 entries; ~70 text and citation corrections; [reviews/independent-audit-2-2026-11-29.md](reviews/independent-audit-2-2026-11-29.md) |
| Third independent audit (2026-12-05, no GPU) | ✅ every verdict row re-derived and every claim source-checked with fresh agents; copy-suppression word-level control re-analysis pre-registered and rerun on the CPU (19/24, post-hoc); the QK comparator corrected (top-10 95.72% vs diagonal-max 71.24%); notes on four insensitive rules; 35 criterion and 13 published label patches; README, glossary, evidence labels, model specs, redraws and both literature reviews corrected; counted tally unchanged ([reviews/independent-audit-3-2026-12-05.md](reviews/independent-audit-3-2026-12-05.md)) |
| Stretch entries | ⏳ |

Roughly 90% of the plan is done. Remaining: a few review items (CIs for belief-fractal and colour-bicone, attribution
interventions, a 64-D PCA steering subspace), the optional RunPod tier (needs `RUNPOD_API_KEY`), and the stretch entries.

**Confirmatory tests (2026-11-28, pre-registered before running):** counts are generated in the README scoreboard.
Passes: multilingual overlap above unrelated graphs, an SAE
sparsity optimum over held-out seeds, block-sparse featurizers on superposed inputs, fluent refusal-ablated text, IOI
faithfulness with (head, position) nodes, no colour bicone in a random-init VAE. Fails: the two-hop attribution path is
not specific to the intermediate (a test that, the audit found, could not discriminate); an untrained InceptionV1 is
more orientation-harmonic than the trained one; no SAE shattering at small k; weak behaviour–activation geometry on
fresh stories. Partial or inconclusive: a piecewise-linear path through the same weekday centroids does about as well as
the manifold spline (the spline wins at one layer of three, after the first audit's E_BC fix); calculator (parity and
mod-10 only); helix (beats random 9-D but not PCA-9); emotions (the danger signal also rises for sugar); copy suppression
(the copied token is pushed down more than a control token in only 15 of 24 prompts, and the head also pushes most
control tokens down; the third audit found that 4 of the 9 failing prompts use a prompt word in another form as the
control); J-lens on 24 fresh two-hop prompts (better than the logit lens on 13, worse on 8, sign test p = 0.38);
linebreak ×2 and stories decodability (CIs straddle the bar). Block-sparse featurizers pass on
superposed inputs only against our ReLU-TopK baseline (the paper's absolute-TopK baseline nearly matches them).

**Negative results from the review reruns:** two new controls fail and weaken earlier passes. Random InceptionV1
channels are nearly as orientation-harmonic as the curve neurons (block-sparse featurizers), and an untrained encoder
gives the same spline isometry as the trained mountain-car world model. Othello-GPT's corrected random-init control
rises to about 72% but the trained model's 98.9% still passes; refusal's label-shuffled control passes.

## Results

Generated tables: [README scoreboard](../README.md#results-so-far). The README's "In plainer language" section lists
what held up and what did not, with a link to each entry report.
