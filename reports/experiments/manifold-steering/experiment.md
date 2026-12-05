# Experiment: Steering along manifolds

Code [`src/atlas/entries/manifold_steering.py`](../../../src/atlas/entries/manifold_steering.py) (the docstring gives the full method) · site
data `site/public/data/manifold-steering.json` · page `#/entry/manifold-steering` · pre-stated criteria and dated amendments:
[`reports/planned-runs.md`](../../planned-runs.md).

## Question

Does steering along the curved weekday manifold move the output through intermediate days, and stay closer to normal behaviour, than straight-line steering (Wurgaft et al. 2026, [arXiv 2605.05115](https://arxiv.org/abs/2605.05115))?

## Setup

Qwen3-1.7B on day-arithmetic prompts it solves. Answer-day centroids from correctly answered prompts at layers 22/24/26, chosen by an endpoint check of where the subspace is causal. Periodic cubic spline through the centroids in their 6-D span; for every pair of days 2–3 apart, outputs along the spline arc vs the chord. Measured: the fraction of path points predicting an intermediate day, and the Bhattacharyya distance to the behaviour manifold.

## Results vs published claims

<!-- table:replication -->
| Claim | Published | Ours | Criterion | Verdict |
|---|---|---|---|---|
| Steering along the manifold stays on the behaviour manifold | weekdays, Llama-3.1-8B: E_BC 0.34 (manifold) vs 0.93 (linear) | Qwen3-1.7B layer 24: E_BC 0.029 [0.025, 0.034] (manifold) vs 0.049 [0.044, 0.056] (linear) over 112 paths from 28 source prompts (95% CIs over source prompts) | manifold E_BC < 0.7 × linear E_BC (< linear = partial) | ✅ pass (post-hoc: layers 22–26 chosen after failing full-mode runs at layers 12–20) · confirmatory re-test: 🟡 partial |
| Manifold paths pass through the intermediate days | manifold steering moves Mon → Tue → Wed; linear steering cuts across | fraction of path points predicting an intermediate day: 53% [50, 55] (manifold) vs 1% [0, 1] (linear); piecewise-linear through the same centroids 52% | manifold ≥ linear + 15 points (> linear = partial) | ✅ pass (post-hoc: layers 22–26 chosen after failing full-mode runs at layers 12–20) |
| Confirmatory: the smooth manifold path beats a piecewise-linear path through the same centroids | the data-driven manifold geometry, not just visiting the right points, keeps behaviour on its manifold (Wurgaft et al.) | E_BC(spline) − E_BC(piecewise-linear), mean over paths [95% CI over source prompts]: L22 -0.003 [-0.004, -0.002]; L24 +0.000 [-0.001, +0.001]; L26 +0.001 [-0.001, +0.002] | CI below 0 at all of layers 22, 24, 26; partial at 1–2 (pre-stated 2026-11-28) | 🟡 partial |
| Audit: steering along the manifold with the paper's behaviour simplex (7 days + 'other') | weekdays, Llama-3.1-8B: E_BC 0.34 (manifold) vs 0.93 (linear); behaviour space includes an 'other' class (Wurgaft et al. §2.1, App. A) | Qwen3-1.7B layer 24: E_BC 0.039 [0.028, 0.053] (manifold) vs 0.064 [0.050, 0.082] (linear), full-softmax day probabilities plus 'other' mass, same paths | manifold E_BC < 0.7 × linear E_BC (< linear = partial; pre-stated 2026-11-29, audit re-analysis) | ✅ pass (post-hoc: audit re-analysis (2026-11-29): paper-faithful variant written after the original results were seen) |
<!-- /table:replication -->

## Interpretation

Exploratory; both rows are post-hoc. The steering layers moved from 12/16/20 to 22/24/26 after two full runs at the
earlier layers had failed both claims; the endpoint check that motivated the move is now in the code and its result is
in the summary table (`endpoint_by_layer`: writing a day's centroid controls the answer only from layer 22 on). The
via-intermediate "pass" mostly reflects how the paths are built: the spline passes exactly through the intermediate
centroids, while a chord between two vertices of the centroid simplex never passes a third. With the corrected E_BC
(see below), the manifold path stays closer to the behaviour manifold than the straight line at every layer
(`E_manifold` vs `E_linear` at the verdict layer; ratio about 0.60 at layers 22–26: 0.597 at the verdict layer 24 from the stored values, and 0.61 and 0.60 at layers 22 and 26 from the site file's 3-digit values; vs ≈ 0.37 for Llama in the paper); the verdict layer is the one with the best E_BC ratio,
i.e. selected on the outcome, but the ratio is similar at all three layers. Only the ratio is compared with the paper:
our E_BC magnitudes (about 0.03–0.05) are about 10–20× smaller than the paper's 0.34 / 0.93 and not comparable. The
independent audit (2026-11-29) confirmed that our E_BC follows Eq. 3 (nearest manifold point; the mean over path
points approximates the integral), but the behaviour simplex differs (the pre-stated rows renormalise the 7 day
probabilities; the paper uses full-softmax day probabilities plus "other", as the audit row does), and so do the model,
layer and subspace. Details:
[methods review](../../reviews/methods-review.md), M2.

**E_BC bug and rerun (independent audit, 2026-11-29).** `bc_dist` returned `-np.log(BC).min()`, which Python reads as
`-(np.log(BC).min())`: the Bhattacharyya distance to the *farthest* point of the behaviour manifold, not the nearest
(Wurgaft et al. Eq. 3; our own docstring). The fix (with a unit test) is a dated bug-fix amendment pre-registered before
the rerun. Before the fix: row 1 failed (E_BC 1.648 manifold vs 1.504 linear) and the confirmatory row failed (spline
worse than the polyline at every layer, CIs above zero). After the fix: row 1 passes (post-hoc) and the confirmatory row
is partial.

**Confirmatory test (pre-stated 2026-11-28): partial (after the fix).** The review's control, a piecewise-linear path
through the same day centroids (reaching each intermediate centroid at the same t as the spline), evaluated at all
three layers with 4 source prompts per day (112 paths per layer). The spline is closer to the behaviour manifold than
the polyline at layer 22 (CI below zero) and indistinguishable at layers 24 and 26 (`spline_vs_polyline`); both are far
closer than the straight chord. The polyline visits intermediate days about as often as the spline (row 2). So in
Qwen3-1.7B, with a 6-D centroid subspace, most of the benefit over linear steering comes from passing through the day
centroids; the smooth curve between them adds little. This is weak support for the paper's "data-driven manifold
geometry" claim at this scale and setup.

**Audit re-analysis (post-hoc).** With the paper's behaviour simplex (seven day probabilities from the full softmax plus
an "other" class), the manifold path again stays closer than the linear path (`E_manifold_other` vs
`E_linear_other`).

## Limitations

- The 6-D centroid span replaces the paper's 64-D PCA (too few prompts for it).
- The pre-stated rows use a 7-day behaviour simplex; the paper's has an "other" class (audit row).
- To do: a 64-D PCA subspace with many more prompts, as in the paper.

## All summary values

<!-- table:summary -->
| Key | Value |
|---|---|
| `layer` | 24 |
| `accuracy` | 0.68254 |
| `E_manifold` | 0.02937 |
| `E_linear` | 0.049219 |
| `via_manifold` | 0.526786 |
| `via_linear` | 0.007555 |
| `n_paths` | 112 |
| `spline_vs_polyline` | L22 -0.003 [-0.004, -0.002]; L24 +0.000 [-0.001, +0.001]; L26 +0.001 [-0.001, +0.002] |
| `n_layers_spline_better` | 1 |
| `E_manifold_other` | 0.039298 |
| `E_linear_other` | 0.063886 |
| `endpoint_by_layer` | L12 0.00, L16 0.00, L20 0.07, L22 0.86, L24 1.00, L26 1.00 |
<!-- /table:summary -->
