"""Which verdict rows are post-hoc, and why; plus notes and re-test links (one auditable list, not flags in modules).

Local context: a row is *post-hoc* when the analysis behind it (metric, layer choice, selection rule or criterion) was
defined or changed after results for that claim had been seen, in a smoke test or a full run. Fixes of demonstrable
bugs that do not depend on the outcome (tokenization, attention-sink outliers, train/test leakage, out-of-memory) do not
make a row post-hoc; they are listed as amendments in reports/planned-runs.md. Post-hoc rows stay visible everywhere but
are excluded from the pre-stated tally (atlas.report, the site's Replications page).
Notes (NOTES) and re-test links (RETESTS) were added by the independent audit (2026-11-28): they annotate rows without
changing verdicts or the tally.
Global context: applied to every entry's replication rows by common.io.write_entry; `python -m atlas.common.post_hoc`
re-applies it to existing results without re-running models. Added 2026-11-28 after the independent methods review
(reports/reviews/methods-review.md).
"""

from __future__ import annotations

import json

# slug -> {claim prefix -> reason}
POST_HOC: dict[str, dict[str, str]] = {
    "attribution-graphs": {
        "Two-hop": "criteria written after three runs had moved this result from 0/3 to 3/3",
        "Multilingual": "criteria written after the runs had been seen",
    },
    "sae-manifolds": {
        "Subspace capture": "metric switched to restricted R² after a full run whose log showed its peak",
        "Sparsity moves": "claim restated (direction corrected) after a full run",
    },
    "manifold-steering": {
        "Steering along": "layers 22–26 chosen after failing full-mode runs at layers 12–20",
        "Manifold paths": "layers 22–26 chosen after failing full-mode runs at layers 12–20",
    },
    "sae-features": {
        "Adding an SAE": "feature-selection rule changed twice after smoke tests that showed steering outcomes",
        "Feature steering": "feature-selection rule changed twice after smoke tests that showed steering outcomes",
    },
    "calculator-probes": {
        "Base-10 periods stand out": "peak-score analysis added after the pre-stated ranking failed",
    },
    "jlens": {
        "The J-lens surfaces": "arithmetic case removed from the metric after its ranks had been seen",
        "Swapping J-space": "paper-style swap added after the pre-stated swap failed",
    },
    "stories-in-space": {
        "Behaviour and activation": "RSA replaced the centroid analysis after the smoke test",
    },
    "refusal-direction": {
        "Control: a label-shuffled": "stronger control added after the methods review",
    },
    "world-model": {
        "Control: the isometry": "control added after the methods review",
    },
    "block-sparse-featurizers": {
        "Control: random mixed3b": "control added after the methods review",
    },
    "calendar-circles": {
        "The circle is causally": "day-arithmetic templates changed after the smoke test showed this test failing",
    },
    # Descriptive rows: no criterion was written in planned-runs.md, and the companion project's results were known.
    "grokking-runs": {
        "Grokking replicates across seeds": "descriptive row: no pre-stated criterion; companion results known in advance",
        "A handful of key frequencies": "descriptive row: no pre-stated criterion; companion results known in advance",
        "Controls: no weight decay": "descriptive row: no pre-stated criterion; companion results known in advance",
        # Independent audit 2026-11-28: planned-runs.md ("Grokking progress measures") states these criteria were written
        # after the companion's 11/11 verdicts for H1 and H2 had been read, the same reason that makes rows 1-3 post-hoc.
        "Restricted loss falls": "not blind: the companion's 11/11 verdict was known before the criterion was written",
        "Excluded loss rises": "not blind: the companion's 11/11 verdict was known before the criterion was written",
    },
    # Third independent audit (2026-12-05): its own re-analysis row was written after the confirmatory row's controls had
    # been seen (overrides the shared AUDIT_REASON, whose date belongs to the first audit's rows).
    "copy-suppression": {
        "Audit: L10H7 suppresses the copied token below a word-level": "audit re-analysis (2026-12-05, third audit): word-level "
        "control written after the confirmatory row's controls were seen",
    },
}

# slug -> {claim prefix -> note}. Notes never change a verdict or the tally. They say what a verdict does *not* show:
# a pass that a later control undercuts, or a fail whose test could not have detected the claimed effect. Added by the
# independent audit (reports/reviews/independent-audit-2026-11-28.md), where each note's evidence is listed.
NOTES: dict[str, dict[str, str]] = {
    "block-sparse-featurizers": {
        "Blocks capture": "undermined by the audit row: with the paper's absolute-TopK baseline (signed codes) the SAE matches "
        "the BSF on this toy, so the pass depended on our weaker ReLU-TopK baseline",
        "Confirmatory: blocks beat": "undermined by the audit row: with the paper's absolute-TopK baseline the SAE nearly "
        "matches the BSF on superposed inputs too, so the pass depended on our ReLU-TopK baseline",
        "InceptionV1 curve responses": "undermined by controls: the shuffled-orientation null cannot fail by construction, and "
        "an untrained InceptionV1 is at least as harmonic (confirmatory control row), so this measure tracks stimulus smoothness",
    },
    "world-model": {
        "Distances along the manifold": "undermined by control: the untrained encoder's latents give an equally isometric "
        "position curve (control row)",
        "The world model's latents encode": "the fail comes from the pre-stated control: an untrained encoder already decodes "
        "position (the car is a visible blob). Velocity, not part of the criterion, is near zero on our single-frame latent, "
        "while the paper reports R² ≈ 0.90 from its single-frame latent (Wurgaft et al. App. B.1): unexplained",
    },
    "belief-fractal": {
        "Belief states are linearly decodable": "criterion unattainable: with the untrained control at R² 0.932, a pass needed "
        "R² ≥ 1.23 and a partial ≥ 1.13, above the maximum of 1 (second audit). The current token alone determines most of the "
        "belief, so the untrained network already decodes it well; the fail shows the test was insensitive, not that beliefs are absent",
    },
    "number-helix": {
        "Number embeddings are periodic": "the pre-stated top-4 counts low-frequency periods (100, 50, 33), which the paper treats "
        "with caution (§4.2), and uses raw embeddings over 0-99 instead of the layer-0 output; see the audit re-analysis row",
    },
    "calculator-probes": {
        "Addition results are encoded": "long periods vary smoothly over the range of a+b (2–198), so a monotone magnitude code "
        "fits them and they win a global ranking (amendment 2026-11-27); this fail says little about base-10 peaks; see the "
        "confirmatory row",
    },
    "linebreak-manifold": {
        "Character count since": "layer chosen as the best on the test documents (optimistic); see the confirmatory row",
        "The count is represented in the very": "layer chosen as the best on the test documents; see the confirmatory row",
    },
    "stories-in-space": {
        "The model's running emotional": "layer chosen as the best on the test stories (optimistic); see the confirmatory row",
    },
    "attribution-graphs": {
        "Confirmatory: middle-layer overlap": "the control graphs differ in template and task as well as language (and the Dallas "
        "graph is pruned at a different threshold), so the test cannot fully separate language-independent concepts from a "
        "shared template; the row-2 text shows where the shared features act (second audit)",
        "Confirmatory: the two-hop path": "the test could not discriminate: with 8 labelled groups the Dallas graph's "
        "permutation p cannot fall below about 1/8 (Texas carries its strongest path), the bottleneck path score ties across "
        "groups in the other graphs, and none of the wrong-intermediate labels occurs in any graph",
    },
    "refusal-direction": {
        "Ablating one direction": "the selected direction would fail the paper's selection filter: ablating it shifts the "
        "harmless prompts' next-token distribution by KL ≈ 1.4–1.5 nats (the paper keeps only directions with KL ≤ 0.1; audit "
        "row), so refusal is removed with much larger side effects than in the paper",
    },
    "sae-features": {
        "Adding an SAE": "the on-topic count includes generic 'bridge' mentions; no completion names the Golden Gate or San Francisco",
    },
    # Second independent audit (2026-11-29); evidence in reports/reviews/independent-audit-2-2026-11-29.md.
    "calendar-circles": {
        "Days and months are arranged": "the cyclic-order score is 1.0 for any monotone angular order, open arcs included (PCA of "
        "an ordered, non-cyclic code gives such an arc), so this pass shows ordered angles, not a closed circle; see the "
        "circularity audit row",
        "The circle is causally": "the random-plane control never produces the target answer (0% at all 7 layers), so the "
        "partial rule ('success > random plane + 20 points') reduces to 'success above 20% at some layer' (third audit)",
    },
    "copy-suppression": {
        "L10H7's OV circuit": "the '> 5× the median other head' half is vacuous: the other heads' median is 0%, so it only "
        "requires > 0.5%",
        "On natural prompts": "not specific: L10H7's direct effect is negative on most control tokens too (confirmatory row), so a "
        "negative effect on the copied token does not single out copy suppression",
        "Confirmatory: L10H7 suppresses the copied token specifically": "the control is filtered by token id, so in 4 of the 9 "
        "failing prompts it is a prompt word in another form (' Alice' for 'Alice', ' King' for 'king', plurals ' doors' and "
        "' passwords'); see the word-level audit row (third audit)",
    },
    "othello-gpt": {
        "Editing the linear board": "the random-direction control is nearly uninformative: a random direction with the same "
        "displacement leaves the mean error unchanged, so only the '< 50% of no intervention' half tests the claim",
    },
    "jlens": {
        "Swapping J-lens coordinates": "partial only at the best of the 6 swap layers (chosen by outcome in the pre-stated code); "
        "the other layers miss the partial bar, and the swap and random Wilson CIs overlap (row text lists every layer)",
        "Swapping J-space coefficients": "partial only at the best of the 6 swap layers (chosen by outcome); the other layers miss "
        "the partial bar, and the swap and random Wilson CIs overlap (row text lists every layer)",
    },
    "emotions": {
        "Confirmatory: emotion vectors track danger": "the pre-stated null shuffles dose order, so its difference p tests 'no dose "
        "trend' rather than equal slopes; two valid tests of equal slopes (condition swap, paired sign-flip over templates; row "
        "text) disagree at the 0.05 level (one below, one far above), so whether Tylenol beats sugar depends on the test",
    },
    "neuron-basis": {
        "Gate-open quadrants": "the pre-stated top-1% set (about 880,000 cells per sequence) is far larger than Goodfire's top-100 "
        "set behind the ≥ 80% gate-open figure, and their share falls with set size; compare the top-100/800/8,000 shares in "
        "the row text",
    },
    # Third independent audit (2026-12-05); evidence in reports/reviews/independent-audit-3-2026-12-05.md.
    "number-helix": {
        "Numbers lie on a generalized helix": "the shuffled-helix control overfits (cross-validated R² −0.107), so the partial bar "
        "'≥ 0.1 above the control' is met by almost any fit with R² above 0; the helix's own R² (0.4998) is just under the 0.5 bar",
    },
    "sae-manifolds": {
        "Sparsity moves": "the regime rule calls a manifold shattered only if more than k_i + 2 atoms each fire on ≥ 10% of its "
        "rows, so fine tiling by many atoms that each cover less reads as capture; shattering is 0% at every k",
        "Confirmatory: low k shatters": "the fail comes from a zero shattering drop, and the regime rule cannot register fine "
        "shattering (more than k_i + 2 atoms each firing on ≥ 10% of the rows are needed); shattering is 0% at every k, so this "
        "is not evidence against the paper's low-k regime",
    },
    "grokking-runs": {
        "Excluded loss rises": "the ratio is ill-conditioned: the excluded loss at t1 is below 1.5e-4 in 7 of 11 seeds (ratios up "
        "to 7.9e5×); the seed with the largest t1 value (0.81) has ratio 12.6. The rise itself is large: 5.5–14.5 nats at t2 in "
        "every seed, above uniform guessing (ln 113 = 4.73)",
    },
}

# slug -> {claim prefix of an earlier row -> claim prefix of the "Confirmatory" row that re-tests the same claim}. The
# earlier row then carries `retest` = the confirmatory verdict, shown next to its own verdict in every table, so a
# headline never reads as stronger than the re-test of the same claim.
RETESTS: dict[str, dict[str, str]] = {
    "attribution-graphs": {"Two-hop": "Confirmatory: the two-hop path", "Multilingual": "Confirmatory: middle-layer overlap"},
    "jlens": {"The J-lens surfaces": "Confirmatory: on 24 fresh"},
    "linebreak-manifold": {"Character count since": "Confirmatory: character count",
                           "The count is represented in the very": "Confirmatory: the count is already"},
    "stories-in-space": {"The model's running emotional": "Confirmatory: the running emotional",
                         "Behaviour and activation": "Confirmatory: behaviour and activation"},
    "sae-manifolds": {"Subspace capture": "Confirmatory: subspace capture", "Sparsity moves": "Confirmatory: low k shatters"},
    "manifold-steering": {"Steering along the manifold": "Confirmatory: the smooth manifold path"},
    "calculator-probes": {"Addition results are encoded": "Confirmatory: base-10 periods",
                          "Base-10 periods stand out": "Confirmatory: base-10 periods"},
    "number-helix": {"Patching along the helix": "Confirmatory: patching along the helix"},
    "emotions": {"Emotion vectors track danger": "Confirmatory: emotion vectors track danger"},
    "copy-suppression": {"On natural prompts": "Confirmatory: L10H7 suppresses"},
    "ioi": {"The 26-head circuit is faithful": "Confirmatory: the circuit is faithful"},
    "block-sparse-featurizers": {"Blocks capture": "Confirmatory: blocks beat",
                                 "InceptionV1 curve responses": "Confirmatory control: the orientation ring"},
    "colour-bicone": {"The subspace is HSL-like": "Confirmatory control: the HSL bicone"},
}


# Rows whose claim starts with "Audit:" are the independent audit's paper-faithful re-analyses (pre-stated in
# reports/planned-runs.md on 2026-11-29, but after the original results had been seen): always post-hoc, never counted.
AUDIT_REASON = "audit re-analysis (2026-11-29): paper-faithful variant written after the original results were seen"


def mark(slug: str, rows: list[dict]) -> list[dict]:
    """Annotate `rows` of `slug` in place: `post_hoc` (reason; excluded from the tally), `note` (what the verdict does
    not show) and `retest` (verdict of the confirmatory row that re-tests the same claim). Claims match by prefix."""
    def by_prefix(p: str) -> dict | None:
        return next((r for r in rows if r.get("claim", "").startswith(p)), None)
    for row in rows:
        claim = row.get("claim", "")
        if claim.startswith("Audit:"):
            row["post_hoc"] = AUDIT_REASON
        for prefix, why in POST_HOC.get(slug, {}).items():
            if claim.startswith(prefix):
                row["post_hoc"] = why
        for prefix, note in NOTES.get(slug, {}).items():
            if claim.startswith(prefix):
                row["note"] = note
        for prefix, conf in RETESTS.get(slug, {}).items():
            target = by_prefix(conf)
            if claim.startswith(prefix) and target is not None:
                row["retest"] = target.get("verdict", "n/a")
    return rows


def main() -> None:
    """Re-apply the lists to results/<slug>/replication.json and site/public/data/<slug>.json (no model re-runs)."""
    from .env import RESULTS, SITE_DATA

    for slug in sorted(set(POST_HOC) | set(NOTES) | set(RETESTS)):
        rep = RESULTS / slug / "replication.json"
        rows = mark(slug, json.loads(rep.read_text(encoding="utf-8")))
        rep.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        site = SITE_DATA / f"{slug}.json"
        d = json.loads(site.read_text(encoding="utf-8"))
        mark(slug, d.get("replication", []))
        site.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        print(slug, sum(1 for r in rows if r.get("post_hoc")), "post-hoc rows,", sum(1 for r in rows if r.get("note")), "notes,",
              sum(1 for r in rows if r.get("retest")), "re-test links")


if __name__ == "__main__":
    main()
