"""Ground-truth tests for the verdict-logic fixes of the second independent audit (2026-11-29).

Each test plants a case where the old code disagreed with the pre-stated criterion in reports/planned-runs.md
(section "Independent audit #2") and checks that the verdict now follows the criterion text.
"""

import numpy as np

from atlas.common.geometry import cyclic_order_score
from atlas.entries.attribution_graphs import two_hop_verdict
from atlas.entries.block_sparse import TIE, beats
from atlas.entries.calendar_circles import causal_verdict, circularity_verdict, max_gap_ratio, wrap_ratio


def test_calendar_causal_row_checks_every_layer():
    """Criterion: "some layer reaches ≥ 50% success with its random-plane control ≤ 20%". The layer with the highest
    success can fail the control while another layer meets both conditions; the old code looked only at the former."""
    causal = [
        {"layer": 2, "success": 0.70, "success_random_plane": 0.40, "n": 40},
        {"layer": 5, "success": 0.55, "success_random_plane": 0.10, "n": 40},
    ]
    passed, partial, row = causal_verdict(causal)
    assert passed and row["layer"] == 5
    # No layer passes; partial if some layer beats its random plane by > 20 points (here layer 9, not the best layer).
    causal = [
        {"layer": 2, "success": 0.45, "success_random_plane": 0.40, "n": 40},
        {"layer": 9, "success": 0.35, "success_random_plane": 0.05, "n": 40},
    ]
    passed, partial, row = causal_verdict(causal)
    assert not passed and partial and row["layer"] == 2  # reported layer: the best success when nothing passes
    passed, partial, _ = causal_verdict([{"layer": 2, "success": 0.1, "success_random_plane": 0.0, "n": 40}])
    assert not passed and not partial


def test_wrap_ratio_separates_a_closed_circle_from_an_ordered_arc():
    """The cyclic-order score gives 1.0 to any monotone angular order, open arcs included. The wrap ratio (gap from the
    last item back to the first ÷ median of the other consecutive gaps) is ≈ 1 on a full circle and large on an arc."""
    n = 7
    circle = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.3
    assert abs(wrap_ratio(circle) - 1) < 1e-9
    assert abs(wrap_ratio(-circle) - 1) < 1e-9  # orientation does not matter
    arc = np.linspace(0, np.pi, n)  # ordered, but spans only half the circle
    assert cyclic_order_score(arc) == 1.0  # the pre-stated statistic cannot tell
    assert wrap_ratio(arc) > 5  # gaps π/6, wrap gap π → ratio 6
    assert np.isnan(wrap_ratio(np.array([0, 2, 1, 3, 4, 5, 6]) * 0.8))  # not monotone: undefined


def test_two_hop_partial_only_for_one_or_two_specific_graphs():
    """Criterion: pass = specific in all 3 graphs and ≤ 1 of 9 wrong-label paths; partial = specific in 1–2 graphs;
    fail otherwise. Three specific graphs with too many wrong-label paths is a fail, not a partial."""
    assert two_hop_verdict(3, 3, 0) == (True, False)
    assert two_hop_verdict(3, 3, 2) == (False, False)
    assert two_hop_verdict(2, 3, 5) == (False, True)
    assert two_hop_verdict(1, 3, 0) == (False, True)
    assert two_hop_verdict(0, 3, 0) == (False, False)


def test_block_sparse_ties_do_not_count_as_wins():
    """R² 1.0 vs 0.999998 (the stored audit row) is a tie at float precision, not "BSF > abs-TopK"."""
    assert not beats(1.0, 0.999998)
    assert beats(1.0, 1.0 - 2 * TIE)
    assert not beats(0.5, 0.6)


def test_circular_corr_rotation_reflection_and_independence():
    """Jammalamadaka's coefficient: +1 for a rotated copy, −1 for a reflected copy, ≈ 0 for independent angles. (The
    colour entry's instability comes from near-uniform angles, where the mean direction is ill-defined; this test pins
    the regular cases the verdicts rely on.)"""
    from atlas.common.geometry import circular_corr

    rng = np.random.default_rng(0)
    a = rng.vonmises(0.0, 2.0, 2000)  # concentrated, so the mean direction is well defined
    assert circular_corr(a, a + 1.3) > 0.999
    assert circular_corr(a, -a) < -0.999
    assert abs(circular_corr(a, rng.vonmises(0.5, 2.0, 2000))) < 0.1


def test_helix_fit_recovers_a_planted_helix_and_rejects_a_shuffled_one():
    """number_helix.fit_r2 on activations generated from the paper's helix basis: held-out R² ≈ 1; with the numbers
    shuffled the held-out R² collapses. The T = 2 sine column is identically 0 on integers (8 effective dimensions)."""
    from atlas.entries.number_helix import basis, fit_r2

    rng = np.random.default_rng(0)
    a = np.arange(100)
    B = basis(a)
    assert np.allclose(B[:, 2], 0, atol=1e-9)  # sin(2πa/2) = sin(πa) = 0 for integer a
    Z = B @ rng.normal(size=(B.shape[1], 64)) + 0.01 * rng.normal(size=(100, 64))
    tr, te = np.arange(100) % 5 != 0, np.arange(100) % 5 == 0
    assert fit_r2(Z, B, tr, te)[1] > 0.99
    assert fit_r2(Z, basis(rng.permutation(a)), tr, te)[1] < 0.5


def test_max_gap_ratio_catches_an_arc_that_opens_anywhere():
    """An arc can open between any two classes (days have no natural first item). The wrap ratio only checks the
    last→first gap; the largest-gap ratio is order-free."""
    arc = np.linspace(0, np.pi, 7)
    rotated = arc[[4, 5, 6, 0, 1, 2, 3]]  # same arc, opening between classes 3 and 4
    assert np.isnan(wrap_ratio(rotated)) or wrap_ratio(rotated) < 2  # the wrap gap misses an arc opening elsewhere
    assert max_gap_ratio(rotated) > 5 and max_gap_ratio(arc) > 5
    assert abs(max_gap_ratio(np.linspace(0, 2 * np.pi, 7, endpoint=False)) - 1) < 1e-9


def test_circularity_verdict_follows_the_audit_criterion():
    ordered = [{"n": 7, "score": 1.0, "wrap_ratio": 3.0}, {"n": 7, "score": 0.3, "wrap_ratio": float("nan")},
               {"n": 12, "score": 0.75, "wrap_ratio": float("nan")}]
    # days below every monotone 7-set; no monotone 12-set, so months "not shown" -> partial
    assert circularity_verdict(1.5, 2.1, ordered)[:2] == (False, True)
    assert circularity_verdict(3.5, 2.1, ordered)[:2] == (False, False)
    both = ordered + [{"n": 12, "score": 1.0, "wrap_ratio": 4.0}]
    assert circularity_verdict(1.5, 2.1, both)[:2] == (True, False)
    assert circularity_verdict(1.5, 2.1, [o for o in ordered if o["score"] < 1])[0] is None  # no monotone set at all: n/a
