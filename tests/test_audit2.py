"""Ground-truth tests for the verdict-logic fixes of the second independent audit (2026-11-29).

Each test plants a case where the old code disagreed with the pre-stated criterion in reports/planned-runs.md
(section "Independent audit #2") and checks that the verdict now follows the criterion text.
"""

import numpy as np

from atlas.common.geometry import cyclic_order_score
from atlas.entries.attribution_graphs import two_hop_verdict
from atlas.entries.block_sparse import TIE, beats
from atlas.entries.calendar_circles import causal_verdict, wrap_ratio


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
