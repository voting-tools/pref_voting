"""Tests for margin and strength matrices in MarginGraph and PairwiseProfile."""

import numpy as np
import pytest

from pref_voting.pairwise_profiles import PairwiseProfile
from pref_voting.weighted_majority_graphs import MarginGraph


@pytest.fixture(params=["MarginGraph", "PairwiseProfile"])
def election(request):
    # A beats B by 3, B beats C by 2, and nobody compared A with C.
    if request.param == "MarginGraph":
        return MarginGraph(["A", "B", "C"], [("A", "B", 3), ("B", "C", 2)])

    return PairwiseProfile(
        [[("A", "B")], [("B", "A")], [("B", "C")]], rcounts=[4, 1, 2]
    )


def test_full_matrix(election):
    expected = [[0, 3, 0], [-3, 0, 2], [0, -2, 0]]
    margins = election.margin_matrix
    assert isinstance(margins, np.ndarray)
    np.testing.assert_array_equal(margins, expected)

    matrix, index = election.strength_matrix()
    np.testing.assert_array_equal(matrix, expected)
    assert [index(c) for c in election.candidates] == [0, 1, 2]

    # Changing either returned array must leave the election unchanged.
    margins[0, 1] = 100
    matrix[1, 2] = 200
    assert election.margin("A", "B") == 3
    assert election.margin("B", "C") == 2
    np.testing.assert_array_equal(election.margin_matrix, expected)


def test_restricted_matrix(election):
    matrix, index = election.strength_matrix(curr_cands=["C", "B"])
    assert index("C") == 0 and index("B") == 1
    np.testing.assert_array_equal(matrix, [[0, -2], [2, 0]])
    matrix[0, 1] = 100
    assert election.margin("C", "B") == -2

    single, _ = election.strength_matrix(curr_cands=["B"])
    np.testing.assert_array_equal(single, [[0]])
    empty, _ = election.strength_matrix(curr_cands=[])
    assert empty.shape == (0,)


def test_custom_strength(election):
    def positive_margin(c1, c2):
        return max(election.margin(c1, c2), 0)

    matrix, index = election.strength_matrix(
        curr_cands=["B", "A"], strength_function=positive_margin
    )
    assert index("A") == 1
    np.testing.assert_array_equal(matrix, [[0, 0], [3, 0]])


def test_pairwise_support_with_nonconsecutive_candidates():
    profile = PairwiseProfile([[(30, 10)], [(10, 30)]], rcounts=[5, 2])
    assert profile.cand_to_cindex(30) == profile.cand_to_cidx[30] == 1
    supports, index = profile.strength_matrix([30, 10], profile.support)
    assert index(30) == 0
    np.testing.assert_array_equal(supports, [[0, 5], [2, 0]])
    np.testing.assert_array_equal(profile.margin_matrix, [[0, -3], [3, 0]])


def test_graph_fractional_weights_and_candidate_order():
    graph = MarginGraph([30, 10], [(10, 30, 1.25)])
    np.testing.assert_array_equal(graph.margin_matrix, [[0, -1.25], [1.25, 0]])
    assert graph.majority_prefers(10, 30) is True
    assert graph.is_tied(30, 10) is False


def test_graph_preserves_large_integer_alongside_fractional_weight():
    weight = 2**53 + 1
    graph = MarginGraph([0, 1, 2], [(0, 1, weight), (0, 2, 0.5)])
    assert graph.margin(0, 1) == weight
    assert graph.margin(1, 0) == -weight
    assert graph.margin_matrix[0, 2] == 0.5


def test_empty_election_matrices():
    for election in (MarginGraph([], []), PairwiseProfile([])):
        assert election.margin_matrix.shape == (0,)
        assert election.strength_matrix()[0].shape == (0,)


def test_graph_unsigned_weight_has_negative_reverse_margin():
    graph = MarginGraph(["A", "B"], [("A", "B", np.uint8(3))])
    assert graph.margin("B", "A") == -3
