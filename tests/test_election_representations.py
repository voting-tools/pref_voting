"""Check that equivalent representations of an election give the same results."""

from itertools import combinations, product

import numpy as np
import pytest

from pref_voting.c1_methods import copeland
from pref_voting.grade_profiles import GradeProfile
from pref_voting.iterative_methods import instant_runoff
from pref_voting.margin_based_methods import (
    beat_path,
    leximax,
    minimax,
    minimax_scores,
    ranked_pairs,
    river,
    simple_stable_voting,
    split_cycle,
    stable_voting,
)
from pref_voting.pairwise_profiles import PairwiseProfile
from pref_voting.profiles import Profile
from pref_voting.profiles_with_ties import ProfileWithTies
from pref_voting.scoring_methods import (
    borda,
    borda_for_profile_with_ties,
    marginal_borda_scores,
    plurality,
)


# 1. GradeProfile and ProfileWithTies


@pytest.mark.parametrize("grade_order", [None, [0, 4, 2]], ids=["numeric", "custom"])
@pytest.mark.parametrize("a, b, c", list(product([None, 0, 2, 4], repeat=3)))
def test_grades_and_rankings_agree(a, b, c, grade_order):
    # Try every way to grade or omit A, B and C on the first ballot.
    # Nobody grades D. A submitted zero is a grade. None means omitted.
    # With the custom order, 0 is best and 2 is worst.
    first = {x: g for x, g in zip("ABC", [a, b, c]) if g is not None}
    grades = GradeProfile(
        [first, {"A": 4, "B": 4, "C": 0}, {"B": 2, "C": 4}, {}, {"A": 0, "C": 4}],
        grades=[0, 2, 4],
        gcounts=[3, 2, 1, 2, 0],
        candidates=list("ABCD"),
        grade_order=grade_order,
    )
    rankings = grades.to_ranking_profile()

    assert rankings.candidates == grades.candidates
    assert rankings.num_voters == grades.num_voters
    assert not rankings.using_extended_strict_preference
    np.testing.assert_array_equal(grades.margin_matrix, rankings.margin_matrix)

    # Both representations must use only the selected opponents.
    for selected in (None, ["C", "A", "D"], ["B"], []):
        assert marginal_borda_scores(grades, selected) == marginal_borda_scores(
            rankings, selected
        )
        assert minimax_scores(grades, selected) == minimax_scores(rankings, selected)

    # Compare a graded candidate with an omitted one only in extended mode.
    for x, y in product(grades.candidates, repeat=2):
        assert grades.margin(x, y) == rankings.margin(x, y)

    rankings.use_extended_strict_preference()
    for x, y in product(grades.candidates, repeat=2):
        assert grades.margin(x, y, use_extended=True) == rankings.margin(x, y)

    rankings.use_strict_preference()
    np.testing.assert_array_equal(grades.margin_matrix, rankings.margin_matrix)


# 2. Profile and ProfileWithTies for complete linear orders


ELECTIONS = [
    pytest.param([[0, 1, 2], [1, 2, 0], [2, 0, 1]], [1, 1, 1], id="cycle"),
    pytest.param([[0, 1, 2], [1, 2, 0], [2, 0, 1]], [4, 3, 2], id="unequal-margins"),
    pytest.param([[0, 1, 2], [1, 0, 2]], [2, 2], id="tied-first"),
    # Plurality elects 0. Instant Runoff elects 1 after votes transfer.
    pytest.param(
        [[0, 2, 1, 3], [1, 3, 0, 2], [3, 1, 2, 0], [2, 1, 3, 0]],
        [5, 4, 3, 1],
        id="vote-transfers",
    ),
    # Candidate 1 is the Condorcet winner. Removing 1 leaves a majority cycle.
    pytest.param(
        [[1, 3, 2, 0], [1, 0, 3, 2], [1, 2, 0, 3], [1, 3, 2, 0], [0, 2, 3, 1]],
        [3, 3, 2, 1, 0],
        id="condorcet-winner-over-cycle",
    ),
]


def candidate_selections(candidates):
    """Test the default and every nonempty subset, in reverse candidate order."""
    yield None
    for size in range(1, len(candidates) + 1):
        for subset in combinations(reversed(candidates), size):
            yield list(subset)


@pytest.mark.parametrize("rows, counts", ELECTIONS)
def test_linear_rankings_and_rankings_with_ties_agree(rows, counts):
    profile = Profile(rows, rcounts=counts)
    rankings = profile.to_profile_with_ties()
    assert rankings.to_linear_profile() == profile
    assert rankings.candidates == profile.candidates
    assert rankings.num_voters == profile.num_voters

    for selected in candidate_selections(profile.candidates):
        assert rankings.plurality_scores(selected) == profile.plurality_scores(selected)
        for method in (plurality, instant_runoff):
            assert method(profile, curr_cands=selected) == method(
                rankings, curr_cands=selected
            )

        # Positional and symmetric Borda scores use different scales.
        # On complete linear orders their winners must agree.
        winners = borda(profile, curr_cands=selected)
        assert borda_for_profile_with_ties(rankings, curr_cands=selected) == winners


@pytest.mark.parametrize("rows, counts", ELECTIONS)
def test_expanding_and_anonymizing_preserve_results(rows, counts):
    weighted = Profile(rows, rcounts=counts)
    expanded = Profile(weighted.rankings)
    for other in (
        expanded,
        expanded.anonymize(),
        expanded.to_profile_with_ties().anonymize(),
    ):
        assert other.candidates == weighted.candidates
        assert other.num_voters == weighted.num_voters
        np.testing.assert_array_equal(other.margin_matrix, weighted.margin_matrix)
        for a, b in product(weighted.candidates, repeat=2):
            assert other.support(a, b) == weighted.support(a, b)
        assert plurality(other) == plurality(weighted)
        assert minimax(other) == minimax(weighted)


@pytest.mark.parametrize("rows, counts", ELECTIONS)
def test_removing_candidates_preserves_pairwise_comparisons(rows, counts):
    profile = Profile(rows, rcounts=counts)
    rankings = profile.to_profile_with_ties()

    for selected in candidate_selections(profile.candidates):
        if selected is None:
            continue
        removed = [c for c in profile.candidates if c not in selected]
        reduced, original_ids = profile.remove_candidates(removed)
        reduced_rankings = rankings.remove_candidates(removed)

        # Only Profile renumbers the remaining candidates.
        assert set(original_ids.values()) == set(selected)
        assert set(reduced_rankings.candidates) == set(selected)
        for a, b in product(reduced.candidates, repeat=2):
            x, y = original_ids[a], original_ids[b]
            assert reduced.support(a, b) == profile.support(x, y)
            assert reduced_rankings.support(x, y) == profile.support(x, y)
            assert reduced.margin(a, b) == profile.margin(x, y)
            assert reduced_rankings.margin(x, y) == profile.margin(x, y)


# 3. Profile, ProfileWithTies, PairwiseProfile and MarginGraph


def as_pairwise_profile(rows, counts):
    """Represent each complete ranking by all its ordered comparisons."""
    # In [2, 0, 1], the comparisons are (2, 0), (2, 1) and (0, 1).
    ballots = [list(combinations(row, 2)) for row in rows]
    return PairwiseProfile(ballots, rcounts=counts)


@pytest.mark.parametrize("rows, counts", ELECTIONS)
def test_pairwise_support_and_margins_agree(rows, counts):
    profile = Profile(rows, rcounts=counts)
    rankings = profile.to_profile_with_ties()
    pairs = as_pairwise_profile(rows, counts)
    assert pairs.num_voters == profile.num_voters

    for a, b in product(profile.candidates, repeat=2):
        assert pairs.support(a, b) == rankings.support(a, b) == profile.support(a, b)

    for other in (rankings, pairs, profile.margin_graph()):
        assert other.candidates == profile.candidates
        np.testing.assert_array_equal(other.margin_matrix, profile.margin_matrix)
        for selected in candidate_selections(profile.candidates):
            assert other.condorcet_winner(selected) == profile.condorcet_winner(selected)
            assert other.copeland_scores(selected) == profile.copeland_scores(selected)
            for score in (minimax_scores, marginal_borda_scores):
                assert score(other, curr_cands=selected) == score(
                    profile, curr_cands=selected
                )


@pytest.mark.parametrize("rows, counts", ELECTIONS)
@pytest.mark.parametrize(
    "method",
    [
        minimax,
        copeland,
        leximax,
        beat_path,
        split_cycle,
        ranked_pairs,
        river,
        simple_stable_voting,
        stable_voting,
    ],
    ids=lambda method: method.name,
)
def test_margin_method_winners_agree(method, rows, counts):
    profile = Profile(rows, rcounts=counts)
    rankings = profile.to_profile_with_ties()
    pairs = as_pairwise_profile(rows, counts)
    graph = profile.margin_graph()

    for selected in candidate_selections(profile.candidates):
        winners = method(profile, curr_cands=selected)
        assert winners
        assert method(rankings, curr_cands=selected) == winners
        assert method(pairs, curr_cands=selected) == winners
        assert method(graph, curr_cands=selected) == winners

        if selected is not None:
            # Removing candidates renumbers the survivors. Restore their original
            # IDs before comparing the winners with the curr_cands result.
            removed = [c for c in profile.candidates if c not in selected]
            reduced, original_ids = profile.remove_candidates(removed)
            assert sorted(original_ids[w] for w in method(reduced)) == winners


def test_partial_rankings_and_pairwise_ballots_agree():
    # A beats B, B beats C, and C beats A. The fourth ballot ties A and B.
    # D is never ranked. There are no comparisons against D.
    candidates = list("ABCD")
    counts = [3, 2, 1, 2, 1]
    rankings = ProfileWithTies(
        [{"A": 1, "B": 2}, {"B": 1, "C": 2}, {"C": 1, "A": 2}, {"A": 1, "B": 1}, {}],
        candidates=candidates,
        rcounts=counts,
    )
    pairs = PairwiseProfile(
        [[("A", "B")], [("B", "C")], [("C", "A")], [({"A", "B"}, {"A", "B"})], []],
        candidates=candidates,
        rcounts=counts,
    )
    for a, b in product(candidates, repeat=2):
        assert pairs.support(a, b) == rankings.support(a, b)

    for other in (pairs, pairs.margin_graph(), rankings.margin_graph()):
        assert other.candidates == candidates
        np.testing.assert_array_equal(other.margin_matrix, rankings.margin_matrix)
        for selected in (None, ["C", "A", "B"], ["D", "B", "A"]):
            for method in (minimax, copeland, beat_path, split_cycle):
                assert method(other, curr_cands=selected) == method(
                    rankings, curr_cands=selected
                )
