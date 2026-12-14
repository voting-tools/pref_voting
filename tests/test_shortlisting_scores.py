"""Step 1. Minimax winners, scores and rankings."""

import pytest

from pref_voting.helper import swf_from_vm
from pref_voting.margin_based_methods import minimax, minimax_scores, minimax_support
from pref_voting.pairwise_profiles import PairwiseProfile
from pref_voting.profiles import Profile
from pref_voting.profiles_with_ties import ProfileWithTies
from pref_voting.rankings import Ranking
from pref_voting.weighted_majority_graphs import MarginGraph, SupportGraph


@pytest.fixture(params=["linear", "ties", "pairs", "margins", "supports"])
def election(request):
    if request.param == "linear":
        return Profile([[2, 0, 1], [0, 1, 2]], [3, 1])
    if request.param == "ties":
        return ProfileWithTies(
            [{"b": 1, "a": 2}, {"c": 1, "b": 1}], [4, 2], candidates=list("abcd")
        )
    if request.param == "pairs":
        return PairwiseProfile([[(20, 10)], [(30, 20)]], rcounts=[3, 2])
    if request.param == "margins":
        return MarginGraph([30, 10, 20], [(10, 30, 1.25), (20, 10, 3)])
    return SupportGraph([30, 10, 20], [(10, 30, (5, 3)), (20, 10, (4, 1))])


def selections(election):
    candidates = election.candidates
    return [None, candidates[::-1], [candidates[-1], candidates[0]], candidates[:1], []]


def test_01_minimax_uses_only_candidates_in_curr_cands(election):
    for selected in selections(election):
        candidates = election.candidates if selected is None else selected
        expected = {
            c: min(election.margin(c, other) for other in candidates)
            for c in candidates
        }
        scores = minimax_scores(election, curr_cands=selected)
        assert list(scores) == candidates
        assert scores == expected
        best = max(expected.values(), default=None)
        winners = sorted(c for c in candidates if expected[c] == best)
        assert minimax(election, curr_cands=selected) == winners


def test_01_minimax_recomputes_after_removing_tied_winners():
    profile = ProfileWithTies(
        [{0: 1, 1: 2}, {0: 1, 2: 2}, {1: 1, 2: 2}],
        [8, 1, 3],
        candidates=range(4),
    )
    assert minimax_scores(profile) == {0: 0, 1: -8, 2: -3, 3: 0}
    assert minimax_scores(profile, [2, 1]) == {2: -3, 1: 0}
    assert minimax_scores(profile, [2]) == {2: 0}

    minimax_ranking = swf_from_vm(minimax)
    ranking = minimax_ranking(profile)
    assert isinstance(ranking, Ranking)
    assert ranking.rmap == {0: 0, 3: 0, 1: 1, 2: 2}
    assert minimax_ranking(profile, curr_cands=[2, 1]).rmap == {1: 0, 2: 1}
    assert minimax_ranking(profile, curr_cands=[]) == []


def test_01_minimax_respects_the_strength_function():
    # A beats B by 5 to 4, B beats C by 2 to 0, and C beats A by 3 to 0.
    profile = ProfileWithTies(
        [{"A": 1, "B": 2}, {"B": 1, "A": 2}, {"B": 1, "C": 2}, {"C": 1, "A": 2}],
        [5, 4, 2, 3],
    )
    assert minimax(profile) == ["B"]
    assert minimax_support(profile) == ["C"]
    assert minimax(profile, strength_function=profile.support) == ["C"]
    assert minimax(profile, strength_function=lambda a, b: 1) == ["A", "B", "C"]
    assert minimax(profile, curr_cands=["B", "A"]) == ["A"]
    assert minimax_support(profile, curr_cands=["B", "A"]) == ["A"]
    assert swf_from_vm(minimax_support)(profile).rmap == {"C": 0, "A": 1, "B": 2}


def test_01_support_methods_still_distinguish_winners_and_all_opponents():
    graph = SupportGraph([0, 1, 2], [(0, 1, (6, 5)), (2, 0, (4, 1))])
    assert minimax_scores(graph, score_method="winning") == {0: -4, 1: -6, 2: 0}
    assert minimax_scores(graph, score_method="pairwise_opposition") == {
        0: -5,
        1: -6,
        2: -1,
    }
    assert minimax_scores(graph, [1, 0], "winning") == {1: -6, 0: 0}
    assert minimax_scores(graph, [1, 0], "pairwise_opposition") == {1: -6, 0: -5}
    with pytest.raises(KeyError):
        minimax_scores(graph, score_method="unknown")


def test_01_minimax_one_million_voters():
    profile = ProfileWithTies(
        [{0: 1, 1: 2}, {1: 1, 0: 2}], [500_001, 499_999], candidates=[0, 1, 2]
    )
    assert minimax_scores(profile, [1, 0]) == {1: -2, 0: 0}
    assert minimax_scores(profile) == {0: 0, 1: -2, 2: 0}
    assert minimax_scores(profile, [1, 2]) == {1: 0, 2: 0}


@pytest.mark.parametrize(
    "selected, expected",
    [(None, {0: 0, 1: -1}), ([1, 0], {1: -1, 0: 0}), ([1], {1: 0}), ([], {})],
)
def test_01_minimax_without_a_strength_matrix(selected, expected):
    class Election:
        candidates = [0, 1]

        def margin(self, a, b):
            return b - a

        def dominators(self, c, curr_cands=None):
            candidates = self.candidates if curr_cands is None else curr_cands
            return [other for other in candidates if self.margin(other, c) > 0]

    scores = minimax_scores(Election(), curr_cands=selected)
    assert list(scores) == list(expected)
    assert scores == expected


def test_01_support_scores_do_not_require_a_strength_matrix():
    class Election:
        candidates = [0, 1]

        def support(self, a, b):
            return 4 if a == 0 else 3

        def dominators(self, c, curr_cands=None):
            return [0] if c == 1 else []

    assert minimax_scores(Election(), score_method="winning") == {0: 0, 1: -4}
    assert minimax_scores(Election(), score_method="pairwise_opposition") == {
        0: -3,
        1: -4,
    }
