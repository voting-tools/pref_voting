import pickle
from itertools import product

import matplotlib
import numpy as np
import pytest
from preflibtools.instances import OrdinalInstance

from pref_voting.profiles import Profile
from pref_voting.profiles_with_ties import ProfileWithTies
from pref_voting.rankings import Ranking
from pref_voting.weighted_majority_graphs import (
    MajorityGraph,
    MarginGraph,
    SupportGraph,
)

matplotlib.use("Agg")


@pytest.fixture
def test_profile_with_ties():
    return ProfileWithTies([{0: 1, 1: 2}, {1: 1, 2: 2, 0: 3}, {2: 1, 0: 1}], [2, 3, 1])


@pytest.fixture
def condorcet_cycle_profile_with_ties():
    return ProfileWithTies(
        [
            {0: 1, 1: 2, 2: 3},
            {0: 2, 1: 3, 2: 1},
            {0: 3, 1: 1, 2: 2},
        ]
    )


@pytest.fixture
def test_profile_with_ties2():
    return ProfileWithTies([{0: 1, 1: 2}, {0: 2, 1: 1}, {0: 1, 1: 1}])


def test_create_profile_with_ties_from_dicts():
    prof = ProfileWithTies([{0: 1, 1: 2}, {2: 1}, {0: 3, 1: 1, 2: 2}], [2, 3, 1])
    assert prof.num_cands == 3
    assert prof.candidates == [0, 1, 2]
    assert prof.num_voters == 6
    assert prof.cindices == [0, 1, 2]


def test_create_profile_with_ties_from_rankings():
    prof = ProfileWithTies(
        [Ranking({0: 1, 1: 2}), {2: 1}, Ranking({0: 3, 1: 1, 2: 2})], [2, 3, 1]
    )
    assert prof.num_cands == 3
    assert prof.candidates == [0, 1, 2]
    assert prof.num_voters == 6
    assert prof.cindices == [0, 1, 2]


def test_support(test_profile_with_ties):
    assert test_profile_with_ties.support(0, 1) == 2
    assert test_profile_with_ties.support(1, 0) == 3
    assert test_profile_with_ties.support(2, 0) == 3
    assert test_profile_with_ties.support(0, 2) == 0
    assert test_profile_with_ties.support(1, 2) == 3
    assert test_profile_with_ties.support(2, 1) == 0


def test_margin(test_profile_with_ties):
    assert test_profile_with_ties.margin(0, 1) == -1
    assert test_profile_with_ties.margin(1, 0) == 1
    assert test_profile_with_ties.margin(2, 0) == 3
    assert test_profile_with_ties.margin(0, 2) == -3
    assert test_profile_with_ties.margin(1, 2) == 3
    assert test_profile_with_ties.margin(2, 1) == -3


def test_use_extended_strict_reference(test_profile_with_ties):
    test_profile_with_ties.use_extended_strict_preference()
    assert test_profile_with_ties.support(0, 1) == 3
    assert test_profile_with_ties.support(1, 0) == 3
    assert test_profile_with_ties.support(2, 0) == 3
    assert test_profile_with_ties.support(0, 2) == 2
    assert test_profile_with_ties.support(1, 2) == 5
    assert test_profile_with_ties.support(2, 1) == 1


def test_use_strict_reference(test_profile_with_ties):
    test_profile_with_ties.use_extended_strict_preference()
    assert test_profile_with_ties.support(0, 1) == 3
    assert test_profile_with_ties.support(1, 0) == 3
    assert test_profile_with_ties.support(2, 0) == 3
    assert test_profile_with_ties.support(0, 2) == 2
    assert test_profile_with_ties.support(1, 2) == 5
    assert test_profile_with_ties.support(2, 1) == 1

    test_profile_with_ties.use_strict_preference()
    assert test_profile_with_ties.support(0, 1) == 2
    assert test_profile_with_ties.support(1, 0) == 3
    assert test_profile_with_ties.support(2, 0) == 3
    assert test_profile_with_ties.support(0, 2) == 0
    assert test_profile_with_ties.support(1, 2) == 3
    assert test_profile_with_ties.support(2, 1) == 0


def test_rankings(test_profile_with_ties):
    rankings = test_profile_with_ties.rankings

    expected_values = [
        Ranking({0: 1, 1: 2}),
        Ranking({0: 1, 1: 2}),
        Ranking({1: 1, 2: 2, 0: 3}),
        Ranking({1: 1, 2: 2, 0: 3}),
        Ranking({1: 1, 2: 2, 0: 3}),
        Ranking({2: 1, 0: 1}),
    ]

    assert (
        len(rankings) == len(expected_values)
        and all([r in rankings for r in expected_values])
        and all([r in expected_values for r in rankings])
    )


def test_rankings_as_indifference_list(test_profile_with_ties):
    rankings = test_profile_with_ties.rankings_as_indifference_list

    expected_values = [
        ((0,), (1,)),
        ((0,), (1,)),
        ((1,), (2,), (0,)),
        ((1,), (2,), (0,)),
        ((1,), (2,), (0,)),
        ((2, 0),),
    ]

    assert (
        len(rankings) == len(expected_values)
        and all([r in rankings for r in expected_values])
        and all([r in expected_values for r in rankings])
    )


def test_ranking_types(test_profile_with_ties):
    rankings = test_profile_with_ties.ranking_types

    expected_values = [
        Ranking({0: 1, 1: 2}),
        Ranking({1: 1, 2: 2, 0: 3}),
        Ranking({2: 1, 0: 1}),
    ]

    assert (
        len(rankings) == len(expected_values)
        and all([r in rankings for r in expected_values])
        and all([r in expected_values for r in rankings])
    )


def test_ranking_counts(test_profile_with_ties):
    rankings, counts = test_profile_with_ties.rankings_counts

    expected_values = [
        Ranking({0: 1, 1: 2}),
        Ranking({1: 1, 2: 2, 0: 3}),
        Ranking({2: 1, 0: 1}),
    ]

    assert (
        len(rankings) == len(expected_values)
        and all([r in rankings for r in expected_values])
        and all([r in expected_values for r in rankings])
    )
    assert sorted([2, 3, 1]) == sorted(counts)


def test_rankings_as_dicts_counts(test_profile_with_ties):
    rankings, counts = test_profile_with_ties.rankings_as_dicts_counts
    expected_rankings = [{0: 1, 1: 2}, {1: 1, 2: 2, 0: 3}, {2: 1, 0: 1}]
    expected_counts = [2, 3, 1]
    assert rankings == expected_rankings
    assert sorted(expected_counts) == sorted(counts)


def test_is_tied(test_profile_with_ties, test_profile_with_ties2):
    assert not test_profile_with_ties.is_tied(0, 1)
    assert test_profile_with_ties2.is_tied(0, 1)
    assert test_profile_with_ties2.is_tied(1, 0)


def test_dominators(test_profile_with_ties, test_profile_with_ties2):

    assert test_profile_with_ties.dominators(0) == [1, 2]
    assert test_profile_with_ties.dominators(0, curr_cands=[0, 1]) == [1]
    assert test_profile_with_ties.dominators(1) == []
    assert test_profile_with_ties.dominators(2) == [1]
    assert test_profile_with_ties2.dominators(0) == []
    assert test_profile_with_ties2.dominators(1) == []


def test_dominates(test_profile_with_ties, test_profile_with_ties2):

    assert test_profile_with_ties.dominates(1) == [0, 2]
    assert test_profile_with_ties.dominates(1, curr_cands=[1, 2]) == [2]
    assert test_profile_with_ties.dominates(2) == [0]
    assert test_profile_with_ties2.dominates(0) == []
    assert test_profile_with_ties2.dominates(1) == []


def test_ratio(test_profile_with_ties, test_profile_with_ties2):
    assert test_profile_with_ties.ratio(0, 1) == 0.6666666666666666
    assert test_profile_with_ties.ratio(1, 0) == 1.5
    assert test_profile_with_ties.ratio(2, 0) == 9.0
    assert test_profile_with_ties.ratio(0, 2) == 0.1111111111111111
    assert test_profile_with_ties.ratio(1, 2) == 9.0
    assert test_profile_with_ties.ratio(2, 1) == 0.1111111111111111
    assert test_profile_with_ties2.ratio(0, 1) == 1.0
    assert test_profile_with_ties2.ratio(1, 0) == 1.0


def test_majority_prefers(test_profile_with_ties, test_profile_with_ties2):

    assert not test_profile_with_ties.majority_prefers(0, 1)
    assert test_profile_with_ties.majority_prefers(1, 0)
    assert test_profile_with_ties.majority_prefers(2, 0)
    assert not test_profile_with_ties.majority_prefers(0, 2)
    assert test_profile_with_ties.majority_prefers(1, 2)
    assert not test_profile_with_ties.majority_prefers(2, 1)
    assert not test_profile_with_ties2.majority_prefers(0, 1)
    assert not test_profile_with_ties2.majority_prefers(1, 0)


def test_strength_matrix(test_profile_with_ties):
    strength_matrix, cands_to_cidx = test_profile_with_ties.strength_matrix()
    # check that two np arrays are equal
    np.testing.assert_array_equal(
        strength_matrix, np.array([[0, -1, -3], [1, 0, 3], [3, -3, 0]])
    )
    assert cands_to_cidx(0) == 0
    assert cands_to_cidx(1) == 1
    assert cands_to_cidx(2) == 2

    strength_matrix, cands_to_cidx = test_profile_with_ties.strength_matrix(
        curr_cands=[1, 2]
    )
    # check that two np arrays are equal
    np.testing.assert_array_equal(strength_matrix, np.array([[0, 3], [-3, 0]]))
    assert cands_to_cidx(1) == 0
    assert cands_to_cidx(2) == 1


def test_condorcet_winner(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    prof = ProfileWithTies([{0: 1, 1: 1}])
    assert test_profile_with_ties.condorcet_winner() == 1
    assert test_profile_with_ties.condorcet_winner(curr_cands=[0, 2]) == 2
    assert condorcet_cycle_profile_with_ties.condorcet_winner() is None
    assert prof.condorcet_winner() is None


def test_condorcet_loser(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    prof = ProfileWithTies([{0: 1, 1: 1}])
    assert test_profile_with_ties.condorcet_loser() == 0
    assert condorcet_cycle_profile_with_ties.condorcet_loser() is None
    assert condorcet_cycle_profile_with_ties.condorcet_loser(curr_cands=[0, 2]) == 0
    assert prof.condorcet_loser() is None


def test_weak_condorcet_winner(
    test_profile_with_ties, condorcet_cycle_profile_with_ties
):
    prof = ProfileWithTies([{0: 1, 1: 1}])
    assert test_profile_with_ties.weak_condorcet_winner() == [1]
    assert test_profile_with_ties.weak_condorcet_winner(curr_cands=[0, 2]) == [2]
    assert condorcet_cycle_profile_with_ties.weak_condorcet_winner() is None
    assert condorcet_cycle_profile_with_ties.weak_condorcet_winner(
        curr_cands=[0, 1]
    ) == [0]
    assert prof.weak_condorcet_winner() == [0, 1]


def test_copeland_scores(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    prof = ProfileWithTies([{0: 1, 1: 1}])
    assert test_profile_with_ties.copeland_scores() == {0: -2.0, 1: 2.0, 2: 0.0}
    assert test_profile_with_ties.copeland_scores(curr_cands=[1, 2]) == {
        1: 1.0,
        2: 0.0 - 1.0,
    }
    assert condorcet_cycle_profile_with_ties.copeland_scores() == {
        0: 0.0,
        1: 0.0,
        2: 0.0,
    }
    assert condorcet_cycle_profile_with_ties.copeland_scores(curr_cands=[0, 2]) == {
        0: -1.0,
        2: 1.0,
    }
    assert prof.copeland_scores() == {0: 0.0, 1: 0.0}


def test_strict_maj_size(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    assert test_profile_with_ties.strict_maj_size() == 4
    assert condorcet_cycle_profile_with_ties.strict_maj_size() == 2


def test_plurality_scores(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    with pytest.raises(ValueError) as excinfo:
        test_profile_with_ties.plurality_scores() == {}
    assert (
        excinfo.value.args[0]
        == "Cannot find the plurality scores unless all voters rank a unique candidate in first place."
    )
    assert condorcet_cycle_profile_with_ties.plurality_scores() == {0: 1, 1: 1, 2: 1}
    assert condorcet_cycle_profile_with_ties.plurality_scores(curr_cands=[0, 2]) == {
        0: 1,
        2: 2,
    }


def test_plurality_scores_ignoring_overvotes(
    test_profile_with_ties, condorcet_cycle_profile_with_ties
):

    assert test_profile_with_ties.plurality_scores_ignoring_overvotes() == {
        0: 2,
        1: 3,
        2: 0,
    }
    assert condorcet_cycle_profile_with_ties.plurality_scores_ignoring_overvotes() == {
        0: 1,
        1: 1,
        2: 1,
    }
    assert condorcet_cycle_profile_with_ties.plurality_scores_ignoring_overvotes(
        curr_cands=[0, 2]
    ) == {0: 1, 2: 2}


def test_tops_scores(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    assert test_profile_with_ties.tops_scores() == {0: 3, 1: 3, 2: 1}
    assert condorcet_cycle_profile_with_ties.tops_scores() == {0: 1, 1: 1, 2: 1}
    assert condorcet_cycle_profile_with_ties.tops_scores(curr_cands=[0, 2]) == {
        0: 1,
        2: 2,
    }


def test_tops_scores_split(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    assert test_profile_with_ties.tops_scores(score_type="split") == {
        0: 2.5,
        1: 3.0,
        2: 0.5,
    }
    assert condorcet_cycle_profile_with_ties.tops_scores(score_type="split") == {
        0: 1,
        1: 1,
        2: 1,
    }
    assert condorcet_cycle_profile_with_ties.tops_scores(
        curr_cands=[0, 2], score_type="split"
    ) == {0: 1, 2: 2}


def test_borda_scores(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    assert test_profile_with_ties.borda_scores() == {0: -1, 1: 4, 2: -3}
    assert condorcet_cycle_profile_with_ties.borda_scores() == {0: 0, 1: 0, 2: 0}
    assert condorcet_cycle_profile_with_ties.borda_scores(curr_cands=[0, 2]) == {
        0: -1,
        2: 1,
    }


def test_count_methods(test_profile_with_ties):
    # the count / statistics helpers were untested
    p = test_profile_with_ties
    assert p.num_empty_rankings() == 0
    assert p.num_linear_orders() == 3
    assert p.num_truncated_linear_orders() == 2
    assert p.num_rankings_with_ties() == 1
    assert p.num_ranked_all_candidates() == 3
    assert p.num_ranking_each_candidate() == {0: 6, 1: 5, 2: 4}
    # NOTE: num_bullet_votes() returns 2 here because {0: 1, 1: 2} (a full
    # 2-candidate ranking) counts as a bullet vote under the current
    # is_bullet_vote definition. Decide whether that convention is intended
    # before asserting on it.


def test_remove_empty_rankings():
    prof = ProfileWithTies([{}, {}, {0: 1, 1: 2}])
    prof_without_ties = ProfileWithTies([{0: 1, 1: 2}])

    assert prof != prof_without_ties

    prof.remove_empty_rankings()
    assert prof == prof_without_ties


def test_truncate_overvotes():
    prof = ProfileWithTies(
        [{0: 1, 1: 2}, {1: 1, 2: 2, 0: 1}, {1: 2, 2: 1, 0: 2}, {2: 1, 0: 1}]
    )

    prof2 = ProfileWithTies([{0: 1, 1: 2}, {}, {2: 1}, {}])

    prof_truncated, report = prof.truncate_overvotes()
    assert prof_truncated == prof2


def test_is_truncated_linear(condorcet_cycle_profile_with_ties):
    assert condorcet_cycle_profile_with_ties.is_truncated_linear
    prof = ProfileWithTies([{0: 1}, {0: 1, 1: 2}, {0: 1, 1: 2, 2: 3}])
    assert prof.is_truncated_linear
    prof = ProfileWithTies(
        [{0: 1}, {0: 1, 1: 2}, {0: 1, 1: 2, 2: 3}], candidates=[0, 1, 2, 3]
    )
    assert prof.is_truncated_linear
    prof = ProfileWithTies([{}, {0: 1}, {0: 1, 1: 2}, {0: 1, 1: 2, 2: 3}])
    assert prof.is_truncated_linear
    prof = ProfileWithTies([{0: 1}, {0: 1, 1: 2}, {0: 1, 1: 2, 2: 2}])
    assert not prof.is_truncated_linear

    prof = ProfileWithTies([{0: 1}, {0: 1, 1: 1}, {0: 1, 1: 2, 2: 3}])
    assert not prof.is_truncated_linear


def test_add_unranked_candidates():
    prof = ProfileWithTies(
        [{0: 1, 1: 2}, {1: 1, 2: 2, 0: 1}, {2: 1, 0: 1}], candidates=[0, 1, 2, 3]
    )
    prof2 = ProfileWithTies(
        [
            {0: 1, 1: 2, 2: 3, 3: 3},
            {1: 1, 2: 2, 0: 1, 3: 3},
            {2: 1, 0: 1, 1: 3, 3: 3},
        ],
        candidates=[0, 1, 2, 3],
    )

    assert prof != prof2

    assert prof.add_unranked_candidates() == prof2


def test_to_linear_profile(condorcet_cycle_profile_with_ties):
    prof = condorcet_cycle_profile_with_ties.to_linear_profile()
    assert type(prof) == Profile
    assert prof == Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    prof = ProfileWithTies([{0: 1, 1: 2}], candidates=[0, 1])
    prof2 = prof.to_linear_profile()
    assert type(prof2) == Profile
    assert prof2 == Profile([[0, 1]])
    prof = ProfileWithTies([{0: 1, 1: 2}], candidates=[0, 1, 2])
    prof2 = prof.to_linear_profile()
    assert prof2 is None


def test_to_linear_profile2():
    prof = ProfileWithTies(
        [{"a": 1, "b": 2, "c": 3}, {"b": 1, "c": 2, "a": 3}, {"a": 1, "b": 2, "c": 3}],
        candidates=["a", "b", "c"],
    )
    prof2 = prof.to_linear_profile()
    assert type(prof2) == Profile

    prof3 = Profile([[0, 1, 2], [1, 2, 0], [0, 1, 2]])
    assert prof2 == prof3


def test_margin_graph(test_profile_with_ties, condorcet_cycle_profile_with_ties):

    mg = test_profile_with_ties.margin_graph()
    assert isinstance(mg, MarginGraph)
    assert test_profile_with_ties.candidates == mg.candidates
    assert test_profile_with_ties.margin(0, 1) == mg.margin(0, 1)
    assert test_profile_with_ties.margin(0, 2) == mg.margin(0, 2)
    assert test_profile_with_ties.margin(1, 2) == mg.margin(1, 2)

    mg = condorcet_cycle_profile_with_ties.margin_graph()
    assert isinstance(mg, MarginGraph)
    assert condorcet_cycle_profile_with_ties.candidates == mg.candidates
    assert condorcet_cycle_profile_with_ties.margin(0, 1) == mg.margin(0, 1)
    assert condorcet_cycle_profile_with_ties.margin(0, 2) == mg.margin(0, 2)
    assert condorcet_cycle_profile_with_ties.margin(1, 2) == mg.margin(1, 2)


def test_support_graph(test_profile_with_ties):
    sg = test_profile_with_ties.support_graph()
    assert isinstance(sg, SupportGraph)
    assert test_profile_with_ties.candidates == sg.candidates
    assert test_profile_with_ties.margin(0, 1) == sg.margin(0, 1)
    assert test_profile_with_ties.margin(0, 2) == sg.margin(0, 2)
    assert test_profile_with_ties.margin(1, 2) == sg.margin(1, 2)


def test_majority_graph(test_profile_with_ties):
    mg = test_profile_with_ties.majority_graph()
    assert isinstance(mg, MajorityGraph)
    assert test_profile_with_ties.candidates == mg.candidates
    assert test_profile_with_ties.majority_prefers(0, 1) == mg.majority_prefers(0, 1)
    assert test_profile_with_ties.majority_prefers(0, 2) == mg.majority_prefers(0, 2)
    assert test_profile_with_ties.majority_prefers(1, 2) == mg.majority_prefers(1, 2)


def test_cycles(test_profile_with_ties, condorcet_cycle_profile_with_ties):
    assert test_profile_with_ties.cycles() == []
    assert condorcet_cycle_profile_with_ties.cycles() == [[0, 1, 2]]


def test_is_uniquely_weighted(condorcet_cycle_profile_with_ties):

    assert not condorcet_cycle_profile_with_ties.is_uniquely_weighted()
    prof = ProfileWithTies([{0: 1, 1: 2}])
    assert prof.is_uniquely_weighted()
    prof = ProfileWithTies([{0: 1, 1: 2}], candidates=[0, 1, 2])
    assert not prof.is_uniquely_weighted()
    prof = ProfileWithTies([{0: 1, 1: 2}, {0: 2, 1: 1}])
    assert not prof.is_uniquely_weighted()


def test_remove_candidates(test_profile_with_ties):
    updated_prof = ProfileWithTies([{0: 1}, {2: 2, 0: 3}, {2: 1, 0: 1}], [2, 3, 1])
    new_prof = test_profile_with_ties.remove_candidates([1])
    assert new_prof == updated_prof
    assert new_prof.candidates == [0, 2]


def test_report(capsys, test_profile_with_ties):
    test_profile_with_ties.report()
    captured = capsys.readouterr()
    assert "There are 3 candidates and 6 rankings:" in captured.out
    assert "The number of empty rankings: 0" in captured.out
    assert "The number of rankings with ties: 1" in captured.out
    assert "The number of linear orders: 3" in captured.out
    assert "The number of truncated linear orders: 2" in captured.out


def test_display_rankings(test_profile_with_ties, capsys):

    test_profile_with_ties.display_rankings()
    captured = capsys.readouterr()
    assert "0 1 : 2" in captured.out
    assert "1 2 0 : 3" in captured.out
    assert "( 2  0 ) : 1" in captured.out


def test_anonymize():
    prof = ProfileWithTies(
        [
            {0: 1, 1: 2},
            {0: 1, 1: 2},
            {0: 1, 1: 2},
            {0: 1, 1: 2},
        ]
    )
    assert prof.rcounts == [1, 1, 1, 1]
    assert prof == prof.anonymize()
    assert prof.anonymize().rcounts == [4]


def test_description(condorcet_cycle_profile_with_ties):
    assert (
        condorcet_cycle_profile_with_ties.description()
        == r"ProfileWithTies([{0: 1, 1: 2, 2: 3}, {0: 2, 1: 3, 2: 1}, {0: 3, 1: 1, 2: 2}], rcounts=[1, 1, 1], cmap={0: '0', 1: '1', 2: '2'})"
    )


def test_to_latex(condorcet_cycle_profile_with_ties):
    assert condorcet_cycle_profile_with_ties.to_latex() == (
        "\\begin{tabular}{ccc}\n$1$ & $1$ & $1$\\\\\n\\hline\n"
        "$0$ & $2$ & $1$\\\\\n$1$ & $0$ & $2$\\\\\n$2$ & $1$ & $0$\\\\\n"
        "\\end{tabular}"
    )


def test_display(capsys, test_profile_with_ties):
    test_profile_with_ties.display()
    captured = capsys.readouterr()
    assert "| 2 | 3 |  1  |" in captured.out
    assert "| 0 | 1 | 2 0 |" in captured.out
    assert "| 1 | 2 |     |" in captured.out
    assert "|   | 0 |     |" in captured.out


def test_display_with_empty_ranking_does_not_crash():
    """ProfileWithTies explicitly supports empty ballots (abstentions)."""
    p = ProfileWithTies([{0: 1, 1: 2, 2: 3}, {}], [1, 1])
    assert p.num_empty_rankings() == 1
    # Should not raise:
    p.display()


def test_display_with_empty_ranking_shows_blank_column(capsys):
    # the abstention is still rendered (as a blank column with its count)
    p = ProfileWithTies([{0: 1, 1: 2, 2: 3}, {}], [1, 1])
    p.display()
    out = capsys.readouterr().out
    assert "| 1 | 1 |" in out


def test_display_margin_graph(test_profile_with_ties):
    # just test that the function runs without error
    test_profile_with_ties.display_margin_graph()


def test_display_support_graph(test_profile_with_ties):
    # just test that the function runs without error
    test_profile_with_ties.display_support_graph()


def test_to_from_preflib(test_profile_with_ties):
    instance = test_profile_with_ties.to_preflib_instance()
    assert isinstance(instance, OrdinalInstance)
    assert instance.num_voters == 6
    prof = ProfileWithTies.from_preflib(instance)
    assert prof == test_profile_with_ties


def test_write_read(tmp_path):
    prof = ProfileWithTies([{0: 1, 1: 0}, {1: 1, 2: 0}, {0: 1, 1: 1}])

    fname = prof.write(str(tmp_path / "prof"), file_format="abif")
    prof2 = ProfileWithTies.read(fname, file_format="abif", cand_type=int)
    assert prof == prof2

    fname = prof.write(str(tmp_path / "prof"), file_format="csv")
    prof2 = ProfileWithTies.read(fname, file_format="csv", cand_type=int)
    assert prof == prof2

    with pytest.raises(AssertionError) as excinfo:
        fname = prof.write(
            str(tmp_path / "prof"), file_format="csv", csv_format="rank_columns"
        )
    assert (
        "The profile must be truncated linear to use the rank_columns csv format."
        in str(excinfo.value)
    )

    fname = prof.write(str(tmp_path / "prof"), file_format="json")
    prof2 = ProfileWithTies.read(fname, file_format="json", cand_type=int)
    assert prof == prof2


def test_pickle_roundtrip(test_profile_with_ties):
    # ProfileWithTies must be picklable. It currently fails because
    # cand_to_cindex / cindex_to_cand are lambdas -- add __getstate__/__setstate__
    # to ProfileWithTies (mirroring Profile) to fix.
    p2 = pickle.loads(pickle.dumps(test_profile_with_ties))
    assert p2 == test_profile_with_ties
    assert p2.margin(1, 0) == test_profile_with_ties.margin(1, 0)
    assert p2.cand_to_cindex(1) == test_profile_with_ties.cand_to_cindex(1)


def test_eq():
    prof1 = ProfileWithTies([{0: 1, 1: 2}, {1: 1, 2: 2}, {0: 1, 1: 1}])
    prof2 = ProfileWithTies([{1: 1, 2: 5}, {0: 1, 1: 1}, {0: 1, 1: 2}])
    prof3 = ProfileWithTies([{1: 1, 2: 2}, {0: 1, 1: 2}, {0: 1, 1: 2}])
    assert prof1 == prof2
    assert not prof1 == prof3


def test_add():
    prof1 = ProfileWithTies([{0: 1, 1: 2}])
    prof2 = ProfileWithTies([{0: 1, 1: 2}])
    prof3 = ProfileWithTies([{0: 1, 1: 2}], rcounts=[2])
    assert prof1 + prof2 == prof3

    prof1 = ProfileWithTies([{0: 1, 1: 2}])
    prof2 = ProfileWithTies([{0: 1, 2: 2}])
    prof3 = ProfileWithTies([{0: 1, 1: 2}, {0: 1, 2: 2}])
    assert prof1 + prof2 == prof3


def test_replace_rankings():
    prof = ProfileWithTies(
        [
            Ranking({0: 1, 1: 2}),
        ]
    )
    correct_new_prof = ProfileWithTies(
        [
            Ranking({1: 1, 0: 2}),
        ]
    )
    new_prof = prof.replace_rankings(
        Ranking({0: 1, 1: 2}),
        Ranking({1: 1, 0: 2}),
        10,
        use_extended_strict_preference_for_comparison=False,
    )
    assert new_prof.candidates == prof.candidates
    assert new_prof.num_voters == prof.num_voters
    assert new_prof == correct_new_prof

    prof = ProfileWithTies(
        [
            Ranking({0: 1, 1: 2}),
        ]
    )
    correct_new_prof = ProfileWithTies(
        [
            Ranking({0: 1, 1: 2}),
        ]
    )
    new_prof = prof.replace_rankings(
        Ranking({1: 1, 0: 2}),
        Ranking({1: 1, 0: 2}),
        1,
        use_extended_strict_preference_for_comparison=False,
    )
    assert new_prof.candidates == prof.candidates
    assert new_prof.num_voters == prof.num_voters
    assert new_prof == prof

    prof = ProfileWithTies(
        [
            Ranking({0: 1, 1: 2, 2: 3}),
        ]
    )
    correct_new_prof = ProfileWithTies(
        [
            Ranking({2: 1, 1: 2}),
        ]
    )
    new_prof = prof.replace_rankings(
        Ranking({0: 1, 1: 2}),
        Ranking({2: 1, 1: 2}),
        1,
        use_extended_strict_preference_for_comparison=True,
    )
    assert new_prof.candidates == prof.candidates
    assert new_prof.num_voters == prof.num_voters
    assert new_prof == correct_new_prof

    prof = ProfileWithTies(
        [
            Ranking({0: 1, 1: 2}),
        ]
    )
    correct_new_prof = ProfileWithTies(
        [
            Ranking({2: 1, 1: 2}),
        ]
    )
    new_prof = prof.replace_rankings(
        Ranking({0: 1, 1: 2, 2: 3}),
        Ranking({2: 1, 1: 2}),
        1,
        use_extended_strict_preference_for_comparison=True,
    )
    assert new_prof.candidates == prof.candidates
    assert new_prof.num_voters == prof.num_voters
    assert new_prof == correct_new_prof

    prof = ProfileWithTies(
        [
            Ranking({0: 1, 1: 2}),
            Ranking({0: 2}),
            Ranking({0: 1, 1: 1}),
            Ranking({0: 1, 1: 2}),
            Ranking({0: 1, 1: 2, 2: 3}),
        ],
        rcounts=[2, 1, 1, 2, 1],
    )

    correct_new_prof = ProfileWithTies(
        [
            Ranking({2: 1, 1: 2}),
            Ranking({0: 2}),
            Ranking({0: 1, 1: 1}),
            Ranking({2: 1, 1: 2}),
            Ranking({0: 1, 1: 2}),
            Ranking({0: 1, 1: 2, 2: 3}),
        ],
        rcounts=[2, 1, 1, 1, 1, 1],
    )

    r1 = Ranking.from_linear_order((0, 1))
    new_prof = prof.replace_rankings(
        r1,
        Ranking.from_linear_order((2, 1)),
        3,
        use_extended_strict_preference_for_comparison=False,
    )
    assert new_prof.candidates == prof.candidates
    assert new_prof.num_voters == prof.num_voters
    assert new_prof == correct_new_prof


def test_subset_before_and_after_requesting_all_margins(monkeypatch):
    prof = ProfileWithTies([{"D": 1, "B": 2}], candidates=list("ABCD"))
    calls = []
    margin = prof.margin

    def count_margin(c1, c2):
        calls.append((c1, c2))
        return margin(c1, c2)

    monkeypatch.setattr(prof, "margin", count_margin)
    expected = [[0, 1], [-1, 0]]
    matrix, index = prof.strength_matrix(curr_cands=["D", "B"])
    np.testing.assert_array_equal(matrix, expected)
    assert index("D") == 0 and index("B") == 1
    assert len(calls) == 4
    assert prof._margin_cache is None

    full = prof.margin_matrix
    full[3, 1] = 99
    calls.clear()
    matrix, index = prof.strength_matrix(curr_cands=["D", "B"])
    np.testing.assert_array_equal(matrix, expected)
    assert index("D") == 0 and index("B") == 1
    matrix[0, 1] = 88
    assert prof.margin_matrix[3, 1] == 1
    assert not calls


def test_reordered_candidates_and_custom_strength():
    prof = ProfileWithTies([{10: 1, 30: 2}, {30: 1, 10: 2}], [4, 1])
    full, index = prof.strength_matrix(curr_cands=[10, 30])
    assert index(30) == 1
    np.testing.assert_array_equal(full, [[0, 3], [-3, 0]])
    margins, index = prof.strength_matrix(curr_cands=[30, 10])
    assert index(30) == 0 and index(10) == 1
    np.testing.assert_array_equal(margins, [[0, -3], [3, 0]])
    supports, _ = prof.strength_matrix([30, 10], strength_function=prof.support)
    np.testing.assert_array_equal(supports, [[0, 1], [4, 0]])
    np.testing.assert_array_equal(prof.margin_matrix, full)
    empty, _ = prof.strength_matrix(curr_cands=[])
    assert empty.size == 0


def test_switching_preferences_and_recomputing_counts():
    prof = ProfileWithTies([{0: 1, 1: 2}], [3], candidates=[0, 1, 2])
    assert prof.margin_matrix[0, 2] == 0
    prof.use_extended_strict_preference()
    assert prof.margin_matrix[0, 2] == 3
    prof.use_strict_preference()
    assert prof.margin_matrix[0, 2] == 0
    prof.rcounts[0] = 5
    prof.use_strict_preference()
    assert prof.margin_matrix[0, 1] == 5


def test_pickle_preserves_preferences_and_rebuilds_margins():
    prof = ProfileWithTies([{"A": 1}], candidates=["A", "B"])
    prof.use_extended_strict_preference()
    assert prof.margin_matrix[0, 1] == 1
    assert "_margin_cache" not in prof.__getstate__()
    restored = pickle.loads(pickle.dumps(prof))
    assert restored.using_extended_strict_preference
    assert restored._margin_cache is None
    np.testing.assert_array_equal(restored.margin_matrix, prof.margin_matrix)
    restored.use_strict_preference()
    assert restored.margin_matrix[0, 1] == 0


def test_copeland_scores_with_custom_weights():
    # A beats B, loses to C, and ties the nine candidates nobody ranked.
    candidates = list("ABCDEFGHIJKL")
    prof = ProfileWithTies([{"C": 1, "A": 2, "B": 3}], candidates=candidates)
    assert prof.copeland_scores()["A"] == 0.0
    assert prof.copeland_scores(scores=(1, 0.5, 0))["A"] == 5.5
    scores = prof.copeland_scores(scores=(3, 1, -2))
    assert scores["A"] == 3 + 9 - 2
    assert scores["C"] == 2 * 3 + 9
    assert scores["B"] == 9 - 2 * 2
    assert scores["D"] == 11.0


def test_copeland_scores_with_restricted_candidates():
    prof = ProfileWithTies([{20: 1, 10: 2, 30: 3}], candidates=range(0, 140, 10))
    # Remove 20, and use the reverse of the profile's candidate order.
    selected = [c for c in reversed(prof.candidates) if c != 20]
    expected = {c: 6.0 for c in selected}
    expected[10] = 6.5
    expected[30] = 5.5
    scores = prof.copeland_scores(curr_cands=selected, scores=(1, 0.5, 0))
    assert scores == expected
    assert list(scores) == selected

    # Repeat with the full matrix already saved.
    _ = prof.margin_matrix
    assert prof.copeland_scores(curr_cands=selected, scores=(1, 0.5, 0)) == expected
    assert prof.copeland_scores(curr_cands=[]) == {}
    assert prof.copeland_scores(curr_cands=[10], scores=(3, 2, 1)) == {10: 0.0}


def test_copeland_scores_after_switching_preferences():
    prof = ProfileWithTies([{0: 1}], candidates=range(12))
    assert prof.copeland_scores(scores=(1, 0.5, 0))[0] == 5.5
    prof.use_extended_strict_preference()
    assert prof.copeland_scores(scores=(1, 0.5, 0))[0] == 11.0
    prof.use_strict_preference()
    assert prof.copeland_scores(scores=(1, 0.5, 0))[0] == 5.5


def test_copeland_scores_preserve_custom_arithmetic():
    prof = ProfileWithTies([{}], candidates=range(12))
    for tie_score in (0.1, 2**60):
        expected = 0.0
        for _ in range(11):
            expected += tie_score
        assert prof.copeland_scores(scores=(1, tie_score, 0))[0] == expected


def test_full_matrix_matches_each_margin_and_returns_a_copy():
    p = ProfileWithTies(
        [{40: 1, 10: 3}, {20: 1, 10: 1}], [3, 2], candidates=[40, 30, 20, 10]
    )
    for change in (None, p.use_extended_strict_preference, p.use_strict_preference):
        if change:
            change()
        candidates = p.candidates
        expected = np.array([[p.margin(a, b) for b in candidates] for a in candidates])
        result = p.margin_matrix
        np.testing.assert_array_equal(result, expected)
        result[0, 1] = 9876
        np.testing.assert_array_equal(p.margin_matrix, expected)
        restricted, _ = p.strength_matrix(curr_cands=[40, 10])
        np.testing.assert_array_equal(restricted, expected[np.ix_([3, 0], [3, 0])])


def test_large_support_counts_that_differ_by_one():
    p = ProfileWithTies([{0: 1, 1: 2}, {1: 1, 0: 2}], [2**63 + 1, 2**63])
    np.testing.assert_array_equal(p.margin_matrix, [[0, 1], [-1, 0]])


def test_empty_margin_matrix_keeps_its_previous_shape():
    assert ProfileWithTies([]).margin_matrix.shape == (0,)


@pytest.mark.parametrize("points", [(1, 0, -1), (1, 0.5, 0), (2, 0.1, -0.3)])
def test_copeland_scores_match_ordered_pair_calculation(points):
    p = ProfileWithTies(
        [{"A": 1, "C": 3}, {"B": 1, "A": 1}], [7, 1], candidates=list("ABCDE")
    )
    for extended in [False, True]:
        if extended:
            p.use_extended_strict_preference()
        for selected in [[], ["A"], list("EDCBA"), list("DEBCD")]:
            expected = dict.fromkeys(selected, 0.0)
            for a in selected:
                for b in selected:
                    if a == b:
                        continue
                    margin = p.margin(a, b)
                    expected[a] += (
                        points[0]
                        if margin > 0
                        else points[2]
                        if margin < 0
                        else points[1]
                    )
            actual = p.copeland_scores(curr_cands=selected, scores=points)
            assert list(actual.items()) == list(expected.items())


def test_repeated_candidate_continues_from_the_previous_total():
    p = ProfileWithTies([{}], candidates=[0, 1, 2, 3])
    # The two rows for candidate 0 each contain three ties with other candidates.
    scores = p.copeland_scores(curr_cands=[0, 1, 2, 3, 0], scores=(1, 0.1, 0))
    expected = 0.0
    for _ in range(6):
        expected += 0.1
    assert scores[0] == expected


def test_supports_match_individual_preferences_after_switching_modes():
    # Exhaust all ways to omit or rank three candidates at levels 1 or 4.
    # X is outside the profile, and D is never ranked.
    for levels in product([None, 1, 4], repeat=3):
        ballot = {c: r for c, r in zip("ABC", levels) if r is not None}
        p = ProfileWithTies(
            [ballot, {"X": 1, "A": 2}, {}, {"B": 1}],
            [3, 2, 1, 0],
            candidates=list("ABCD"),
        )
        for extended in [False, True, False, True]:
            if extended:
                p.use_extended_strict_preference()
            elif p.using_extended_strict_preference:
                p.use_strict_preference()
            assert p.using_extended_strict_preference is extended
            for a, b in product(p.candidates, repeat=2):
                expected = 0
                for ranking, count in zip(*p.rankings_counts):
                    prefers = (
                        ranking.extended_strict_pref
                        if extended
                        else ranking.strict_pref
                    )
                    if prefers(a, b):
                        expected += count
                assert p.support(a, b) == expected
