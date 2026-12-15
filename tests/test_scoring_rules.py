import pytest

from pref_voting.profiles_with_ties import ProfileWithTies
from pref_voting.scoring_methods import *


@pytest.mark.parametrize(
    "voting_method, expected",
    [
        (
            plurality,
            {
                "condorcet_cycle": [0, 1, 2],
                "linear_profile_0": [0],
                "linear_profile_0_curr_cands": [1],
                "profile_single_voter": [0],
                "profile_single_voter_curr_cands": [0],
            },
        ),
        (
            borda,
            {
                "condorcet_cycle": [0, 1, 2],
                "linear_profile_0": [0],
                "linear_profile_0_curr_cands": [1],
                "profile_single_voter": [0],
                "profile_single_voter_curr_cands": [0],
            },
        ),
        (
            dowdall,
            {
                "condorcet_cycle": [0, 1, 2],
                "linear_profile_0": [0],
                "linear_profile_0_curr_cands": [1],
                "profile_single_voter": [0],
                "profile_single_voter_curr_cands": [0],
            },
        ),
        (
            anti_plurality,
            {
                "condorcet_cycle": [0, 1, 2],
                "linear_profile_0": [1],
                "linear_profile_0_curr_cands": [1],
                "profile_single_voter": [0, 1, 2],
                "profile_single_voter_curr_cands": [0],
            },
        ),
        (
            positive_negative_voting,
            {
                "condorcet_cycle": [0, 1, 2],
                "linear_profile_0": [0],
                "linear_profile_0_curr_cands": [1],
                "profile_single_voter": [0],
                "profile_single_voter_curr_cands": [0],
            },
        ),
    ],
)
def test_scoring_rules(
    voting_method, expected, condorcet_cycle, linear_profile_0, profile_single_voter
):
    assert voting_method(condorcet_cycle) == expected["condorcet_cycle"]
    assert voting_method(linear_profile_0) == expected["linear_profile_0"]
    if "linear_profile_0_curr_cands" in expected:
        assert (
            voting_method(linear_profile_0, curr_cands=[1, 2])
            == expected["linear_profile_0_curr_cands"]
        )
    assert voting_method(profile_single_voter) == expected["profile_single_voter"]
    assert (
        voting_method(profile_single_voter, curr_cands=[0, 1])
        == expected["profile_single_voter_curr_cands"]
    )


def test_scoring_rule(condorcet_cycle, linear_profile_0):
    assert scoring_rule(condorcet_cycle) == [0, 1, 2]
    assert scoring_rule(
        condorcet_cycle, score=lambda num_cands, rank: 1 if rank == 2 else 0
    ) == [0, 1, 2]
    assert scoring_rule(
        condorcet_cycle,
        curr_cands=[0, 1],
        score=lambda num_cands, rank: 1 if rank == 2 else 0,
    ) == [1]

    assert scoring_rule(linear_profile_0) == [0]
    assert scoring_rule(
        linear_profile_0, score=lambda num_cands, rank: 1 if rank == 2 else 0
    ) == [1]


def test_plurality_on_profiles_with_ties(profile_with_ties, profile_with_ties_linear_0):
    assert plurality(profile_with_ties_linear_0) == [0]
    with pytest.raises(ValueError) as excinfo:
        plurality(profile_with_ties)
    assert (
        "Cannot find the plurality scores unless all voters rank a unique candidate in first place."
        in str(excinfo.value)
    )


def test_borda_on_profiles_with_ties(profile_with_ties, profile_with_ties_linear_0):
    assert borda_for_profile_with_ties(profile_with_ties_linear_0) == [0]
    assert borda_for_profile_with_ties(profile_with_ties) == [0, 1]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=symmetric_borda_scores
    ) == [0, 1]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=domination_borda_scores
    ) == [0, 1, 2]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=weak_domination_borda_scores
    ) == [0, 1]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=non_domination_borda_scores
    ) == [0, 1]

    assert borda_for_profile_with_ties(profile_with_ties, curr_cands=[1, 2]) == [1]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=symmetric_borda_scores, curr_cands=[1, 2]
    ) == [1]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=domination_borda_scores, curr_cands=[1, 2]
    ) == [1]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=weak_domination_borda_scores, curr_cands=[1, 2]
    ) == [1]
    assert borda_for_profile_with_ties(
        profile_with_ties, borda_scores=non_domination_borda_scores, curr_cands=[1, 2]
    ) == [1]


def test_plurality_ranking(
    condorcet_cycle, linear_profile_0, profile_with_ties, profile_with_ties_linear_0
):
    assert plurality_ranking(condorcet_cycle) == Ranking({0: 1, 1: 1, 2: 1})
    assert plurality_ranking(condorcet_cycle, local=False) == Ranking(
        {0: 1, 1: 1, 2: 1}
    )
    assert plurality_ranking(condorcet_cycle, tie_breaking="alphabetic") == Ranking(
        {0: 1, 1: 2, 2: 3}
    )
    assert plurality_ranking(linear_profile_0) == Ranking({0: 1, 1: 3, 2: 2})
    assert plurality_ranking(profile_with_ties_linear_0) == Ranking({0: 1, 1: 3, 2: 2})
    with pytest.raises(ValueError) as excinfo:
        plurality_ranking(profile_with_ties)
    assert (
        "Cannot find the plurality scores unless all voters rank a unique candidate in first place."
        in str(excinfo.value)
    )


def test_plurality_ranking_curr_cands(
    condorcet_cycle, linear_profile_0, profile_with_ties_linear_0
):
    assert plurality_ranking(
        condorcet_cycle, curr_cands=[1, 2], local=False
    ) == Ranking({1: 1, 2: 1})
    assert plurality_ranking(condorcet_cycle, curr_cands=[1, 2], local=True) == Ranking(
        {1: 1, 2: 2}
    )
    assert plurality_ranking(linear_profile_0, curr_cands=[1, 2]) == Ranking(
        {1: 1, 2: 2}
    )
    assert plurality_ranking(profile_with_ties_linear_0, curr_cands=[1, 2]) == Ranking(
        {1: 1, 2: 2}
    )


def test_borda_ranking(condorcet_cycle, linear_profile_0):
    assert borda_ranking(condorcet_cycle) == Ranking({0: 1, 1: 1, 2: 1})
    assert borda_ranking(condorcet_cycle, curr_cands=[1, 2]) == Ranking({1: 1, 2: 2})
    assert borda_ranking(condorcet_cycle, curr_cands=[1, 2], local=False) == Ranking(
        {1: 1, 2: 1}
    )
    assert borda_ranking(condorcet_cycle, tie_breaking="alphabetic") == Ranking(
        {0: 1, 1: 2, 2: 3}
    )
    assert borda_ranking(linear_profile_0) == Ranking({0: 1, 1: 2, 2: 3})


def test_score_ranking(condorcet_cycle, linear_profile_0):
    assert score_ranking(condorcet_cycle) == Ranking({0: 1, 1: 1, 2: 1})
    assert score_ranking(
        linear_profile_0, score=lambda num_cands, rank: 1 if rank == 2 else 0
    ) == Ranking({0: 2, 1: 1, 2: 2})


def test_create_scoring_method():
    prof = Profile([[0, 1, 2]])
    scoring_method = create_scoring_method(lambda ncs, x: 1, "test")
    assert type(scoring_method) == VotingMethod
    assert scoring_method.name == "test"
    assert scoring_method(prof) == [0, 1, 2]


def test_marginal_borda_scores(linear_profile_0):
    # Two voters rank 0 > 1 > 2 and one ranks 2 > 1 > 0.
    p = linear_profile_0

    assert marginal_borda_scores(p) == {0: 2, 1: 0, 2: -2}
    assert borda(p, algorithm="marginal") == [0]

    # With 0 removed, only the comparison between 1 and 2 counts.
    assert marginal_borda_scores(p, curr_cands=[2, 1]) == {2: -1, 1: 1}
    assert borda(p, curr_cands=[2, 1], algorithm="marginal") == [1]


### 2. Test ties, unranked candidates and preference switching


def test_marginal_borda_with_ties_and_omissions():
    # Two voters tie 0 and 1 above 2 and leave 3 unranked.
    p = ProfileWithTies(
        [{0: 1, 1: 1, 2: 2}],
        rcounts=[2],
        candidates=[0, 1, 2, 3],
    )

    strict = {0: 2, 1: 2, 2: -4, 3: 0}
    assert marginal_borda_scores(p) == strict
    assert borda(p, algorithm="marginal") == [0, 1]

    p.use_extended_strict_preference()
    assert marginal_borda_scores(p) == {0: 4, 1: 4, 2: -2, 3: -6}

    p.use_strict_preference()
    assert marginal_borda_scores(p) == strict


def test_first_and_last_place_with_two_survivors():
    p = Profile([[3, 1, 2, 0], [1, 0, 2, 3], [2, 3, 1, 0]], [4, 1, 3])
    for survivors in ([0, 3], [3, 0]):
        assert p.plurality_scores(survivors) == {0: 1, 3: 7}
        assert anti_plurality(p, curr_cands=survivors) == [3]


def test_custom_scores_and_last_places_on_a_subset():
    p = Profile([[3, 1, 2, 0], [1, 0, 2, 3], [2, 3, 1, 0]], [4, 1, 3])
    selected = [3, 0, 2]

    def second_place(m, rank):
        return int(rank == 2)

    # Candidate 2 is second on five ballots, 3 on three, and 0 on none.
    assert scoring_rule(p, curr_cands=selected, score=second_place) == [2]
    ranking = score_ranking(p, curr_cands=selected, score=second_place)
    assert ranking.rmap == {2: 1, 3: 2, 0: 3}
    assert anti_plurality(p, curr_cands=selected) == [2]
    assert anti_plurality_ranking(p, curr_cands=selected).rmap == {2: 1, 3: 2, 0: 3}
