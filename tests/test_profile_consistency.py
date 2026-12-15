"""Check that profile operations preserve voter counts and candidate identities."""

import pytest

from pref_voting.grade_profiles import GradeProfile
from pref_voting.pairwise_profiles import PairwiseProfile
from pref_voting.profiles import Profile
from pref_voting.profiles_with_ties import ProfileWithTies


def test_add_unranked_candidates_preserves_voter_counts():
    profile = ProfileWithTies([{"A": 1}, {"B": 1}], rcounts=[3, 1])

    completed = profile.add_unranked_candidates()

    # Three voters now rank A above B, and one ranks B above A.
    assert completed.num_voters == 4
    assert completed.support("A", "B") == 3
    assert completed.support("B", "A") == 1
    assert completed.condorcet_winner() == "A"


def test_add_unranked_candidates_combines_counts_for_identical_rankings():
    profile = ProfileWithTies([{"A": 1}, {"A": 1, "B": 2}], rcounts=[2, 3])

    completed = profile.add_unranked_candidates()

    # Adding B at the bottom of the first ranking makes both rankings A > B.
    assert completed.rcounts == [5]
    assert completed.support("A", "B") == 5


@pytest.mark.parametrize("extended", [False, True], ids=["strict", "extended"])
def test_anonymize_keeps_candidates_nobody_ranked(extended):
    profile = ProfileWithTies([{"A": 1}, {"A": 1}], candidates=["A", "B"])
    if extended:
        profile.use_extended_strict_preference()

    anonymous = profile.anonymize()

    assert anonymous.candidates == ["A", "B"]
    assert anonymous.rcounts == [2]
    assert anonymous.using_extended_strict_preference == extended
    assert anonymous.support("A", "B") == (2 if extended else 0)


def test_remove_candidates_updates_names_after_renumbering():
    profile = Profile([[2, 0, 1]], cmap={0: "Ada", 1: "Bea", 2: "Cy"})

    reduced, original_ids = profile.remove_candidates([1])

    # Cy changes from candidate 2 to candidate 1 when Bea is removed.
    assert original_ids == {0: 0, 1: 2}
    assert reduced.cmap == {0: "Ada", 1: "Cy"}
    assert profile.cmap == {0: "Ada", 1: "Bea", 2: "Cy"}


def test_remove_candidates_keeps_numerical_names_by_default():
    profile = Profile([[2, 0, 1]])

    reduced, original_ids = profile.remove_candidates([1])

    # Candidate 2 now has ID 1, but still appears as "2".
    assert reduced.cmap == {0: "0", 1: "2"}
    assert original_ids == {0: 0, 1: 2}


def test_remove_candidates_overwrite_cmap_uses_new_ids_as_names():
    profile = Profile([[2, 0, 1]], cmap={0: "Ada", 1: "Bea", 2: "Cy"})

    reduced, original_ids = profile.remove_candidates([1], overwrite_cmap=True)

    assert reduced.cmap == {0: "0", 1: "1"}
    assert original_ids == {0: 0, 1: 2}
    assert profile.cmap == {0: "Ada", 1: "Bea", 2: "Cy"}


def test_randomly_truncate_keeps_candidates_omitted_from_every_ballot():
    profile = Profile([[0, 1, 2], [1, 0, 2]], rcounts=[2, 1])

    # Every voter keeps only their first choice, so nobody ranks candidate 2.
    truncated = profile.randomly_truncate(truncation_prob_list=[1, 0, 0])

    assert truncated.candidates == [0, 1, 2]
    assert truncated.num_voters == 3
    assert all(2 not in ranking.cands for ranking in truncated.rankings)
    assert truncated.support(0, 2) == 0


def test_min_ignores_grades_with_zero_voters():
    profile = GradeProfile([{"A": 0}, {"A": 2}], [0, 2], gcounts=[0, 3])

    assert profile.min("A") == 2


def test_max_ignores_grades_with_zero_voters():
    # Three voters gave A a zero. Nobody gave A a four.
    profile = GradeProfile([{"A": 0}, {"A": 4}], [0, 4], gcounts=[3, 0])

    assert profile.max("A") == 0


def test_min_and_max_ignore_zero_counts_with_a_custom_grade_order():
    # The best grade is listed first. Only B and C were actually submitted.
    profile = GradeProfile(
        [{"X": "A"}, {"X": "B"}, {"X": "C"}, {"X": "D"}],
        grades=["A", "B", "C", "D"],
        gcounts=[0, 2, 1, 0],
        grade_order=["A", "B", "C", "D"],
    )

    assert (profile.min("X"), profile.max("X")) == ("C", "B")


@pytest.mark.parametrize("counts", [[3], [3, 1, 2]], ids=["too-few", "too-many"])
def test_pairwise_profile_requires_one_count_per_ballot(counts):
    ballots = [[("A", "B")], [("B", "A")]]

    with pytest.raises(ValueError):
        PairwiseProfile(ballots, rcounts=counts)


def test_add_unranked_candidates_preserves_candidates_with_no_ballots():
    profile = ProfileWithTies([], candidates=["A", "B"])

    completed = profile.add_unranked_candidates()

    assert completed.candidates == ["A", "B"]
    assert completed.num_voters == 0
    assert completed.rankings == []


def test_add_unranked_candidates_with_an_empty_ballot():
    profile = ProfileWithTies([{}], candidates=["A", "B"])

    completed = profile.add_unranked_candidates()

    assert completed.candidates == ["A", "B"]
    assert completed.num_voters == 1
    assert completed.rankings[0].indiff("A", "B")
