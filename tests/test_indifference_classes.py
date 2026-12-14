"""Check indifference classes and their use in grade and utility rankings."""

import pytest

from pref_voting.grade_profiles import GradeProfile
from pref_voting.mappings import Grade, Utility, _Mapping


def test_indifference_classes_on_an_unsorted_subset():
    g = Grade({"A": 2, "B": 4, "C": 2, "D": 0, "E": 4}, [0, 2, 4])
    items = ["C", "B", "A", "E"]  # D is outside this subset.

    # C and A are tied. They stay in input order under either option.
    assert g._indifference_classes(items) == [["C", "A"], ["B", "E"]]
    assert g._indifference_classes(items, order_by_value=True) == [
        ["B", "E"], ["C", "A"]
    ]
    assert items == ["C", "B", "A", "E"]


def test_zero_and_unassigned_items_in_both_orders():
    g = Grade({"A": 0, "C": 4}, [0, 4], candidates=list("ABCD"))
    items = ["D", "A", "B", "C"]
    assert g._indifference_classes(items) == [["A"], ["C"]]
    assert g._indifference_classes(items, use_extended=True) == [
        ["D", "B"], ["A"], ["C"]
    ]
    assert g._indifference_classes(items, use_extended=True, order_by_value=True) == [
        ["C"], ["A"], ["D", "B"]
    ]
    assert g.ranking().rmap == {"C": 1, "A": 2}
    assert g.extended_ranking().rmap == {"C": 1, "A": 2, "B": 3, "D": 3}


def test_custom_comparison_can_tie_different_values():
    # Values with the same integer part are tied.
    def compare(x, y):
        return int(x) - int(y)

    m = _Mapping({"A": 2.1, "B": 3.0, "C": 2.8}, compare_function=compare)
    assert m.sorted_domain() == [["B"], ["A", "C"]]


def test_utility_ties_and_omissions():
    u = Utility({"A": -2, "B": 1, "C": 1}, domain=["C", "D", "A", "B"])
    # Ordinary ranking starts from the sorted keys. Extended ranking
    # starts from the full domain, whose order puts C before B.
    assert u.sorted_domain() == [["B", "C"], ["A"]]
    assert u.sorted_domain(extended=True) == [["C", "B"], ["A"], ["D"]]
    assert u.ranking().rmap == {"B": 1, "C": 1, "A": 2}
    assert u.extended_ranking().rmap == {"C": 1, "B": 1, "A": 2, "D": 3}


def test_empty_and_repeated_items():
    m = _Mapping({"A": 1, "B": 2}, domain=list("ABCD"))
    assert m._indifference_classes([]) == []
    assert m._indifference_classes(["C", "D"]) == []
    assert m._indifference_classes(["C", "D"], use_extended=True) == [["C", "D"]]
    assert m._indifference_classes(["A", "B", "A"]) == [["A", "A"], ["B"]]


@pytest.mark.parametrize("order", [None, [0, 2, 4]])
def test_to_ranking_profile_counts_zero_ties_and_omissions(order):
    grades = GradeProfile(
        [{"Z": 0, "C": 4, "A": 4}, {}, {"A": 0, "C": 2}],
        [0, 2, 4],
        gcounts=[3, 2, 0],
        candidates=list("ABCZ"),
        grade_order=order,
        cmap={c: c.lower() for c in "ABCZ"},
    )
    profile = grades.to_ranking_profile()
    rankings, counts = profile.rankings_counts
    assert counts == [3, 2, 0]
    assert profile.candidates == grades.candidates
    assert profile.cmap == grades.cmap
    assert not profile.using_extended_strict_preference
    assert profile.margin("Z", "B") == 0
    assert profile.margin("A", "Z") == (3 if order is None else -3)
    if order is None:
        expected = [{"A": 1, "C": 1, "Z": 2}, {}, {"C": 1, "A": 2}]
    else:
        expected = [{"Z": 1, "A": 2, "C": 2}, {}, {"A": 1, "C": 2}]
    assert [r.rmap for r in rankings] == expected


def test_unobserved_grade_leaves_no_gap_in_ranks():
    grades = GradeProfile(
        [{"A": "good", "B": "bad"}],
        ["bad", "fair", "good"],
        grade_order=["good", "fair", "bad"],
    )
    assert grades.to_ranking_profile().rankings[0].rmap == {"A": 1, "B": 2}


@pytest.mark.parametrize("ballot", [{"A": 2, "B": 1}, {"A": 2}])
def test_incomplete_grade_order_still_raises(ballot):
    grades = GradeProfile([ballot], [1, 2], grade_order=[1])
    with pytest.raises(ValueError):
        grades.to_ranking_profile()
