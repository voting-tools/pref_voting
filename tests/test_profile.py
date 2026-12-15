import pickle
from collections import Counter

import matplotlib
import numpy as np
import pytest
from preflibtools.instances import OrdinalInstance

from pref_voting.margin_based_methods import split_cycle_defeat
from pref_voting.profiles import Profile
from pref_voting.profiles_with_ties import ProfileWithTies
from pref_voting.weighted_majority_graphs import (
    MajorityGraph,
    MarginGraph,
    SupportGraph,
)

matplotlib.use("Agg")


@pytest.fixture
def test_profile():
    return Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1]], [2, 3, 1])


def test_create_profile():
    prof = Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1]], [2, 3, 1])
    assert prof.num_cands == 3
    assert prof.candidates == [0, 1, 2]
    assert prof.num_voters == 6
    assert prof.cindices == [0, 1, 2]


def test_rankings_counts(test_profile):
    rankings, counts = test_profile.rankings_counts
    expected_rankings = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    expected_rcounts = np.array([2, 3, 1])
    np.testing.assert_array_equal(rankings, expected_rankings)
    np.testing.assert_array_equal(counts, expected_rcounts)


def test_ranking_types1(test_profile):
    count_ranking_types1 = Counter(test_profile.ranking_types)
    count_ranking_types2 = Counter([(0, 1, 2), (1, 2, 0), (2, 0, 1)])
    assert count_ranking_types1 == count_ranking_types2


def test_ranking_types2():
    prof = Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 0, 1]], rcounts=[2, 3, 1, 2])
    count_ranking_types1 = Counter(prof.ranking_types)
    count_ranking_types2 = Counter([(0, 1, 2), (1, 2, 0), (2, 0, 1)])
    assert count_ranking_types1 == count_ranking_types2


def test_rankings1(test_profile):
    count_ranking_types1 = Counter(test_profile.rankings)
    count_ranking_types2 = Counter(
        [(0, 1, 2), (0, 1, 2), (1, 2, 0), (1, 2, 0), (1, 2, 0), (2, 0, 1)]
    )
    assert count_ranking_types1 == count_ranking_types2


def test_rankings2():
    prof = Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 0, 1]], rcounts=[2, 3, 1, 2])
    count_ranking_types1 = Counter(prof.rankings)
    count_ranking_types2 = Counter(
        [
            (0, 1, 2),
            (0, 1, 2),
            (1, 2, 0),
            (1, 2, 0),
            (1, 2, 0),
            (2, 0, 1),
            (2, 0, 1),
            (2, 0, 1),
        ]
    )
    assert count_ranking_types1 == count_ranking_types2


def test_rankings_as_indifference_list(test_profile):
    count_indiff_lists = Counter(test_profile.rankings_as_indifference_list)
    count_indiff_lists2 = Counter(
        [
            ((0,), (1,), (2,)),
            ((0,), (1,), (2,)),
            ((1,), (2,), (0,)),
            ((1,), (2,), (0,)),
            ((1,), (2,), (0,)),
            ((2,), (0,), (1,)),
        ]
    )
    assert count_indiff_lists == count_indiff_lists2


def test_counts(test_profile):
    assert test_profile.counts == [2, 3, 1]


def test_support(test_profile):
    assert test_profile.support(0, 1) == 3
    assert test_profile.support(1, 0) == 3
    assert test_profile.support(2, 0) == 4
    assert test_profile.support(0, 2) == 2
    assert test_profile.support(1, 2) == 5
    assert test_profile.support(2, 1) == 1


def test_margin(test_profile):
    assert test_profile.margin(0, 1) == 0
    assert test_profile.margin(1, 0) == 0
    assert test_profile.margin(2, 0) == 2
    assert test_profile.margin(0, 2) == -2
    assert test_profile.margin(1, 2) == 4
    assert test_profile.margin(2, 1) == -4


def test_majority_prefers(test_profile):
    assert not test_profile.majority_prefers(0, 1)
    assert not test_profile.majority_prefers(1, 0)
    assert test_profile.majority_prefers(2, 0)
    assert not test_profile.majority_prefers(0, 2)
    assert test_profile.majority_prefers(1, 2)
    assert not test_profile.majority_prefers(2, 1)


def test_is_tied(test_profile):
    assert test_profile.is_tied(0, 1)
    assert test_profile.is_tied(1, 0)
    assert not test_profile.is_tied(2, 0)
    assert not test_profile.is_tied(0, 2)
    assert not test_profile.is_tied(1, 2)
    assert not test_profile.is_tied(2, 1)


def test_strict_maj_size(test_profile):
    assert test_profile.strict_maj_size() == 4


def test_strict_maj_size_odd():
    # odd electorate was not covered: 5 voters -> strict majority is 3
    assert Profile([[0, 1, 2]], [5]).strict_maj_size() == 3


def test_margin_graph(test_profile):
    mg = test_profile.margin_graph()
    assert isinstance(mg, MarginGraph)
    assert test_profile.candidates == mg.candidates
    assert test_profile.margin(0, 1) == mg.margin(0, 1)
    assert test_profile.margin(0, 2) == mg.margin(0, 2)
    assert test_profile.margin(1, 2) == mg.margin(1, 2)


def test_support_graph(test_profile):
    sg = test_profile.support_graph()
    assert isinstance(sg, SupportGraph)
    assert test_profile.candidates == sg.candidates
    assert test_profile.margin(0, 1) == sg.margin(0, 1)
    assert test_profile.margin(0, 2) == sg.margin(0, 2)
    assert test_profile.margin(1, 2) == sg.margin(1, 2)

    assert test_profile.support(0, 1) == sg.support(0, 1)
    assert test_profile.support(1, 0) == sg.support(1, 0)
    assert test_profile.support(0, 2) == sg.support(0, 2)
    assert test_profile.support(2, 0) == sg.support(2, 0)
    assert test_profile.support(1, 2) == sg.support(1, 2)
    assert test_profile.support(2, 1) == sg.support(2, 1)


def test_majority_graph(test_profile):
    mg = test_profile.majority_graph()
    assert isinstance(mg, MajorityGraph)
    assert test_profile.candidates == mg.candidates
    assert test_profile.majority_prefers(0, 1) == mg.majority_prefers(0, 1)
    assert test_profile.majority_prefers(0, 2) == mg.majority_prefers(0, 2)
    assert test_profile.majority_prefers(1, 2) == mg.majority_prefers(1, 2)


def test_margin_matrix(test_profile):
    mm = test_profile.margin_matrix
    assert mm[0][0] == 0
    assert mm[1][1] == 0
    assert mm[2][2] == 0
    assert mm[0][1] == -mm[1][0]
    assert mm[0][2] == -mm[2][0]
    assert mm[2][1] == -mm[1][2]
    assert mm[0][1] == 0
    assert mm[2][0] == 2
    assert mm[1][2] == 4


def test_condorcet_winner(test_profile):
    prof = Profile([[0, 1, 2], [0, 2, 1], [1, 2, 0]])
    assert test_profile.condorcet_winner() == None
    assert prof.condorcet_winner() == 0


def test_weak_condorcet_winner(test_profile):
    prof = Profile([[0, 1, 2], [1, 0, 2]])
    assert test_profile.weak_condorcet_winner() == [1]
    assert prof.weak_condorcet_winner() == [0, 1]


def test_condorcet_loser(test_profile):
    # loser was not covered (only winner / weak winner were)
    assert test_profile.condorcet_loser() is None
    # unanimous 0 > 1 > 2: candidate 2 loses to everyone
    assert Profile([[0, 1, 2]], [3]).condorcet_loser() == 2


def test_score_methods(test_profile):
    # restriction (curr_cands) paths were untested at the Profile level
    assert test_profile.plurality_scores() == {0: 2, 1: 3, 2: 1}
    assert test_profile.plurality_scores(curr_cands=[0, 2]) == {0: 2, 2: 4}
    assert test_profile.borda_scores() == {0: 5, 1: 8, 2: 5}
    assert test_profile.borda_scores(curr_cands=[0, 2]) == {0: 2, 2: 4}
    assert test_profile.copeland_scores() == {0: -1.0, 1: 1.0, 2: 0.0}


def test_dominators_dominates(test_profile):
    assert test_profile.dominators(0) == [2]
    assert test_profile.dominates(1) == [2]


def test_is_uniquely_weighted(test_profile):
    assert not test_profile.is_uniquely_weighted()


def test_remove_candidates(test_profile):

    updated_prof = Profile([[0, 1], [1, 0], [1, 0]], [2, 3, 1])
    new_prof, orig_cnames = test_profile.remove_candidates([1])
    assert new_prof == updated_prof
    assert orig_cnames == {0: 0, 1: 2}


def test_apply_cand_permutation():
    # Test with a single ranking
    prof = Profile([[2, 0, 1]], rcounts=[1])
    perm = {0: 1, 1: 2, 2: 0}
    new_prof = prof.apply_cand_permutation(perm)
    assert new_prof._rankings.tolist() == [[0, 1, 2]]
    assert new_prof._rcounts.tolist() == [1]

    # Test with multiple rankings and counts
    prof = Profile([[0, 1, 2], [1, 2, 0]], rcounts=[2, 1])
    perm = {0: 2, 1: 0, 2: 1}
    new_prof = prof.apply_cand_permutation(perm)
    assert new_prof._rankings.tolist() == [[2, 0, 1], [0, 1, 2]]
    assert new_prof._rcounts.tolist() == [2, 1]
    assert new_prof.num_voters == 3

    # Test preservation of cmap
    cmap = {0: "A", 1: "B", 2: "C"}
    prof = Profile([[0, 1, 2]], [1], cmap=cmap)
    perm = {0: 1, 1: 2, 2: 0}
    new_prof = prof.apply_cand_permutation(perm)

    assert new_prof.cmap == cmap

    # Test invalid permutations
    prof = Profile([[0, 1, 2]], [1])

    # Not bijective (two candidates map to same value)
    with pytest.raises(
        AssertionError,
        match="Permutation must be a bijection on the set all candidates",
    ):
        prof.apply_cand_permutation({0: 1, 1: 1, 2: 2})

    # Invalid candidate in keys
    with pytest.raises(AssertionError, match="All keys must be valid candidates"):
        prof.apply_cand_permutation({0: 1, 1: 2, 3: 0})

    # Invalid candidate in values
    with pytest.raises(AssertionError, match="All values must be valid candidates"):
        prof.apply_cand_permutation({0: 1, 1: 2, 2: 3})

    # Missing candidate
    with pytest.raises(
        AssertionError,
        match="Permutation must be a bijection on the set all candidates",
    ):
        prof.apply_cand_permutation({0: 1, 1: 2})


def test_anonymize():
    prof = Profile([[0, 1], [0, 1], [0, 1]])
    anon_prof = prof.anonymize()
    assert anon_prof == prof
    assert list([list(r) for r in anon_prof._rankings]) == [[0, 1]]
    assert anon_prof._rcounts == [3]


def test_to_profile_with_ties(test_profile):
    prof_w_ties = test_profile.to_profile_with_ties()
    assert type(prof_w_ties) == ProfileWithTies
    assert test_profile.candidates == prof_w_ties.candidates
    assert test_profile.margin(0, 1) == prof_w_ties.margin(0, 1)
    assert test_profile.margin(0, 2) == prof_w_ties.margin(0, 2)
    assert test_profile.margin(1, 2) == prof_w_ties.margin(1, 2)


def test_pickle_roundtrip(test_profile):
    # Profile has custom __getstate__/__setstate__ that recompute _ranks/_tally
    p2 = pickle.loads(pickle.dumps(test_profile))
    assert p2 == test_profile
    assert p2.margin(1, 2) == test_profile.margin(1, 2)
    assert p2.support(0, 2) == test_profile.support(0, 2)


def test_to_latex(condorcet_cycle):

    assert (
        condorcet_cycle.to_latex()
        == "\\begin{tabular}{ccc}\n$1$ & $1$ & $1$\\\\\\hline \n$0$ & $1$ & $2$\\\\ \n$1$ & $2$ & $0$\\\\ \n$2$ & $0$ & $1$\n\\end{tabular}"
    )

    assert (
        condorcet_cycle.to_latex(cmap={0: "a", 1: "b", 2: "c"})
        == "\\begin{tabular}{ccc}\n$1$ & $1$ & $1$\\\\\\hline \n$a$ & $b$ & $c$\\\\ \n$b$ & $c$ & $a$\\\\ \n$c$ & $a$ & $b$\n\\end{tabular}"
    )


def test_display_margin_matrix(capsys, condorcet_cycle):
    condorcet_cycle.display_margin_matrix()

    # Capture the output
    captured = capsys.readouterr()

    assert (
        """+----+----+----+
|  0 |  1 | -1 |
+----+----+----+
| -1 |  0 |  1 |
+----+----+----+
|  1 | -1 |  0 |
+----+----+----+
"""
        in captured.out
    )


def test_display_margin_graph(condorcet_cycle):
    # just test that the function runs
    condorcet_cycle.display_margin_graph()


def test_display_margin_graph_with_defeat(condorcet_cycle):
    # just test that the function runs
    condorcet_cycle.display_margin_graph_with_defeat(
        split_cycle_defeat(condorcet_cycle)
    )


def test_description(condorcet_cycle):

    assert (
        condorcet_cycle.description()
        == "Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1]], rcounts=[1, 1, 1], cmap={0: '0', 1: '1', 2: '2'})"
    )


def test_display(capsys, condorcet_cycle):
    # just test that the function runs
    condorcet_cycle.display()
    captured = capsys.readouterr()
    assert (
        """+---+---+---+
| 1 | 1 | 1 |
+---+---+---+
| 0 | 1 | 2 |
| 1 | 2 | 0 |
| 2 | 0 | 1 |
+---+---+---+
"""
        in captured.out
    )


def test_to_from_preflib(condorcet_cycle):
    instance = condorcet_cycle.to_preflib_instance()
    assert isinstance(instance, OrdinalInstance)
    assert instance.num_voters == 3
    prof = Profile.from_preflib(instance)
    assert prof == condorcet_cycle


def test_write_read(tmp_path):
    prof = Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1]])

    fname = prof.write(str(tmp_path / "prof"), file_format="abif")
    prof2 = Profile.read(fname, file_format="abif")
    assert prof == prof2

    fname = prof.write(str(tmp_path / "prof"), file_format="csv")
    prof2 = Profile.read(fname, file_format="csv")
    assert prof == prof2

    fname = prof.write(
        str(tmp_path / "prof"), file_format="csv", csv_format="rank_columns"
    )
    prof2 = Profile.read(fname, file_format="csv", csv_format="rank_columns")
    assert prof == prof2

    fname = prof.write(str(tmp_path / "prof"), file_format="json")
    prof2 = Profile.read(fname, file_format="json")
    assert prof == prof2


def test_add(condorcet_cycle):
    r1 = Profile([[0, 1, 2]])
    r2 = Profile([[1, 2, 0]])
    r3 = Profile([[2, 0, 1]])
    prof = r1 + r2 + r3
    assert prof == condorcet_cycle


def test_eq(condorcet_cycle):
    prof = Profile([[1, 2, 0], [0, 1, 2], [2, 0, 1]], [1, 1, 1])
    assert prof == condorcet_cycle


def test_replace_ranking():
    prof = Profile([[0, 1, 2], [1, 2, 0], [0, 1, 2], [2, 0, 1]])
    correct_new_prof = Profile([[2, 1, 0], [1, 2, 0], [0, 1, 2], [2, 0, 1]])

    new_prof = prof.replace_rankings([0, 1, 2], [2, 1, 0], 1)

    assert new_prof == correct_new_prof
    assert new_prof.num_voters == prof.num_voters
    assert new_prof.candidates == prof.candidates

    prof = Profile([[0, 1, 2], [1, 2, 0], [0, 1, 2], [2, 0, 1]])
    correct_new_prof = Profile([[2, 1, 0], [1, 2, 0], [2, 1, 0], [2, 0, 1]])

    new_prof = prof.replace_rankings([0, 1, 2], [2, 1, 0], 2)

    assert new_prof == correct_new_prof
    assert new_prof.num_voters == prof.num_voters
    assert new_prof.candidates == prof.candidates

    prof = Profile([[1, 2, 0], [2, 0, 1]])
    new_prof = prof.replace_rankings([0, 1, 2], [2, 1, 0], 2)

    assert new_prof == prof
    assert new_prof.num_voters == prof.num_voters
    assert new_prof.candidates == prof.candidates


### truncate preference test


def _decode_best_to_worst(ranking_obj):
    """Given a ProfileWithTies Ranking, return candidates ordered best->worst."""
    rmap = ranking_obj.rmap
    return [int(c) for c in sorted(rmap, key=lambda c: rmap[c])]


def test_randomly_truncate_preserves_order():
    """With all probability mass on "rank every candidate", no truncation happens,
    so randomly_truncate must reproduce the input ranking exactly.

    Regression: it previously built the ballot as {cand: ranking[cand]}, indexing the ranking tuple by candidate id instead of by position, which scrambled the ranks.
    """
    orig = [2, 0, 1]  # candidate 2 best, then 0, then 1
    prof = Profile([orig], rcounts=[1])

    # all mass on "rank all 3 candidates" -> no truncation at all
    tprof = prof.randomly_truncate(truncation_prob_list=[0, 0, 1], seed=0)

    decoded = _decode_best_to_worst(tprof.rankings[0])
    assert decoded == orig, (
        f"randomly_truncate corrupted the order: got {decoded}, expected {orig}"
    )


def test_randomly_truncate_partial_keeps_top_k_in_order():
    """Keeping the top 2 candidates must keep them in the original relative order with ranks 0 and 1."""
    orig = [1, 2, 0]
    prof = Profile([orig], rcounts=[1])

    # all mass on "rank exactly 2 candidates" -> outcome is deterministic
    tprof = prof.randomly_truncate(truncation_prob_list=[0, 1, 0], seed=0)

    rmap = {int(c): int(r) for c, r in tprof.rankings[0].rmap.items()}
    # only the top two candidates (1 then 2) should be present, with ranks 0,1
    assert rmap == {1: 0, 2: 1}, f"unexpected truncated ballot: {rmap}"


def test_randomly_truncate_seed_is_reproducible():
    prof = Profile([[0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 3, 2]], rcounts=[5, 5, 5])
    p1 = prof.randomly_truncate(seed=42)
    p2 = prof.randomly_truncate(seed=42)
    # exact, order-preserving equality of the generated ballots
    assert [r.rmap for r in p1.rankings] == [r.rmap for r in p2.rankings]


def test_randomly_truncate_does_not_disturb_global_rng():
    prof = Profile([[0, 1, 2, 3], [3, 2, 1, 0]], rcounts=[5, 5])
    np.random.seed(123)
    expected = np.random.random()  # first global draw after seeding
    np.random.seed(123)
    prof.randomly_truncate(seed=0)  # must NOT consume from the global stream
    got = np.random.random()
    assert got == expected


def test_borda_scores_on_complete_and_restricted_ballots():
    p = Profile([[2, 0, 1], [1, 2, 0]], rcounts=[3, 2])

    assert p.borda_scores() == {0: 3, 1: 4, 2: 8}
    assert list(p.borda_scores(curr_cands=[2, 0]).items()) == [(2, 5), (0, 0)]
    assert p.borda_scores(curr_cands=[1]) == {1: 0}
    assert p.borda_scores(curr_cands=[]) == {}
    assert p.borda_scores() == {0: 3, 1: 4, 2: 8}


@pytest.mark.parametrize("dtype", [np.int8, np.uint64, np.int64])
def test_weighted_positions_and_pairwise_counts(dtype):
    # Repeated rankings, a zero count, and more voters than fit in int8.
    rows = [[2, 0, 3, 1], [3, 1, 0, 2], [2, 0, 3, 1], [1, 0, 2, 3]]
    weights = [120, 5, 100, 0]
    p = Profile(rows, np.array(weights, dtype=dtype))
    for c in p.candidates:
        for rank in range(1, 5):
            assert p.num_rank(c, rank) == sum(
                w for r, w in zip(rows, weights) if r[rank - 1] == c
            )
        for d in p.candidates:
            expected = sum(w for r, w in zip(rows, weights) if r.index(c) < r.index(d))
            assert p.support(c, d) == expected
            assert p.margin_matrix[c, d] == p.margin(c, d) == expected - p.support(d, c)

    restored = pickle.loads(pickle.dumps(p))
    assert restored.num_rank(2, 1) == 220
    assert restored.borda_scores() == p.borda_scores()
    assert restored.plurality_scores([3, 1, 0]) == {3: 5, 1: 0, 0: 220}


def test_weighted_rank_counts_do_not_round_to_float():
    count = 2**53 + 1
    p = Profile([[0, 1, 2], [1, 2, 0]], [count, 3])
    assert p.support(0, 1) == p.num_rank(0, 1) == count
    assert p.borda_scores([1, 0]) == p.plurality_scores([0, 1]) == {0: count, 1: 3}


def test_restore_profile_with_old_narrow_voter_counts():
    p = Profile([[0, 1], [0, 1]], [120, 100])
    state = p.__getstate__()
    state["_rcounts"] = np.array([120, 100], dtype=np.int8)
    restored = Profile.__new__(Profile)
    restored.__setstate__(state)
    assert restored.support(0, 1) == 220
    assert restored.num_rank(0, 1) == 220
    assert restored.borda_scores() == {0: 220, 1: 0}


def test_reject_unsigned_voter_count_that_would_become_negative():
    with pytest.raises(OverflowError):
        Profile([[0, 1]], np.array([2**63], dtype=np.uint64))


def test_subset_scores_and_removal_preserve_original_candidate_ids():
    rows = [[3, 1, 2, 0], [1, 0, 2, 3], [2, 3, 1, 0]]
    p = Profile(rows, [4, 1, 3])

    # Check scores when no candidates or only one candidate remains.
    assert p.plurality_scores([]) == p.borda_scores([]) == {}
    assert p.plurality_scores([2]) == {2: 8}
    assert p.borda_scores([2]) == {2: 0}

    # Restricting attention to a subset of candidates preserves their IDs.
    assert p.plurality_scores([3, 0, 2]) == {3: 4, 0: 1, 2: 3}
    assert p.borda_scores([3, 0, 2]) == {3: 11, 0: 2, 2: 11}

    # Remove candidate 1 and create a new profile.
    reduced, ids = p.remove_candidates([1])

    # Check the mapping from new candidate IDs to original candidate IDs.
    assert ids == {0: 0, 1: 2, 2: 3}

    # Check that the candidates have been correctly renumbered.
    assert reduced.rankings_counts[0].tolist() == [
        [2, 1, 0],
        [0, 1, 2],
        [1, 2, 0],
    ]

    # Voter counts should be preserved.
    assert reduced.rankings_counts[1].tolist() == [4, 1, 3]

    # The original profile should remain unchanged.
    assert p.rankings_counts[0].tolist() == rows
