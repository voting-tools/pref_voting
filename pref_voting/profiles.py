"""
File: profiles.py
Author: Wes Holliday (wesholliday@berkeley.edu) and Eric Pacuit (epacuit@umd.edu)
Date: December 7, 2020
Updated: January 5, 2022
Updated: July 9, 2022

Functions to reason about profiles of linear orders.
"""

# turn off future warnings.
# getting the following warning when calling tabulate to display a profile:
# /Library/Frameworks/Python.framework/Versions/3.8/lib/python3.8/site-packages/tabulate.py:1027: FutureWarning: elementwise comparison failed; returning scalar instead, but in the future will perform elementwise comparison
#  if headers == "keys" and not rows:
# see https://stackoverflow.com/questions/40659212/futurewarning-elementwise-comparison-failed-returning-scalar-but-in-the-futur
#
import warnings
from math import ceil

import numpy as np
from tabulate import tabulate

from pref_voting.weighted_majority_graphs import (
    MajorityGraph,
    MarginGraph,
    SupportGraph,
)

warnings.simplefilter(action="ignore", category=FutureWarning)


def _find_updated_profile(rankings, cands_to_ignore, num_cands):
    """Remove candidates from each ranking, preserving order and candidate IDs."""
    if len(cands_to_ignore) == 0:
        return rankings

    keep = np.ones(num_cands, dtype=bool)
    keep[np.asarray(cands_to_ignore, dtype=int)] = False
    # Each complete ranking contains every remaining candidate exactly once.
    return rankings[keep[rankings]].reshape(len(rankings), int(keep.sum()))


# #######
# Profiles
# #######


class Profile(object):
    r"""An anonymous profile of linear rankings of :math:`n` candidates.  It is assumed that the candidates are named :math:`0, 1, \ldots, n-1` and a ranking of the candidates is a list of candidate names.  For instance, the list ``[0, 2, 1]`` represents the ranking in which :math:`0` is ranked above :math:`2`, :math:`2` is ranked above :math:`1`, and :math:`0` is ranked above :math:`1`.

    :param rankings: List of rankings in the profile, where a ranking is a list of candidates.
    :type rankings: list[list[int]]
    :param rcounts: List of the number of voters associated with each ranking.  Should be the same length as rankings.   If not provided, it is assumed that 1 voters submitted each element of ``rankings``.
    :type rcounts: list[int], optional
    :param cmap: Dictionary mapping candidates (integers) to candidate names (strings).  If not provided, each candidate name is mapped to itself.
    :type cmap: dict[int: str], optional

    :Example:

    The following code creates a profile in which
    2 voters submitted the ranking ``[0, 1, 2]``, 3 voters submitted the ranking ``[1, 2, 0]``, and 1 voter submitted the ranking ``[2, 0, 1]``:

    .. code-block:: python

            prof = Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1]], [2, 3, 1])

    .. warning:: In profiles with :math:`n` candidates, the candidates must be named using the integers :math:`0, 1, 2, \ldots, n`. So, the following will produce an error: ``Profile([[0, 1, 3]])``.
    """

    def __init__(self, rankings, rcounts=None, cmap=None):
        """constructor method"""

        self.num_cands = len(rankings[0]) if len(rankings) > 0 else 0
        """The number of candidates"""

        self.candidates = list(range(0, self.num_cands))

        # needed for uniformity with ProfileWithTies and MarginGraph
        self.cindices = self.candidates
        self.cand_to_cindex = lambda c: c
        self.cindex_to_cand = lambda i: i

        # linear ordering of the candidates for each voter
        self._rankings = np.array(rankings)

        self._rcounts = (
            np.ones(len(rankings), dtype=int) if rcounts is None else np.array(rcounts)
        )
        self._compute_ranks_and_tallies()

        # mapping candidates to candidate names
        self.cmap = cmap if cmap is not None else {c: str(c) for c in self.candidates}

        # total number of voters
        self.num_voters = np.sum(self._rcounts)
        """The number of voters in the election."""

        self.is_truncated_linear = True
        """The profile is a (truncated) linear order profile. This is needed for compatability with the ProfileWithTies class. """

    def _compute_ranks_and_tallies(self):
        """Build the tables used by support(), num_rank() and the scoring rules."""
        # Both new profiles and older saved profiles can have narrow counts.
        if self._rcounts.dtype == np.uint64 and np.any(
            self._rcounts > np.iinfo(np.int64).max
        ):
            raise OverflowError("A voter count exceeds the signed 64-bit maximum.")
        if self._rcounts.dtype.kind in "iub":
            self._rcounts = self._rcounts.astype(np.int64, copy=False)

        if self.num_cands == 0:
            self._ranks = np.empty((len(self._rankings), 0), dtype=int)
            self._tally = np.empty((0, 0), dtype=int)
            self._rank_counts = np.empty((0, 0), dtype=int)
            return

        # A complete ballot contains each candidate once.
        assert self._rankings.shape[1] == self.num_cands and np.all(
            np.sort(self._rankings, axis=1) == self.candidates
        ), f"The candidates must be from the set {self.candidates}."

        # In [2, 0, 1], candidates 0, 1 and 2 have ranks 2, 3 and 1.
        self._ranks = np.argsort(self._rankings, axis=1) + 1
        self._rank_counts = self._count_ranks(self._rankings)

        # Store each candidate's ranks together in one row.
        ranks_by_candidate = self._ranks.T.copy()
        self._tally = np.empty_like(self._rank_counts)

        for c in self.candidates:
            # Row d marks the ballots on which c ranks above d.
            prefers_c = ranks_by_candidate[c] < ranks_by_candidate

            # Sum the voter counts of the marked ballots for each opponent.
            self._tally[c] = np.dot(prefers_c, self._rcounts)

    def _count_ranks(self, rankings):
        """Count voters at each (candidate, position), including repeated ballots."""
        counts = np.zeros(
            (self.num_cands, rankings.shape[1]), dtype=self._rcounts.dtype
        )
        positions = np.arange(rankings.shape[1])
        np.add.at(counts, (rankings, positions), self._rcounts[:, None])
        return counts

    def _get_rank_counts(self, candidates):
        """Return the number of voters who rank each candidate at each
        position after restricting the profile to the given candidates.

        Entry [c, 0] is the number of voters who rank candidate c first,
        entry [c, 1] is the number who rank candidate c second, and so on.
        """

        # If all candidates are included, use the counts already
        # calculated when the profile was created.
        if len(candidates) == self.num_cands:
            return self._rank_counts

        # Removing candidates can change the positions of the remaining
        # candidates, so we must recalculate the rank counts.
        removed = [c for c in self.candidates if c not in candidates]
        rankings = _find_updated_profile(self._rankings, removed, self.num_cands)

        return self._count_ranks(rankings)

    @property
    def rankings_counts(self):
        """
        Returns the submitted rankings and the list of counts.
        """

        return self._rankings, self._rcounts

    @property
    def ranking_types(self):
        """
        Returns a list of all the type of rankings in the profile as a list of tuples.
        """
        return list(set([tuple(r) for r in self._rankings]))

    @property
    def rankings(self):
        """
        Return a list of all individual rankings in the profile.  The type is a list of tuples of integers.
        """

        return [
            tuple(r)
            for ridx, r in enumerate(self._rankings)
            for n in range(self._rcounts[ridx])
        ]

    @property
    def rankings_as_indifference_list(self):
        """
        Return a list of all individual rankings as indifference lists in the profile.  An indifference list of a ranking is a tuple of tuples.  Since the rankings are linear orders, an indifference list is a tuple of tuples consisting of a single candidate.   The return type is a list of indifference lists.
        """

        return [
            tuple([(c,) for c in r])
            for ridx, r in enumerate(self._rankings)
            for n in range(self._rcounts[ridx])
        ]

    @property
    def counts(self):
        """
        Returns a list of the counts of  the rankings in the profile.   The type is a list of integers.
        """

        return list(self._rcounts)

    def support(self, c1, c2):
        """The number of voters that rank :math:`c1` above :math:`c2`

        :param c1: the first candidate
        :type c1: int
        :param c2: the second candidate
        :type c2: int
        :rtype: int

        """

        return self._tally[c1][c2]

    def margin(self, c1, c2):
        """The number of voters that rank :math:`c1` above :math:`c2` minus the number of voters that rank :math:`c2` above :math:`c1`.

        :param c1: the first candidate
        :type c1: int
        :param c2: the second candidate
        :type c2: int
        :rtype: int

        """
        return self._tally.item(c1, c2) - self._tally.item(c2, c1)

    def majority_prefers(self, c1, c2):
        """Returns true if more voters rank :math:`c1` over :math:`c2` than :math:`c2` over :math:`c1`; otherwise false.

        :param c1: the first candidate
        :type c1: int
        :param c2: the second candidate
        :type c2: int
        :rtype: bool

        """

        return self._tally.item(c1, c2) > self._tally.item(c2, c1)

    def is_tied(self, c1, c2):
        """Returns True if ``c1`` tied with ``c2``.  That is, the same number of voters rank ``c1`` over ``c2`` as ``c2`` over ``c1``."""

        return self._tally.item(c1, c2) == self._tally.item(c2, c1)

    def _get_margin_matrix(self, candidates):
        """Return the margin matrix with rows and columns in the order of candidates."""

        # Preserve the empty array returned by strength_matrix(curr_cands=[]).
        if not candidates:
            return np.array([])

        # In a Profile, candidate numbers are the row and column indices
        # of the support matrix.
        support_matrix = self._tally

        if candidates != self.candidates:
            # Select the requested candidates before computing their margins.
            support_matrix = self._tally[np.ix_(candidates, candidates)]

        # Subtract support for c2 over c1 from support for c1 over c2.
        return support_matrix - support_matrix.T

    @property
    def margin_matrix(self):
        """Return the margin matrix as a NumPy array.

        Entry [i, j] is the margin of candidate i over candidate j.
        """
        return self._get_margin_matrix(self.candidates)

    def strength_matrix(self, curr_cands=None, strength_function=None):
        """Return the strength matrix and a function mapping candidates to indices.

        Rows and columns follow the order of curr_cands, or self.candidates
        if curr_cands is omitted. The entry for c1 and c2 is their margin
        unless a different strength_function is supplied.
        """

        if curr_cands is None:
            candidates = self.candidates
            cand_to_cindex = self.cand_to_cindex
        else:
            candidates = list(curr_cands)
            # Indices in the returned matrix follow the requested order.
            cand_to_cindex = candidates.index

        if strength_function is None:
            matrix = self._get_margin_matrix(candidates)
        else:
            matrix = np.array(
                [[strength_function(c1, c2) for c2 in candidates] for c1 in candidates]
            )

        return matrix, cand_to_cindex

    def cycles(self):
        """Return a list of the cycles in the profile."""

        return self.margin_graph().cycles()

    def num_rank(self, c, level):
        """The number of voters that rank candidate ``c`` at position ``level``

        :param c: the candidate
        :type c: int
        :param level: the position of the candidate in the rankings
        :type level: int

        """

        if c not in self.candidates:
            return 0
        return self._rank_counts.item(c, level - 1)

    def _first_or_last_place_scores(self, candidates, *, last=False):
        """Count each ranking once, even when several candidates have been removed."""
        if len(candidates) == 0:
            return {}
        if len(candidates) == self.num_cands:
            column = -1 if last else 0
            return {c: self._rank_counts.item(c, column) for c in candidates}

        # With two candidates, a first-place vote for a is exactly a vote
        # for a over b. A last-place vote for a is a vote for b over a.
        if len(candidates) == 2:
            a, b = candidates
            first_a = self._tally.item(a, b)
            first_b = self._tally.item(b, a)
            return {a: first_b, b: first_a} if last else {a: first_a, b: first_b}

        # The first True in each row identifies the highest remaining candidate.
        # Reading the rankings backwards gives the lowest remaining candidate.
        rankings = self._rankings[:, ::-1] if last else self._rankings
        remaining = np.zeros(self.num_cands, dtype=bool)
        remaining[list(candidates)] = True
        positions = remaining[rankings].argmax(axis=1)
        choices = rankings[np.arange(len(rankings)), positions]
        counts = np.zeros(self.num_cands, dtype=self._rank_counts.dtype)
        np.add.at(counts, choices, self._rcounts)
        return {c: counts.item(c) for c in candidates}

    def plurality_scores(self, curr_cands=None):
        """The plurality scores in the profile restricted to the candidates in ``curr_cands``.

        The **plurality score** for candidate :math:`c` is the number of voters that rank :math:`c` in first place.

        :param curr_cands: restrict attention to candidates in this list. Defaults to all candidates in the profile if not provided.
        :type curr_cands: list[int], optional
        :returns: a dictionary associating each candidate in ``curr_cands`` with its plurality score.
        """
        candidates = self.candidates if curr_cands is None else curr_cands
        return self._first_or_last_place_scores(candidates)

    def borda_scores(self, curr_cands=None):
        """The Borda scores in the profile restricted to the candidates in ``curr_cands``.

        The **Borda score** for candidate :math:`c` is calculate as follows: the score assigned to :math:`c` by a ranking is the number of candidates ranked below :math:`c`.  The Borda score is the sum of the score assigned to :math:`c` by each ranking in the ballot.

        :param curr_cands: restrict attention to candidates in this list. Defaults to all candidates in the profile if not provided.
        :type curr_cands: list[int], optional
        :returns: a dictionary associating each candidate in ``curr_cands`` with its Borda score.
        """

        candidates = self.candidates if curr_cands is None else curr_cands
        if len(candidates) == 0:
            return {}

        # Each voter gives c one point for every remaining candidate below c.
        # For linear orders this is exactly the sum of c's pairwise supports.
        supports = self._tally
        if candidates is not self.candidates:
            supports = supports[np.ix_(candidates, candidates)]
        return dict(zip(candidates, supports.sum(axis=1).tolist()))

    def dominators(self, cand, curr_cands=None):
        """Returns the list of candidates that are majority preferred to ``cand`` in the profile restricted to the candidates in ``curr_cands``."""
        candidates = self.candidates if curr_cands is None else curr_cands

        return [c for c in candidates if self.majority_prefers(c, cand)]

    def dominates(self, cand, curr_cands=None):
        """Returns the list of candidates that ``cand`` is majority preferred to in the profiles restricted to ``curr_cands``."""
        candidates = self.candidates if curr_cands is None else curr_cands

        return [c for c in candidates if self.majority_prefers(cand, c)]

    def copeland_scores(self, curr_cands=None, scores=(1, 0, -1)):
        """The Copeland scores in the profile restricted to the candidates in ``curr_cands``.

        The **Copeland score** for candidate :math:`c` is calculated as follows:  :math:`c` receives ``scores[0]`` points for every candidate that  :math:`c` is majority preferred to, ``scores[1]`` points for every candidate that is tied with :math:`c`, and ``scores[2]`` points for every candidate that is majority preferred to :math:`c`. The default ``scores`` is ``(1, 0, -1)``.


        :param curr_cands: restrict attention to candidates in this list. Defaults to all candidates in the profile if not provided.
        :type curr_cands: list[int], optional
        :param scores: the scores used to calculate the Copeland score of a candidate :math:`c`: ``scores[0]`` is for the candidates that :math:`c` is majority preferred to; ``scores[1]`` is the number of candidates tied with :math:`c`; and ``scores[2]`` is the number of candidate majority preferred to :math:`c`.  The default value is ``scores = (1, 0, -1)``
        :type scores: tuple[int], optional
        :returns: a dictionary associating each candidate in ``curr_cands`` with its Copeland score.

        """

        wscore, tscore, lscore = scores
        candidates = self.candidates if curr_cands is None else curr_cands
        c_scores = {c: 0.0 for c in candidates}
        for c1 in candidates:
            for c2 in candidates:
                if self.majority_prefers(c1, c2):
                    c_scores[c1] += wscore
                elif self.majority_prefers(c2, c1):
                    c_scores[c1] += lscore
                elif c1 != c2:
                    c_scores[c1] += tscore
        return c_scores

    def condorcet_winner(self, curr_cands=None):
        """Returns the Condorcet winner in the profile restricted to ``curr_cands`` if one exists, otherwise return None.

        The **Condorcet winner** is the candidate that is majority preferred to every other candidate.
        """

        curr_cands = curr_cands if curr_cands is not None else self.candidates

        cw = None
        for c1 in curr_cands:
            if all([self.majority_prefers(c1, c2) for c2 in curr_cands if c1 != c2]):
                cw = c1
                break  # if a Condorcet winner exists, then it is unique
        return cw

    def weak_condorcet_winner(self, curr_cands=None):
        """Returns a list of the weak Condorcet winners in the profile restricted to ``curr_cands`` (which may be empty).

        A candidate :math:`c` is a  **weak Condorcet winner** if there is no other candidate that is majority preferred to :math:`c`.

        .. note:: While the Condorcet winner is unique if it exists, there may be multiple weak Condorcet winners.
        """

        curr_cands = curr_cands if curr_cands is not None else self.candidates

        weak_cw = list()
        for c1 in curr_cands:
            if not any(
                [self.majority_prefers(c2, c1) for c2 in curr_cands if c1 != c2]
            ):
                weak_cw.append(c1)
        return sorted(weak_cw) if len(weak_cw) > 0 else None

    def condorcet_loser(self, curr_cands=None):
        """Returns the Condorcet loser in the profile restricted to ``curr_cands`` if one exists, otherwise return None.

        A candidate :math:`c` is a  **Condorcet loser** if every other candidate  is majority preferred to :math:`c`.
        """

        curr_cands = curr_cands if curr_cands is not None else self.candidates

        cl = None
        for c1 in curr_cands:
            if all([self.majority_prefers(c2, c1) for c2 in curr_cands if c1 != c2]):
                cl = c1
                break  # if a Condorcet loser exists, then it is unique
        return cl

    def strict_maj_size(self):
        """Returns the strict majority of the number of voters."""

        # return the size of  strictly more than 50% of the voters

        return int(
            self.num_voters / 2 + 1
            if self.num_voters % 2 == 0
            else int(ceil(float(self.num_voters) / 2))
        )

    def margin_graph(self):
        """Returns the margin graph of the profile.  See :class:`.MarginGraph`."""

        return MarginGraph.from_profile(self)

    def support_graph(self):
        """Returns the margin graph of the profile.  See :class:`.SupportGraph`."""

        return SupportGraph.from_profile(self)

    def majority_graph(self):
        """Returns the majority graph of the profile.  See :class:`.MarginGraph`."""

        return MajorityGraph.from_profile(self)

    def is_uniquely_weighted(self):
        """Returns True if the profile is uniquely weighted.

        A profile is **uniquely weighted** when there are no 0 margins and all the margins between any two candidates are unique.
        """

        return MarginGraph.from_profile(self).is_uniquely_weighted()

    def remove_candidates(self, cands_to_ignore, overwrite_cmap=False):
        r"""Return a new profile with the candidates in ``cands_to_ignore`` removed.

        The remaining candidates receive consecutive IDs starting at zero.
        By default, each candidate keeps their original name, even when that
        name is a number. The original profile is unchanged.

        :param cands_to_ignore: The candidates to remove from the profile.
        :type cands_to_ignore: list[int]
        :param overwrite_cmap: If True, use the new candidate IDs as display
            names in the new profile. Defaults to False.
        :type overwrite_cmap: bool, optional
        :returns: A new profile and a dictionary mapping each candidate in the
            new profile to its original candidate ID.

        :Example:

        .. exec_code::

            from pref_voting.profiles import Profile

            prof = Profile([[2, 0, 1]])

            # Candidate 2 receives ID 1 and keeps the name "2".
            new_prof, original_ids = prof.remove_candidates([1])
            new_prof.display()

            # Use the new IDs as names instead.
            new_prof, original_ids = prof.remove_candidates([1], overwrite_cmap=True)
            new_prof.display()
        """

        # Remove the specified candidates from each ranking, preserving
        # the relative order and original IDs of the remaining candidates.
        updated_rankings = _find_updated_profile(
            self._rankings, np.array(cands_to_ignore), self.num_cands
        )

        # Each remaining candidate's position in this sorted list is its new ID.
        # For example, if [0, 2, 3] remain, their new IDs are [0, 1, 2].
        remaining = sorted(c for c in self.candidates if c not in cands_to_ignore)

        # Replace each candidate's original ID with its position in remaining.
        # For example, the ranking [3, 2, 0] becomes [2, 1, 0].
        new_rankings = np.searchsorted(remaining, updated_rankings)

        # Map the new candidate IDs back to the original candidate IDs.
        # In the example above, this gives {0: 0, 1: 2, 2: 3}.
        original_ids = dict(enumerate(remaining))

        if overwrite_cmap:
            # Profile generates names from the new IDs when cmap is None.
            new_cmap = None
        else:
            # Keep each candidate's original name under their new ID.
            new_cmap = {
                new_id: self.cmap[old_id] for new_id, old_id in original_ids.items()
            }

        new_profile = Profile(new_rankings, rcounts=self._rcounts, cmap=new_cmap)

        return new_profile, original_ids

    def apply_cand_permutation(self, perm):
        r"""Apply a permutation of the candidates to all rankings in the profile.
        :param perm: Dictionary mapping candidates to candidates, which must be a bijection
        :type perm: dict[int: int]
        :returns: A new Profile with rankings transformed according to the permutation
        :rtype: Profile
        :Example:
        .. code-block:: python
            prof = Profile([[2, 0, 1]], rcounts = [1])
            new_prof = prof.apply_cand_permutation({0:1, 1:2, 2:0})
            # new_prof has ranking [0, 1, 2]
        .. note:: The permutation must be a bijection over all candidates in the profile.
        """
        # Validate permutation is bijective and uses valid candidates
        assert all(c in self.candidates for c in perm.keys()), (
            "All keys must be valid candidates"
        )
        assert all(c in self.candidates for c in perm.values()), (
            "All values must be valid candidates"
        )
        assert (
            len(set(perm.keys())) == len(set(perm.values())) == len(self.candidates)
        ), "Permutation must be a bijection on the set all candidates"

        # Create new rankings by applying permutation
        new_rankings = [[perm[c] for c in ranking] for ranking in self._rankings]

        # Create new profile with transformed rankings
        return Profile(new_rankings, rcounts=self._rcounts, cmap=self.cmap)

    def anonymize(self):
        """
        Return a profile which is the anonymized version of this profile.
        """

        rankings = list()
        rcounts = list()
        for r in self.rankings:
            found_it = False
            for _ridx, _r in enumerate(rankings):
                if r == _r:
                    rcounts[_ridx] += 1
                    found_it = True
                    break
            if not found_it:
                rankings.append(r)
                rcounts.append(1)
        return Profile(rankings, rcounts=rcounts, cmap=self.cmap)

    def to_profile_with_ties(self):
        """Returns the profile as a ProfileWithTies"""
        from pref_voting.profiles_with_ties import ProfileWithTies

        ranks, rcounts = self.rankings_counts

        return ProfileWithTies(
            [{c: cidx for cidx, c in enumerate(list(r))} for r in ranks],
            rcounts=list(rcounts),
            candidates=self.candidates,
            cmap=self.cmap,
        )

    def randomly_truncate(self, truncation_prob_list=None, seed=None):
        """Given a truncation_prob_list that determines the probability that a ballot will be truncated at each position,
        return the randomly truncated profile.

        If truncation_prob_list is None, then the truncation probability distribution is uniform."""

        from pref_voting.profiles_with_ties import ProfileWithTies

        rng = np.random.default_rng(seed)

        if truncation_prob_list is None:
            truncation_prob_list = [1 / self.num_cands] * self.num_cands

        truncated_ballots = []
        for ranking, count in zip(*self.rankings_counts):
            for _ in range(count):
                random_number_of_cands_ranked = rng.choice(
                    np.arange(1, self.num_cands + 1), p=truncation_prob_list
                )
                truncated_ranking = ranking[:random_number_of_cands_ranked]
                new_ballot = {cand: pos for pos, cand in enumerate(truncated_ranking)}
                truncated_ballots.append(new_ballot)

        return ProfileWithTies(
            truncated_ballots,
            candidates=self.candidates,
            cmap=self.cmap,
        )

    def to_utility_profile(self, seed=None):
        """Returns the profile as a UtilityProfile using the function Utility.from_linear_profile to generate the utility function.
        So, it assigns a random utility that represents the ranking.
        """

        from pref_voting.mappings import Utility
        from pref_voting.utility_profiles import UtilityProfile

        return UtilityProfile(
            [
                Utility.from_linear_ranking(
                    r, seed=(seed + idx if seed is not None else None)
                )
                for idx, r in enumerate(self.rankings)
            ]
        )

    def replace_rankings(
        self,
        old_ranking,
        new_ranking,
        num,
        use_extended_strict_preference_for_comparison=False,
    ):
        """

        Create a new profile by replacing num ballots matching old_ranking with new_ranking.

        If num is greater than the number of ballots matching old_ranking, then all ballots matching old_ranking are replaced with new_ranking.

        """

        ranking_types, ranking_counts = self.rankings_counts

        same_ranking = lambda r1, r2: list(r1) == list(r2)

        new_ranking_types = []
        new_ranking_counts = []

        current_num = 0
        for r, c in zip(ranking_types, ranking_counts):
            if current_num < num and same_ranking(r, old_ranking):
                if c > num - current_num:
                    new_ranking_types.append(new_ranking)
                    new_ranking_counts.append(num - current_num)
                    new_ranking_types.append(old_ranking)
                    new_ranking_counts.append(c - (num - current_num))
                    current_num = num
                elif c == num - current_num and same_ranking(r, old_ranking):
                    new_ranking_types.append(new_ranking)
                    new_ranking_counts.append(num - current_num)
                    current_num = num
                elif c < num - current_num:
                    new_ranking_types.append(new_ranking)
                    new_ranking_counts.append(c)
                    current_num += c
            else:
                new_ranking_types.append(r)
                new_ranking_counts.append(c)

        new_prof = Profile(new_ranking_types, new_ranking_counts, cmap=self.cmap)

        assert self.num_voters == new_prof.num_voters, (
            "Problem: the number of voters is not the same in the new profile!"
        )

        return new_prof

    def to_latex(self, cmap=None, curr_cands=None):
        """Returns a string describing the profile (restricted to ``curr_cands``) as a LaTeX table (use the provided ``cmap`` or the ``cmap`` associated with the profile).

        :Example:

        .. exec_code::

            from pref_voting.profiles import Profile
            prof = Profile([[0,1,2], [1,2,0], [2,0,1]], [2, 3, 1])
            print(prof.to_latex())
            print()
            print(prof.to_latex(cmap={0:"a", 1:"b", 2:"c"}))
        """

        cmap = cmap if cmap is not None else self.cmap
        rankings = (
            self._rankings
            if curr_cands is None
            else _find_updated_profile(
                self._rankings,
                np.array([c for c in self.candidates if c not in curr_cands]),
                len(self.candidates),
            )
        )

        cs = "c" * len(self._rcounts)

        latex_str = "\\begin{tabular}{" + str(cs) + "}\n"
        latex_str += " & ".join([f"${rc}$" for rc in self._rcounts]) + "\\\\\\hline \n"
        latex_str += "\\\\ \n".join(
            [" & ".join([f"${cmap[c]}$" for c in cs]) for cs in rankings.transpose()]
        )
        latex_str += "\n\\end{tabular}"

        return latex_str

    def display_margin_matrix(self):
        """Display the margin matrix using tabulate."""

        print(tabulate(self.margin_matrix, tablefmt="grid"))

    def display_margin_graph(self, cmap=None, curr_cands=None):
        """
        Display the margin graph of the profile (restricted to ``curr_cands``) using the ``cmap``.  See :class:`.MarginGraph`.
        """

        cmap = cmap if cmap is not None else self.cmap
        MarginGraph.from_profile(self, cmap=cmap).display(curr_cands=curr_cands)

    def display_margin_graph_with_defeat(
        self, defeat, curr_cands=None, show_undefeated=True, cmap=None
    ):
        """
        Display the margin graph of the profile (restricted to ``curr_cands``) with the defeat edges highlighted using the ``cmap``.  See :class:`.MarginGraph`.
        """

        MarginGraph.from_profile(self).display_with_defeat(
            defeat, curr_cands=curr_cands, show_undefeated=show_undefeated, cmap=cmap
        )

    def description(self):
        """
        Returns a string describing the profile.
        """
        rs, cs = self.rankings_counts
        return f"Profile({[list([int(c) for c in r]) for r in rs]}, rcounts={[int(c) for c in cs]}, cmap={self.cmap})"

    def display(
        self, cmap=None, style="pretty", curr_cands=None, order_by_counts=False
    ):
        """Display a profile (restricted to ``curr_cands``) as an ascii table (using tabulate).

        :param cmap: the candidate map to use (overrides the cmap associated with this profile)
        :type cmap: dict[int,str], optional
        :param style: the candidate map to use (overrides the cmap associated with this profile)
        :type style: str ---  "pretty" or "fancy_grid" (or any other style option for tabulate)
        :param curr_cands: list of candidates
        :type curr_cands: list[int], optional
        :rtype: None

        :Example:

        .. exec_code::

            from pref_voting.profiles import Profile
            prof = Profile([[0,1,2], [1,2,0], [2,0,1]], [2, 3, 1])
            prof.display()
            prof.display(cmap={0:"a", 1:"b", 2:"c"})

        """
        cmap = cmap if cmap is not None else self.cmap

        rankings = (
            self._rankings
            if curr_cands is None
            else _find_updated_profile(
                self._rankings,
                np.array([c for c in self.candidates if c not in curr_cands]),
                len(self.candidates),
            )
        )

        if order_by_counts:
            rankings, rcounts = zip(
                *sorted(zip(rankings, self._rcounts), key=lambda x: x[1], reverse=True)
            )
            rankings = np.array(rankings)
        else:
            rcounts = self._rcounts

        print(
            tabulate(
                [[cmap[c] for c in cs] for cs in rankings.transpose()],
                rcounts,
                tablefmt=style,
            )
        )

    def to_preflib_instance(self):
        """
        Returns an instance of the ``OrdinalInstance`` class from the ``preflibtools`` package. See ``pref_voting.io.writers.to_preflib_instance``.

        """
        from pref_voting.io.writers import to_preflib_instance

        return to_preflib_instance(self)

    def to_votekit(self):
        """
        Returns a VoteKit ``PreferenceProfile`` of ranked ballots (requires the optional dependency votekit).  See ``pref_voting.interfaces.votekit_interface.to_votekit_profile``.

        """
        from pref_voting.interfaces.votekit_interface import to_votekit_profile

        return to_votekit_profile(self)

    @classmethod
    def from_preflib(cls, instance_or_preflib_file, include_cmap=False):
        """
        Convert an preflib OrdinalInstance or file to a Profile.   See ``pref_voting.io.readers.from_preflib``.

        """
        from pref_voting.io.readers import preflib_to_profile

        return preflib_to_profile(
            instance_or_preflib_file, include_cmap=include_cmap, as_linear_profile=True
        )

    def write(self, filename, file_format="preflib", csv_format="candidate_columns"):
        """
        Write a profile to a file.   See ``pref_voting.io.writers.write``.
        """
        from pref_voting.io.writers import write

        return write(self, filename, file_format=file_format, csv_format=csv_format)

    @classmethod
    def read(
        cls,
        filename,
        file_format="preflib",
        csv_format="candidate_columns",
        items_to_skip=None,
    ):
        """
        Read a profile from a file.  See ``pref_voting.io.readers.read``.

        """
        from pref_voting.io.readers import read

        return read(
            filename,
            file_format=file_format,
            csv_format=csv_format,
            as_linear_profile=True,
            items_to_skip=items_to_skip,
        )

    def __add__(self, other_prof):
        """
        Returns the sum of two profiles.  The sum of two profiles is the profile that contains all the rankings from the first in addition to all the rankings from the second profile.

        It is required that the two profiles have the same candidates.

        Note: the cmaps of the profiles are ignored.
        """

        assert self.candidates == other_prof.candidates, (
            "The two profiles must have the same candidates"
        )

        return Profile(
            np.concatenate([self._rankings, other_prof._rankings]),
            rcounts=np.concatenate([self._rcounts, other_prof._rcounts]),
        )

    def __eq__(self, other_prof):
        """
        Returns true if two profiles are equal.  Two profiles are equal if they have the same rankings.  Note that we ignore the cmaps.
        """

        return sorted(self.rankings) == sorted(other_prof.rankings)

    def __str__(self):
        """print the profile as a table using tabulate."""

        return tabulate(
            [[self.cmap[c] for c in cs] for cs in self._rankings.transpose()],
            self._rcounts,
            tablefmt="pretty",
        )

    def __getstate__(self):
        """Return the state of the object for pickling."""
        state = self.__dict__.copy()
        # Remove derived attributes that can be recomputed
        del state["_ranks"]
        del state["_tally"]
        del state["_rank_counts"]
        del state["cand_to_cindex"]
        del state["cindex_to_cand"]
        return state

    def __setstate__(self, state):
        """Restore the state of the object from pickling."""
        self.__dict__.update(state)
        self._compute_ranks_and_tallies()
        self.cand_to_cindex = lambda c: c
        self.cindex_to_cand = lambda i: i
