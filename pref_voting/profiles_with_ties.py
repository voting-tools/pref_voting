"""
File: profiles_with_ties.py
Author: Wes Holliday (wesholliday@berkeley.edu) and Eric Pacuit (epacuit@umd.edu)
Date: January 5, 2022

A class that represents profiles of (truncated) strict weak orders.
"""

import copy
from math import ceil

import numpy as np
from tabulate import tabulate

from pref_voting.profiles import Profile
from pref_voting.rankings import Ranking
from pref_voting.scoring_methods import symmetric_borda_scores
from pref_voting.weighted_majority_graphs import (
    MajorityGraph,
    MarginGraph,
    SupportGraph,
)


def _num_rank_profile_with_ties(rankings, rcounts, cand, level):
    """
    Counts the number of voters that rank candidate `cand` at rank `level` (1-based)
    in a ProfileWithTies object.

    Args:
        rankings: list of Ranking objects
        rcounts: list of counts for each ranking
        cand: candidate
        level: rank to check (1-based)

    Returns:
        Total number of voters ranking candidate `cand` at rank `level`
    """
    total = 0
    for ranking, count in zip(rankings, rcounts):
        if (
            cand in ranking.rmap and ranking.rmap[cand] == level - 1
        ):  # Convert 1-based rank to 0-based
            total += count
    return total


def same_ranking_extended_strict_pref(ranking1, ranking2, candidates):
    # check if ranking1 and ranking2 have the same ranking of candidates
    for c1 in candidates:
        for c2 in candidates:
            if (
                not ranking1.extended_strict_pref(c1, c2)
                and ranking2.extended_strict_pref(c1, c2)
            ) or (
                not ranking2.extended_strict_pref(c1, c2)
                and ranking1.extended_strict_pref(c1, c2)
            ):
                return False
    return True


class ProfileWithTies(object):
    """An anonymous profile of (possibly truncated) strict weak orders on :math:`n` candidates.

    Each voter may rank any subset of the candidates and may rank two or more
    candidates at the same rank.

    By default, the profile uses strict preference. A voter strictly prefers
    candidate A to candidate B if the voter ranks both candidates and ranks
    A above B.

    Calling :meth:`use_extended_strict_preference` changes the profile to use
    extended strict preference, under which a voter also strictly prefers
    every ranked candidate to every unranked candidate. Calling
    :meth:`use_strict_preference` restores the default.

    :param rankings: List of rankings in the profile. Each ranking is either
        a :class:`Ranking` object or a dictionary mapping candidates to their
        ranks. Smaller numbers represent higher ranks. Candidates assigned
        the same rank are tied.
    :type rankings: list[Ranking | dict[int | str, int]]
    :param rcounts: List specifying the number of voters who submitted each
        ranking in ``rankings``. Must have the same length as ``rankings``.
        If not provided, each ranking is assumed to have been submitted by
        one voter.
    :type rcounts: list[int], optional
    :param candidates: List of candidates in the profile. This list may
        include candidates who are not ranked by any voter. If not provided,
        the candidates are those ranked by at least one voter.
    :type candidates: list[int] or list[str], optional
    :param cmap: Dictionary mapping candidates to their display names.
        If not provided, each candidate is mapped to its string representation.
    :type cmap: dict[int | str, str], optional

    :Example:

    The following code creates a profile with three candidates and six voters.

    * Two voters rank 0 first, 1 second, and 2 third.
    * Three voters rank 1 and 2 jointly first and 0 second.
    * One voter ranks 2 first and 0 second, leaving 1 unranked.

    .. code-block:: python

        prof = ProfileWithTies(
            [
                {0: 1, 1: 2, 2: 3},
                {1: 1, 2: 1, 0: 2},
                {2: 1, 0: 2}
            ],
            rcounts=[2, 3, 1]
        )

    Under strict preference, no voter strictly prefers 2 to 1. Under
    extended strict preference, the voter who submits the third ranking
    strictly prefers 2 to 1 because 2 is ranked and 1 is unranked.

    .. code-block:: python

        prof.support(2, 1)  # 0

        prof.use_extended_strict_preference()
        prof.support(2, 1)  # 1

        prof.use_strict_preference()
        prof.support(2, 1)  # 0
    """

    def __init__(self, rankings, rcounts=None, candidates=None, cmap=None):
        """Store the rankings and voter counts.

        Each entry in rcounts gives the number of voters with that ranking.
        If candidates is supplied, it fixes the candidate set for the profile.
        Otherwise the profile includes every candidate ranked by at least one voter.
        """

        if rcounts is not None and len(rankings) != len(rcounts):
            raise ValueError("rankings and rcounts must have the same length.")

        if candidates is None:
            candidates = set()
            for r in rankings:
                candidates.update(r.keys() if isinstance(r, dict) else r.cands)

        self.candidates = sorted(candidates)
        """The candidates in the profile."""

        self.num_cands = len(self.candidates)
        """The number of candidates in the profile."""

        self.cmap = cmap if cmap is not None else {c: str(c) for c in self.candidates}
        """The candidate map is a dictionary associating a candidate with the name used when displaying a candidate."""

        self._rankings = [
            Ranking(r if isinstance(r, dict) else r.rmap, cmap=self.cmap)
            for r in rankings
        ]
        """The list of rankings in the Profile (each ranking is a :class:`Ranking` object).
        """

        self.ranks = list(range(1, self.num_cands + 1))
        """The ranks that are possible in the profile. """

        self.cindices = list(range(self.num_cands))
        self._cand_to_cindex = {c: i for i, c in enumerate(self.candidates)}
        self.cand_to_cindex = lambda c: self._cand_to_cindex[c]
        self._cindex_to_cand = {i: c for i, c in enumerate(self.candidates)}
        self.cindex_to_cand = lambda i: self._cindex_to_cand[i]
        """Maps candidates to their index in the list of candidates and vice versa. """

        self.rcounts = [1] * len(rankings) if rcounts is None else list(rcounts)

        self.num_voters = np.sum(self.rcounts)
        """The number of voters in the profile. """

        # Use strict preference by default.  Note that the supports are stored
        # in self._supports so that we do not have to recompute every time we call
        # self.support(a, b) or self.margin(a, b)

        # Also sets a flag: self.using_extended_strict_preference to False.
        # This indicates whether the profile is using extended strict preferences when calculating supports, margins, etc.
        self.use_strict_preference()

    def use_strict_preference(self):
        """Recompute pairwise support using strict preferences (the default).

        A voter counts toward support(c1, c2) if the voter ranks both
        candidates and ranks c1 above c2. Ties contribute nothing.
        """

        # Start the support count for each ordered pair at zero.
        pairwise_support_counts = {
            c: dict.fromkeys(self.candidates, 0) for c in self.candidates
        }
        candidates = set(self.candidates)

        for r, count in zip(self._rankings, self.rcounts):
            # Only candidates ranked on this ballot can be below a ranked candidate.
            lower_ranked = []

            # Start with the lowest rank and work up to the highest.
            for group in reversed(r.to_indiff_list()):
                ranked = candidates.intersection(group)
                for c1 in ranked:
                    row = pairwise_support_counts[c1]
                    for c2 in lower_ranked:
                        row[c2] += count

                # Add the whole group only after counting its comparisons.
                # This way, tied candidates never count against one another.
                lower_ranked.extend(ranked)

        self._supports = pairwise_support_counts
        self._margin_cache = None  # The margins depend on the new support counts.
        self.using_extended_strict_preference = False

    def use_extended_strict_preference(self):
        """Recompute pairwise support using extended strict preferences.

        A voter counts toward support(c1, c2) if the voter ranks c1 above c2
        or ranks c1 and does not rank c2. Ties contribute nothing.
        """
        # Start the support count for each ordered pair at zero.
        pairwise_support_counts = {
            c: dict.fromkeys(self.candidates, 0) for c in self.candidates
        }
        candidates = set(self.candidates)

        for r, count in zip(self._rankings, self.rcounts):
            # Every ranked candidate is above all unranked candidates.
            lower_ranked = list(candidates.difference(r.rmap))

            # Start with the lowest rank and work up to the highest.
            for group in reversed(r.to_indiff_list()):
                ranked = candidates.intersection(group)
                for c1 in ranked:
                    row = pairwise_support_counts[c1]
                    for c2 in lower_ranked:
                        row[c2] += count

                # Add the whole group only after counting its comparisons.
                # This way, tied candidates never count against one another.
                lower_ranked.extend(ranked)

        self._supports = pairwise_support_counts
        self._margin_cache = None  # The margins depend on the new support counts.
        self.using_extended_strict_preference = True

    @property
    def rankings(self):
        """
        Return a list of all individual rankings in the profile.
        """

        return [
            r
            for ridx, r in enumerate(self._rankings)
            for _ in range(self.rcounts[ridx])
        ]

    @property
    def rankings_as_indifference_list(self):
        """
        Return a list of all individual rankings as indifference lists in the profile.
        """

        return [
            r.to_indiff_list()
            for ridx, r in enumerate(self._rankings)
            for _ in range(self.rcounts[ridx])
        ]

    @property
    def ranking_types(self):
        """
        Return a list of the types of rankings in the profile.
        """

        unique_rankings = []
        for r in self._rankings:
            if r not in unique_rankings:
                unique_rankings.append(r)
        return unique_rankings

    @property
    def rankings_counts(self):
        """
        Returns the rankings and the counts of each ranking.
        """

        return self._rankings, self.rcounts

    @property
    def rankings_as_dicts_counts(self):
        """
        Returns the rankings represented as dictionaries and the counts of each ranking.
        """

        return [r.rmap for r in self._rankings], self.rcounts

    def support(self, c1, c2):
        """
        Returns the support of candidate ``c1`` over candidate ``c2``, where the support is the number of voters that rank ``c1`` strictly above ``c2``.
        """

        return self._supports[c1][c2]

    def margin(self, c1, c2):
        """
        Returns the margin of candidate ``c1`` over candidate ``c2``, where the margin is the number of voters that rank ``c1`` strictly above ``c2`` minus the number of voters that rank ``c2`` strictly above ``c1``.
        """

        return self._supports[c1][c2] - self._supports[c2][c1]

    @property
    def margin_matrix(self):
        """Return a copy of the margin matrix in the order of self.candidates.

        Entry [i, j] is the margin of self.candidates[i] over self.candidates[j].
        """

        # Compute the full matrix only when it is first requested.
        if self._margin_cache is None:
            # Each support dictionary was initialized using
            # dict.fromkeys(self.candidates, 0).
            #
            # Python dictionaries preserve insertion order, and updating
            # existing support counts does not change that order.
            # Consequently, values() returns the support counts in the
            # same order as self.candidates.
            supports = np.array(
                [list(self._supports[c].values()) for c in self.candidates]
            )

            if np.issubdtype(supports.dtype, np.signedinteger):
                # Entry [i, j] is support(i, j) minus support(j, i).
                self._margin_cache = supports - supports.T
            else:
                # NumPy may convert very large counts to floats. Subtract the
                # original counts first so a one-vote lead is still visible.
                self._margin_cache = np.array(
                    [
                        [self.margin(c1, c2) for c2 in self.candidates]
                        for c1 in self.candidates
                    ]
                )

        # A caller may change the returned array without changing the profile.
        return self._margin_cache.copy()

    def is_tied(self, c1, c2):
        """Returns True if ``c1`` and ``c2`` are tied (i.e., the margin of ``c1`` over ``c2`` is 0)."""

        return self.margin(c1, c2) == 0

    def dominators(self, cand, curr_cands=None):
        """
        Returns the list of candidates that are majority preferred to ``cand`` in the profile restricted to the candidates in ``curr_cands``.
        """
        candidates = self.candidates if curr_cands is None else curr_cands

        return [c for c in candidates if self.majority_prefers(c, cand)]

    def dominates(self, cand, curr_cands=None):
        """
        Returns the list of candidates that ``cand`` is majority preferred to in the majority graph restricted to ``curr_cands``.
        """
        candidates = self.candidates if curr_cands is None else curr_cands

        return [c for c in candidates if self.majority_prefers(cand, c)]

    def ratio(self, c1, c2):
        """
        Returns the ratio of the support of ``c1`` over ``c2`` to the support ``c2`` over ``c1``.
        """

        if self.support(c1, c2) > 0 and self.support(c2, c1) > 0:
            return self.support(c1, c2) / self.support(c2, c1)
        elif self.support(c1, c2) > 0 and self.support(c2, c1) == 0:
            return float(self.num_voters + self.support(c1, c2))
        elif self.support(c1, c2) == 0 and self.support(c2, c1) > 0:
            return 1 / (self.num_voters + self.support(c2, c1))
        elif self.support(c1, c2) == 0 and self.support(c2, c1) == 0:
            return 1

    def majority_prefers(self, c1, c2):
        """Returns True if ``c1`` is majority preferred to ``c2``."""

        return self.margin(c1, c2) > 0

    def _get_margin_matrix(self, candidates):
        """Return the margin matrix with rows and columns in the order of candidates."""

        # For all candidates in the profile's order, self.margin_matrix
        # checks self._margin_cache for us. It computes and saves the full
        # matrix only if needed and always returns a copy.
        if candidates == self.candidates:
            return self.margin_matrix

        # For a subset or a different order, check the cache directly.
        # Using self.margin_matrix here would copy the entire matrix
        # and would compute it first if it were not already cached.
        if candidates and self._margin_cache is not None:
            indices = [self.cand_to_cindex(c) for c in candidates]
            # Indexing with np.ix_ copies only the requested entries, so
            # changing the returned submatrix cannot affect the cache.
            submatrix = self._margin_cache[np.ix_(indices, indices)]
            return submatrix

        # Compute only the requested margins without filling the cache.
        # For 5 of 100 candidates, this takes 25 margin calls instead of 10,000.
        return np.array(
            [[self.margin(c1, c2) for c2 in candidates] for c1 in candidates]
        )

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

    def condorcet_winner(self, curr_cands=None):
        """Returns the Condorcet winner in the profile restricted to ``curr_cands`` if one exists, otherwise return None.

        The **Condorcet winner** is the candidate that is majority preferred to every other candidate.
        """
        curr_cands = curr_cands if curr_cands is not None else self.candidates

        cw = None
        for c in curr_cands:
            if all([self.majority_prefers(c, c1) for c1 in curr_cands if c1 != c]):
                cw = c
                break
        return cw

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

    def copeland_scores(self, curr_cands=None, scores=(1, 0, -1)):
        """Return the Copeland score of each candidate in ``curr_cands``.

        Each candidate earns ``scores[0]`` points per win, ``scores[1]`` per tie,
        and ``scores[2]`` per loss against the other candidates. A zero margin
        counts as a tie, including when no voter compared the two candidates.
        A candidate never earns points for a comparison with itself.

        :param curr_cands: Candidates to include. By default, include all candidates.
        :type curr_cands: list[int] or list[str], optional
        :param scores: Points for a win, a tie, and a loss, respectively.
            The default ``(1, 0, -1)`` gives wins minus losses.
            Use ``(1, 0.5, 0)`` to give half a point for each tie.
        :type scores: tuple[float, float, float], optional
        :returns: A dictionary mapping each included candidate to its score.
        """

        wscore, tscore, lscore = scores
        candidates = self.candidates if curr_cands is None else curr_cands
        if len(candidates) == 0:
            return {}

        margins, _ = self.strength_matrix(curr_cands=curr_cands)

        # Start with the points for a tie, then assign wins and losses.
        points = np.full(margins.shape, tscore, dtype=float)
        points[margins > 0] = wscore
        points[margins < 0] = lscore

        # A candidate earns no points against itself.
        same_candidate = np.equal.outer(candidates, candidates)
        points[same_candidate] = 0.0

        # Each row contains the points earned by one candidate.
        totals = {c: 0.0 for c in candidates}
        for c, row in zip(candidates, points):
            # Continue from the previous total if c appears twice in curr_cands.
            row[0] += totals[c]

            # Add the points from left to right and keep the final total.
            totals[c] = float(row.cumsum()[-1])

        return totals

    def strict_maj_size(self):
        """Returns the strict majority of the number of voters."""

        return int(
            self.num_voters / 2 + 1
            if self.num_voters % 2 == 0
            else int(ceil(float(self.num_voters) / 2))
        )

    def plurality_scores(self, curr_cands=None):
        """
        Return the Plurality Scores of the candidates, assuming that each voter ranks a single candidate in first place.

        Parameters:
        - curr_cands: List of current candidates to consider. If None, use all candidates.

        Returns:
        - Dictionary with candidates as keys and their plurality scores as values.

        Raises:
        - ValueError: If any voter ranks multiple candidates in first place.
        """

        if curr_cands is None:
            curr_cands = self.candidates

        # Check if any voter ranks multiple candidates in first place
        if any(len(r.first(cs=curr_cands)) > 1 for r in self._rankings):
            raise ValueError(
                "Cannot find the plurality scores unless all voters rank a unique candidate in first place."
            )

        rankings, rcounts = self.rankings_counts

        plurality_scores = {cand: 0 for cand in curr_cands}

        for ranking, count in zip(rankings, rcounts):
            first_place_candidates = ranking.first(cs=curr_cands)
            if len(first_place_candidates) == 1:
                cand = first_place_candidates[0]
                plurality_scores[cand] += count

        return plurality_scores

    def plurality_scores_ignoring_overvotes(self, curr_cands=None):
        """
        Return the Plurality scores ignoring empty rankings and overvotes.
        """

        curr_cands = curr_cands if curr_cands is not None else self.candidates

        rankings, rcounts = self.rankings_counts

        return {
            cand: sum(
                [
                    c
                    for r, c in zip(rankings, rcounts)
                    if len(r.cands) > 0 and [cand] == r.first(cs=curr_cands)
                ]
            )
            for cand in curr_cands
        }

    def borda_scores(self, curr_cands=None, borda_score_fnc=symmetric_borda_scores):

        curr_cands = self.candidates if curr_cands is None else curr_cands
        restricted_prof = self.remove_candidates(
            [c for c in self.candidates if c not in curr_cands]
        )
        return borda_score_fnc(restricted_prof)

    def tops_scores(self, curr_cands=None, score_type="approval"):
        """
        Return the tops scores of the candidates.

        Parameters:
        - curr_cands: List of current candidates to consider. If None, use all candidates.
        - score_type: Type of tops score to compute. Options are 'approval' or 'split'.

        Returns:
        - Dictionary with candidates as keys and their tops scores as values.
        """

        if curr_cands is None:
            curr_cands = self.candidates

        rankings, rcounts = self.rankings_counts

        if score_type not in {"approval", "split"}:
            raise ValueError("Invalid score_type specified. Use 'approval' or 'split'.")

        tops_scores = {cand: 0 for cand in curr_cands}

        for ranking, count in zip(rankings, rcounts):
            # Find the top-ranked candidates among those still eligible.
            first = ranking.first(cs=curr_cands)
            if not first:
                continue

            # Approval gives full credit to each tied candidate. Split divides it.
            points = count if score_type == "approval" else count / len(first)
            for cand in first:
                tops_scores[cand] += points

        return tops_scores

    def remove_empty_rankings(self):
        """
        Remove the empty rankings from the profile.
        """
        new_rankings = list()
        new_rcounts = list()

        for r, c in zip(*(self.rankings_counts)):
            if len(r.cands) != 0:
                new_rankings.append(r)
                new_rcounts.append(c)

        self._rankings = new_rankings
        self.rcounts = new_rcounts

        # update the number of voters
        self.num_voters = np.sum(self.rcounts)

        if self.using_extended_strict_preference:
            self.use_extended_strict_preference()
        else:
            self.use_strict_preference()

    def truncate_overvotes(self):
        """Return a new profile in which all rankings with overvotes are truncated."""

        new_profile = copy.deepcopy(self)
        rankings, rcounts = new_profile.rankings_counts

        report = []
        for r, c in zip(rankings, rcounts):
            old_ranking = copy.deepcopy(r)
            if r.has_overvote():
                r.truncate_overvote()
                report.append((old_ranking, r, c))

        if self.using_extended_strict_preference:
            new_profile.use_extended_strict_preference()
        else:
            new_profile.use_strict_preference()

        return new_profile, report

    def add_unranked_candidates(self):
        """Return a profile with unranked candidates tied at the bottom of each ranking.

        Each ranking keeps its voter count. If two rankings become identical,
        their voter counts are added together.
        """
        cands = self.candidates
        ranks = list()
        rcounts = list()

        for r, count in zip(self._rankings, self.rcounts):
            min_rank = max(r.ranks) if len(r.ranks) > 0 else 1
            new_r = {c: r for c, r in r.rmap.items()}
            for c in cands:
                if c not in new_r.keys():
                    new_r[c] = min_rank + 1
            new_ranking = Ranking(new_r)

            found_it = False
            for _ridx, _r in enumerate(ranks):
                if new_ranking == _r:
                    rcounts[_ridx] += count
                    found_it = True
            if not found_it:
                ranks.append(new_ranking)
                rcounts.append(count)

        return ProfileWithTies(
            [r.rmap for r in ranks],
            rcounts=rcounts,
            candidates=self.candidates,
            cmap=self.cmap,
        )

    @property
    def is_truncated_linear(self):
        """
        Return True if the profile only contains (truncated) linear orders.
        """
        return all(
            [
                r.is_truncated_linear(len(self.candidates))
                or r.is_linear(len(self.candidates))
                for r in self._rankings
            ]
        )

    def to_linear_profile(self):
        """Return a linear profile from the profile with ties. If the profile is not a linear profile, then return None.

        Note that the candidates in a Profile must be integers, so the candidates in the linear profile will be the indices of the candidates in the original profile.

        """
        rankings, rcounts = self.rankings_counts
        _new_rankings = [r.to_linear() for r in rankings]
        cand_to_cindx = {c: i for i, c in enumerate(sorted(self.candidates))}
        new_cmap = {cand_to_cindx[c]: self.cmap[c] for c in sorted(self.candidates)}
        if any([r is None or len(r) != len(self.candidates) for r in _new_rankings]):
            print("Error: Cannot convert to linear profile.")
            return None
        new_rankings = [tuple([cand_to_cindx[c] for c in r]) for r in _new_rankings]
        return Profile(new_rankings, rcounts=rcounts, cmap=new_cmap)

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
        using_extended_strict_pref = self.using_extended_strict_preference

        ranking_types, ranking_counts = self.rankings_counts

        if not isinstance(old_ranking, Ranking) or not isinstance(new_ranking, Ranking):
            raise ValueError("rankings must be of type Ranking")

        if use_extended_strict_preference_for_comparison:
            same_ranking = lambda r1, r2: same_ranking_extended_strict_pref(
                r1, r2, self.candidates
            )
        else:
            same_ranking = lambda r1, r2: r1 == r2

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

        new_prof = ProfileWithTies(
            new_ranking_types, new_ranking_counts, self.candidates, cmap=self.cmap
        )

        if using_extended_strict_pref:
            new_prof.use_extended_strict_preference()

        assert self.num_voters == new_prof.num_voters, (
            "Problem: the number of voters is not the same in the new profile!"
        )

        return new_prof

    def num_bullet_votes(self):
        """
        Return the number of bullet votes in the profile.
        """

        return sum([c for r, c in zip(*self.rankings_counts) if r.is_bullet_vote()])

    def num_empty_rankings(self):
        """
        Return the number of empty rankings in the profile.
        """

        return sum([c for r, c in zip(*self.rankings_counts) if r.is_empty()])

    def num_linear_orders(self):
        """
        Return the number of linear orders in the profile.
        """

        return sum(
            [
                c
                for r, c in zip(*self.rankings_counts)
                if r.is_linear(len(self.candidates))
            ]
        )

    def num_truncated_linear_orders(self):
        """
        Return the number of truncated linear orders in the profile.
        """

        return sum(
            [
                c
                for r, c in zip(*self.rankings_counts)
                if r.is_truncated_linear(len(self.candidates))
            ]
        )

    def num_rankings_with_ties(self):
        """
        Return the number of rankings with ties in the profile.
        """

        return sum([c for r, c in zip(*self.rankings_counts) if r.has_tie()])

    def num_ranked_all_candidates(self):
        """
        Return the number of rankings that rank all candidates in the profile.
        """

        return sum(
            [
                c
                for r, c in zip(*self.rankings_counts)
                if all([r.is_ranked(cand) for cand in self.candidates])
            ]
        )

    def num_ranking_each_candidate(self):
        """Return a dictionary mapping each candidate to the number of voters that rank the candidate."""

        return {
            cand: sum([c for r, c in zip(*self.rankings_counts) if r.is_ranked(cand)])
            for cand in self.candidates
        }

    def margin_graph(self):
        """Returns the margin graph of the profile.  See :class:`.MarginGraph`.

        :Example:

        .. exec_code:: python

                from pref_voting.profiles_with_ties import ProfileWithTies
                prof = ProfileWithTies([{0: 1, 1: 2, 2: 3}, {1:1, 2:1, 0:2}, {2:1, 0:2}], [2, 3, 1])

                mg = prof.margin_graph()
                print(mg.edges)
                print(mg.margin_matrix)
        """

        return MarginGraph.from_profile(self)

    def support_graph(self):
        """Returns the support graph of the profile.  See :class:`.SupportGraph`.

        :Example:

        .. exec_code:: python

                from pref_voting.profiles_with_ties import ProfileWithTies
                prof = ProfileWithTies([{0: 1, 1: 2, 2: 3}, {1:1, 2:1, 0:2}, {2:1, 0:2}], [2, 3, 1])

                sg = prof.support_graph()
                print(sg.edges)
                print(sg.s_matrix)

        """

        return SupportGraph.from_profile(self)

    def majority_graph(self):
        """Returns the majority graph of the profile.  See :class:`.MarginGraph`.

        :Example:

        .. exec_code:: python

                from pref_voting.profiles_with_ties import ProfileWithTies
                prof = ProfileWithTies([{0: 1, 1: 2, 2: 3}, {1:1, 2:1, 0:2}, {2:1, 0:2}], [2, 3, 1])

                mg = prof.majority_graph()
                print(mg.edges)

        """

        return MajorityGraph.from_profile(self)

    def cycles(self):
        """Return a list of the cycles in the profile."""

        return self.margin_graph().cycles()

    def is_uniquely_weighted(self):
        """Returns True if the profile is uniquely weighted.

        A profile is **uniquely weighted** when there are no 0 margins and all the margins between any two candidates are unique.
        """

        return MarginGraph.from_profile(self).is_uniquely_weighted()

    def remove_candidates(self, cands_to_ignore):
        """Remove all candidates from ``cands_to_ignore`` from the profile.

        :param cands_to_ignore: list of candidates to remove from the profile
        :type cands_to_ignore: list[int]
        :returns: a profile with candidates from ``cands_to_ignore`` removed.

        :Example:

        .. exec_code::

            from pref_voting.profiles_with_ties import ProfileWithTies
            prof = ProfileWithTies([{0: 1, 1: 2, 2: 3}, {1:1, 2:1, 0:2}, {2:1, 0:2}], [2, 3, 1])
            prof.display()
            new_prof = prof.remove_candidates([1])
            new_prof.display()
            print(new_prof.ranks)
        """

        updated_rankings = [
            {c: r for c, r in rank.rmap.items() if c not in cands_to_ignore}
            for rank in self._rankings
        ]
        new_candidates = [c for c in self.candidates if c not in cands_to_ignore]
        restricted_prof = ProfileWithTies(
            updated_rankings,
            rcounts=self.rcounts,
            candidates=new_candidates,
            cmap=self.cmap,
        )

        if self.using_extended_strict_preference:
            restricted_prof.use_extended_strict_preference()

        return restricted_prof

    def report(self):
        """
        Display a report of the types of rankings in the profile.
        """
        num_ties = 0
        num_empty_rankings = 0
        num_with_skipped_ranks = 0
        num_trucated_linear_orders = 0
        num_linear_orders = 0

        rankings, rcounts = self.rankings_counts

        for r, c in zip(rankings, rcounts):
            if r.has_tie():
                num_ties += c
            if r.is_empty():
                num_empty_rankings += c
            elif r.is_linear(len(self.candidates)):
                num_linear_orders += c
            elif r.is_truncated_linear(len(self.candidates)):
                num_trucated_linear_orders += c

            if r.has_skipped_rank():
                num_with_skipped_ranks += c
        print(f"""There are {len(self.candidates)} candidates and {str(sum(rcounts))} {"ranking: " if sum(rcounts) == 1 else "rankings: "}
        The number of empty rankings: {num_empty_rankings}
        The number of rankings with ties: {num_ties}
        The number of linear orders: {num_linear_orders}
        The number of truncated linear orders: {num_trucated_linear_orders}

The number of rankings with skipped ranks: {num_with_skipped_ranks}

        """)

    def display_rankings(self):
        """
        Display a list of the rankings in the profile.
        """
        rankings, rcounts = self.rankings_counts

        rs = dict()
        for r, c in zip(rankings, rcounts):
            if str(r) in rs.keys():
                rs[str(r)] += c
            else:
                rs[str(r)] = c

        for r, c in rs.items():
            print(f"{r}: {c}")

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

        prof = ProfileWithTies(
            rankings,
            rcounts=rcounts,
            candidates=self.candidates,
            cmap=self.cmap,
        )

        if self.using_extended_strict_preference:
            prof.use_extended_strict_preference()

        return prof

    def description(self):
        """
        Return the Python code needed to create the profile.
        """
        return f"ProfileWithTies({[r.rmap for r in self._rankings]}, rcounts={[int(c) for c in self.rcounts]}, cmap={self.cmap})"

    def display(
        self,
        cmap=None,
        style="pretty",
        curr_cands=None,
        order_by_counts=False,
    ):
        """Display a profile (restricted to ``curr_cands``) as an ascii table (using tabulate).

        :param cmap: the candidate map (overrides the cmap associated with this profile)
        :type cmap: dict[int,str], optional
        :param style: the candidate map to use (overrides the cmap associated with this profile)
        :type style: str ---  "pretty" or "fancy_grid" (or any other style option for tabulate)
        :param curr_cands: list of candidates
        :type curr_cands: list[int], optional
        :rtype: None

        :Example:

        .. exec_code::

            from pref_voting.profiles_with_ties import ProfileWithTies
            prof = ProfileWithTies([{0: 1, 1: 2, 2: 3}, {1:1, 2:1, 0:2}, {2:1, 0:2}], [2, 3, 1])
            prof.display()
            prof.display(cmap={0:"a", 1:"b", 2:"c"})

        """

        _rankings = copy.deepcopy(self._rankings)
        _rankings = [r.normalize_ranks() or r for r in _rankings]
        curr_cands = curr_cands if curr_cands is not None else self.candidates
        cmap = cmap if cmap is not None else self.cmap

        _ranked = [r for r in _rankings if len(r.ranks) > 0]
        existing_ranks = (
            list(
                range(
                    min(min(r.ranks) for r in _ranked),
                    max(max(r.ranks) for r in _ranked) + 1,
                )
            )
            if len(_ranked) > 0
            else []
        )
        if order_by_counts:
            _rankings, rcounts = zip(
                *sorted(zip(_rankings, self.rcounts), key=lambda x: x[1], reverse=True)
            )
        else:
            rcounts = self.rcounts
        print(
            tabulate(
                [
                    [
                        " ".join(
                            [
                                str(cmap[c])
                                for c in r.cands_at_rank(rank)
                                if c in curr_cands
                            ]
                        )
                        for r in _rankings
                    ]
                    for rank in existing_ranks
                ],
                rcounts,
                tablefmt=style,
            )
        )

    def display_margin_graph(self, cmap=None, curr_cands=None):
        """
        Display the margin graph of the profile (restricted to ``curr_cands``) using the ``cmap``.  See :class:`.MarginGraph`.
        """

        cmap = cmap if cmap is not None else self.cmap
        MarginGraph.from_profile(self, cmap=cmap).display(curr_cands=curr_cands)

    def display_support_graph(self, cmap=None, curr_cands=None):
        """
        Display the support graph of the profile (restricted to ``curr_cands``) using the ``cmap``.  See :class:`.SupportGraph`.
        """

        cmap = cmap if cmap is not None else self.cmap
        SupportGraph.from_profile(self, cmap=cmap).display(curr_cands=curr_cands)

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
    def from_votekit(cls, vk_profile, scale_weights=False):
        """
        Convert a VoteKit ``PreferenceProfile`` of ranked ballots to a ProfileWithTies (requires the optional dependency votekit).  See ``pref_voting.interfaces.votekit_interface.votekit_to_profile_with_ties``.

        """
        from pref_voting.interfaces.votekit_interface import (
            votekit_to_profile_with_ties,
        )

        return votekit_to_profile_with_ties(vk_profile, scale_weights=scale_weights)

    @classmethod
    def from_preflib(cls, instance_or_preflib_file, include_cmap=False):
        """
        Convert an preflib OrdinalInstance or file to a Profile.   See ``pref_voting.io.readers.from_preflib``.

        """
        from pref_voting.io.readers import preflib_to_profile

        return preflib_to_profile(
            instance_or_preflib_file, include_cmap=include_cmap, as_linear_profile=False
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
        cand_type=None,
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
            cand_type=cand_type,
            items_to_skip=items_to_skip,
            as_linear_profile=False,
        )

    def to_latex(self, cmap=None, curr_cands=None):
        """
        Returns a LaTeX table representation of the profile with ties.

        :param cmap: Dictionary mapping candidates to their names/labels. If None, use self.cmap.
        :param curr_cands: List of candidates to include in the table. If None, use all candidates.
        :return: A string containing the LaTeX table.
        """
        cmap = self.cmap if cmap is None else cmap
        curr_cands = self.candidates if curr_cands is None else curr_cands

        prof = copy.deepcopy(self)
        prof.remove_empty_rankings()

        _rankings = copy.deepcopy(prof._rankings)

        if len(_rankings) == 0:  # if there are no rankings, return an empty string
            return ""

        _rankings = [r.normalize_ranks() or r for r in _rankings]

        latex = "\\begin{tabular}{" + "c" * len(_rankings) + "}\n"
        latex += (
            " & ".join(["$" + str(count) + "$" for count in self.rcounts]) + "\\\\\n"
        )
        latex += "\\hline\n"

        max_rank = max(max(ranking.rmap.values()) for ranking in _rankings)

        for rank in range(1, max_rank + 1):
            row = []
            for ranking in _rankings:
                tied_cands = sorted(
                    [
                        cmap[c]
                        for c in curr_cands
                        if c in ranking.rmap and ranking.rmap[c] == rank
                    ]
                )
                if tied_cands:
                    row.append("$" + ",".join(tied_cands) + "$")
                else:
                    prev_cands = [
                        c
                        for c in curr_cands
                        if c in ranking.rmap and ranking.rmap[c] < rank
                    ]
                    if prev_cands:
                        row.append(" ")
                    else:
                        row.append("$\\cdots$")
            latex += " & ".join(row) + "\\\\\n"

        latex += "\\end{tabular}"
        return latex

    def __eq__(self, other_prof):
        """
        Returns true if two profiles are equal.  Two profiles are equal if they have the same rankings.  Note that we ignore the cmaps.
        """

        rankings = self.rankings
        other_rankings = other_prof.rankings[:]  # make a copy
        for r1 in rankings:
            for i, r2 in enumerate(other_rankings):
                if r1 == r2:
                    # Remove the matched item to handle duplicates
                    del other_rankings[i]
                    break
            else:
                # If we didn't find a match for r1, the profiles are not identical
                return False

        return not other_rankings

    def __add__(self, other_prof):
        """
        Returns the sum of two profiles.  The sum of two profiles is the profile that contains all the rankings from the first in addition to all the rankings from the second profile.

        Note: the cmaps of the profiles are ignored.
        """

        return ProfileWithTies(
            self._rankings + other_prof._rankings,
            rcounts=self.rcounts + other_prof.rcounts,
            candidates=sorted(list(set(self.candidates + other_prof.candidates))),
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_margin_cache", None)
        del state["cand_to_cindex"]
        del state["cindex_to_cand"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._margin_cache = None
        self.cand_to_cindex = lambda c: self._cand_to_cindex[c]
        self.cindex_to_cand = lambda i: self._cindex_to_cand[i]
