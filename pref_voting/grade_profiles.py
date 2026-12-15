"""
File: grade_profiles.py
Author: Wes Holliday (wesholliday@berkeley.edu) and Eric Pacuit (epacuit@umd.edu)
Date: September 24, 2023

Functions to reason about profiles of grades.
"""

import ast
from collections import defaultdict
from functools import partial
from operator import index

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tabulate import tabulate

from pref_voting.mappings import Grade, _Mapping
from pref_voting.profiles_with_ties import ProfileWithTies


def _sign_compare(v1, v2):
    return (v1 > v2) - (v2 > v1)


def _grade_order_compare(grade_order, v1, v2):
    return (grade_order.index(v1) < grade_order.index(v2)) - (
        grade_order.index(v2) < grade_order.index(v1)
    )


class GradeProfile(object):
    """An anonymous profile of (truncated) grades.

    :param grade_maps: List of grades in the profile, where a grade is either a :class:`Grade` object or a dictionary.
    :type grade_maps: list[dict[int or str: int or str]] or list[Grade]
    :param grades: List of grades.
    :type gcounts: list[int or str]
    :param gcounts: List of the number of voters associated with each grade.  Should be the same length as grade_maps.  If not provided, it is assumed that 1 voter submitted each element of ``grade_maps``.
    :type gcounts: list[int], optional
    :param candidates: List of candidates in the profile.  If not provided, it is the candidates that are assigned a grade by least on voter.
    :type candidates: list[int] or list[str], optional
    :param cmap: Dictionary mapping candidates to candidate names (strings).  If not provided, each candidate name is mapped to itself.
    :type cmap: dict[int or str: str], optional
    :param gmap: Dictionary mapping grades to grade names (strings).  If not provided, each grade is mapped to itself.
    :type gmap: dict[int or str: str], optional
    :param grade_order: A list of the grades representing the order of the grades. It is assumed the grades are listed from largest to smallest.  If not provided, the grades are assumed to be numbers and compared using the greater-than relation.
    :type gmap: list[int or str], optional

    :Example:

    The following code creates a profile in which
    2 voters submitted the ranking 0 ranked first, 1 ranked second, and 2 ranked third; 3 voters submitted the ranking 1 and 2 are tied for first place and 0 is ranked second; and 1 voter submitted the ranking in which 2 is ranked first and 0 is ranked second:

    .. code-block:: python

        gprof =  GradeProfile([{"x":1, "y":3, "z":1}, {"x":0, "y":-1, "z":3}, {"x":0, "y":-1}, {"x":0, "y":1, "z":2}], [-1, 0, 1, 2, 3], gcounts=[2, 3, 1, 1], candidates=["x", "y", "z"])

        gprof.display()

    """

    def __init__(
        self,
        grade_maps,
        grades,
        gcounts=None,
        candidates=None,
        cmap=None,
        gmap=None,
        grade_order=None,
    ):
        """Constructor method"""

        assert gcounts is None or len(grade_maps) == len(gcounts), (
            "The number of grades much be the same as the number of gcounts"
        )
        self.candidates = (
            sorted(candidates)
            if candidates is not None
            else sorted(list(set([x for g in grade_maps for x in g.keys()])))
        )
        """The domain of the profile. """
        self.cmap = cmap if cmap is not None else {c: str(c) for c in self.candidates}
        """The candidate map is a dictionary associating an alternative with the name used when displaying a alternative."""

        self.grades = grades
        """The grades in the profile. """

        self.can_sum_grades = all([isinstance(g, (float, int)) for g in self.grades])

        self.grade_order = (
            grade_order
            if grade_order is not None
            else sorted(self.grades, reverse=True)
        )
        """The order of the grades. If None, then order from largest to smallest"""

        self.use_grade_order = grade_order is not None

        self.compare_function = (
            _sign_compare
            if grade_order is None
            else partial(_grade_order_compare, self.grade_order)
        )

        self.gmap = gmap if gmap is not None else {g: str(g) for g in self.grades}
        """The candidate map is a dictionary associating an alternative with the name used when displaying a alternative."""

        self._grades = [
            Grade(
                g_map,
                self.grades,
                candidates=self.candidates,
                cmap=self.cmap,
                gmap=self.gmap,
                compare_function=self.compare_function,
            )
            if type(g_map) == dict
            else Grade(
                g_map.as_dict(),
                self.grades,
                candidates=self.candidates,
                cmap=self.cmap,
                gmap=self.gmap,
                compare_function=self.compare_function,
            )
            for g_map in grade_maps
        ]
        """The list of grades in the Profile (each utility is a :class:`Utility` object).
        """
        self.gcounts = [1] * len(grade_maps) if gcounts is None else list(gcounts)

        self.num_voters = np.sum(self.gcounts)
        """The number of voters in the profile. """

    @property
    def grades_counts(self):
        """Returns the grade and the counts of each grade."""

        return self._grades, self.gcounts

    @property
    def grade_functions(self):
        """Return all of the grade functions in the profile."""

        gs = list()
        for g, c in zip(self._grades, self.gcounts):
            gs += [g] * c
        return gs

    def has_grade(self, c):
        """Return True if at least one voter assigned a grade to c."""

        return any(
            count > 0 and ballot.has_grade(c)
            for ballot, count in zip(self._grades, self.gcounts)
        )

    @property
    def num_cands(self):
        """Return the number of candidates in the profile."""
        return len(self.candidates)

    def _get_margin_sums(self, candidates):
        """Return the row sums of the margin matrix without building it."""

        scores = dict.fromkeys(candidates, 0)
        rank = {grade: i for i, grade in enumerate(self.grade_order)}

        for ballot, count in zip(self._grades, self.gcounts):
            # Group candidates receiving the same grade.
            groups = defaultdict(list)
            graded = 0

            for c, grade in ballot.mapping.items():
                if c in scores:
                    groups[grade].append(c)
                    graded += 1

            # Visit the groups from best to worst.
            weight = index(count)
            above = 0

            for grade in sorted(groups, key=rank.__getitem__):
                tied = groups[grade]
                below = graded - above - len(tied)

                # Each candidate gains one point per candidate below
                # and loses one point per candidate above.
                points = weight * (below - above)

                for c in tied:
                    scores[c] += points

                above += len(tied)

        return scores

    def _get_margin_matrix(self, candidates):
        """Return pairwise margins for the candidates in the given list."""
        if not candidates:
            return np.array([])

        index = {c: i for i, c in enumerate(candidates)}
        # grade_order lists the best grade first, so a smaller rank is better.
        grade_rank = {grade: i for i, grade in enumerate(self.grade_order)}
        supports = np.zeros((len(candidates), len(candidates)), dtype=int)

        for ballot, count in zip(self._grades, self.gcounts):
            # Compare only candidates who both received a grade on this ballot.
            graded = [c for c in ballot.mapping if c in index]
            if len(graded) < 2:
                continue

            indices = [index[c] for c in graded]
            ranks = [grade_rank[ballot.mapping[c]] for c in graded]

            # preferred[i, j] is true when graded[i] has a better grade
            # than graded[j]. Ties add nothing in either direction.
            preferred = np.less.outer(ranks, ranks)
            supports[np.ix_(indices, indices)] += count * preferred

        return supports - supports.T

    @property
    def margin_matrix(self):
        """Return the margins in the order of self.candidates."""
        return self._get_margin_matrix(self.candidates)

    def strength_matrix(self, curr_cands=None, strength_function=None):
        """Return the strength matrix and a function mapping candidates to indices.

        Rows and columns follow curr_cands, or self.candidates if omitted.
        By default, only voters who graded both candidates contribute.
        """
        candidates = self.candidates if curr_cands is None else list(curr_cands)
        if strength_function is None:
            matrix = self._get_margin_matrix(candidates)
        else:
            matrix = np.array(
                [[strength_function(c1, c2) for c2 in candidates] for c1 in candidates]
            )

        return matrix, candidates.index

    def margin(self, c1, c2, use_extended=False):
        """Return the margin of candidate ``c1`` over candidate ``c2``.

        The margin is the number of voters who prefer ``c1`` to ``c2``
        minus the number of voters who prefer ``c2`` to ``c1``.

        By default, a voter contributes to the margin only if they grade
        both candidates. Equal grades contribute nothing.

        If ``use_extended`` is True, a voter also prefers any candidate
        they graded to any candidate they did not grade.

        A grade of zero counts as a submitted grade.
        """
        if use_extended:
            return np.sum(
                [
                    num
                    for g, num in zip(*self.grades_counts)
                    if g.extended_strict_pref(c1, c2)
                ]
            ) - np.sum(
                [
                    num
                    for g, num in zip(*self.grades_counts)
                    if g.extended_strict_pref(c2, c1)
                ]
            )
        else:
            return np.sum(
                [num for g, num in zip(*self.grades_counts) if g.strict_pref(c1, c2)]
            ) - np.sum(
                [num for g, num in zip(*self.grades_counts) if g.strict_pref(c2, c1)]
            )

    def proportion(self, cand, grade):
        """
        Return the proportion of voters that assign ``cand`` the grade ``grade``.

        Note that ``grade`` could be None, in which case the proportion of voters that do not assign ``cand`` a grade is returned.
        """
        return (
            np.sum([num for g, num in zip(*self.grades_counts) if g(cand) == grade])
            / self.num_voters
        )

    def sum(self, c):
        """Return the sum of the grades of ``c``.  If ``c`` is not assigned a grade by any voter, return None."""

        assert self.can_sum_grades, "The grades in the profile cannot be summed."

        return (
            np.sum(
                [g(c) * num for g, num in zip(*self.grades_counts) if g.has_grade(c)]
            )
            if self.has_grade(c)
            else None
        )

    def avg(self, c):
        """Return the average of the grades of ``c``.  If ``c`` is not assigned a grade by any voter, return None."""

        assert self.can_sum_grades, "The grades in the profile cannot be summed."

        return (
            np.mean([g(c) for g in self.grade_functions if g.has_grade(c)])
            if self.has_grade(c)
            else None
        )

    def max(self, c):
        """Return the maximum of the grade of ``c``.  If ``c`` is not assigned a grade by any voter, return None."""

        grades_for_c = (
            [-1 * self.grade_order.index(g(c)) for g in self._grades if g.has_grade(c)]
            if self.use_grade_order
            else [g(c) for g in self._grades if g.has_grade(c)]
        )

        return (
            (
                self.grade_order[-1 * max(grades_for_c)]
                if self.use_grade_order
                else max(grades_for_c)
            )
            if self.has_grade(c)
            else None
        )

    def min(self, c):
        """Return the minimum of the grades of ``c``.  If ``c`` is not assigned a grade by any voter, return None."""

        grades_for_c = (
            [-1 * self.grade_order.index(g(c)) for g in self._grades if g.has_grade(c)]
            if self.use_grade_order
            else [g(c) for g in self._grades if g.has_grade(c)]
        )

        return (
            (
                self.grade_order[-1 * min(grades_for_c)]
                if self.use_grade_order
                else min(grades_for_c)
            )
            if self.has_grade(c)
            else None
        )

    def median(self, c, use_lower=True, use_average=False):
        """Return the median grade of candidate ``c``, or None if ungraded.

        The default is the lower middle grade. With ``use_lower=False``,
        return the middle grade(s) in a list, or their arithmetic mean
        if ``use_average=True``.
        """
        # Count votes for each grade without expanding repeated ballots.
        counts = {}
        for ballot, count in zip(self._grades, self.gcounts):
            if c in ballot.mapping and count > 0:
                grade = ballot.mapping[c]
                counts[grade] = counts.get(grade, 0) + count

        num_grades = sum(counts.values())
        if num_grades == 0:
            return None

        # Order only the observed grades, from worst to best.
        if self.use_grade_order:
            ordered_grades = sorted(
                counts.keys(), key=self.grade_order.index, reverse=True
            )
        else:
            ordered_grades = sorted(counts.keys())

        # Determine the positions of the middle grades, counting from 1.
        # If there are 9 grades, both middle positions are 5.
        # If there are 8 grades, the middle positions are 4 and 5.
        lower = (num_grades + 1) // 2
        upper = num_grades // 2 + 1

        # Store the one or two middle grades.
        middle = []

        # Count the number of grades encountered as we proceed from
        # the lowest grade to the highest grade.
        #
        # For example, suppose counts = {0: 2, 1: 3, 4: 3}.
        # The ordered list of grades would be
        #
        #     Position   1  2  3  4  5  6  7  8
        #     Grade      0  0  1  1  1  4  4  4
        #
        # After processing grade 0, seen = 2.
        # After processing grade 1, seen = 5.
        #
        # Thus, grade 1 occupies positions 3 through 5, including
        # both middle positions (4 and 5). We can determine this
        # without constructing the ordered list of individual grades.
        seen = 0

        for grade in ordered_grades:
            seen += counts[grade]

            # The first grade whose cumulative count reaches or exceeds
            # the lower middle position is the lower median.
            if not middle and seen >= lower:
                middle.append(grade)

            # We have reached the upper middle position.
            if seen >= upper:
                # For an even number of grades, record the upper median
                # as well, even if it is equal to the lower median.
                # For an odd number of grades, the two positions coincide,
                # so the median has already been recorded.
                if upper != lower:
                    middle.append(grade)

                # Both middle positions have been accounted for.
                break

        if use_lower:
            return middle[0]
        if use_average:
            return np.average(middle)
        return middle

    def sum_grade_function(self):
        """Return the sum grade function of the profile."""

        assert self.can_sum_grades, "The grades in the profile cannot be summed."

        return _Mapping(
            {c: self.sum(c) for c in self.candidates if self.has_grade(c)},
            domain=self.candidates,
            item_map=self.cmap,
            compare_function=self.compare_function,
        )

    def avg_grade_function(self):
        """Return the average grade function of the profile.

        Each average includes only voters who graded that candidate.
        A grade of zero counts. The function returns ``None`` for a
        candidate who received no grades.
        """
        assert self.can_sum_grades, "The grades in the profile cannot be summed."

        totals = dict.fromkeys(self.candidates, 0)
        num_grades = dict.fromkeys(self.candidates, 0)

        # Count each grade once per voter represented by this ballot.
        for ballot, count in zip(self._grades, self.gcounts):
            for c, grade in ballot.mapping.items():
                totals[c] += grade * count
                num_grades[c] += count

        return _Mapping(
            {c: totals[c] / num_grades[c] for c in self.candidates if num_grades[c]},
            domain=self.candidates,
            item_map=self.cmap,
            compare_function=self.compare_function,
        )

    def proportion_with_grade(self, cand, grade):
        """
        Return the proportion of voters that assign a ``grade`` to ``cand`` .
        """

        assert cand in self.candidates, f"{cand} is not a candidate in the profile."
        assert grade in self.grades, f"{grade} is not a grade in the profile."

        num_with_higher_grade = 0
        for g, num in zip(*self.grades_counts):
            if self.compare_function(g(cand), grade) == 0:
                num_with_higher_grade += num
        return num_with_higher_grade / self.num_voters

    def proportion_with_higher_grade(self, cand, grade):
        """
        Return the proportion of voters that assign a strictly higher grade to ``cand`` than ``grade``.
        """

        assert cand in self.candidates, f"{cand} is not a candidate in the profile."
        assert grade in self.grades, f"{grade} is not a grade in the profile."

        num_with_higher_grade = 0
        for g, num in zip(*self.grades_counts):
            if self.compare_function(g(cand), grade) == 1:
                num_with_higher_grade += num
        return num_with_higher_grade / self.num_voters

    def proportion_with_lower_grade(self, cand, grade):
        """
        Return the proportion of voters that assign a strictly lower grade to ``cand`` than ``grade``.
        """

        assert cand in self.candidates, f"{cand} is not a candidate in the profile."
        assert grade in self.grades, f"{grade} is not a grade in the profile."

        num_with_lower_grade = 0
        for g, num in zip(*self.grades_counts):
            if self.compare_function(g(cand), grade) == -1:
                num_with_lower_grade += num
        return num_with_lower_grade / self.num_voters

    def approval_scores(self):
        """
        Return a dictionary representing the approval scores of the candidates in the profile.
        """

        assert self.can_sum_grades, "The grades in the profile cannot be summed."
        assert sorted(self.grades) == [0, 1], (
            "The grades in the profile must be 0 and 1."
        )

        return {c: self.sum(c) for c in self.candidates}

    def to_ranking_profile(self):
        """Return a ranking profile (a :class:ProfileWithTies) corresponding to the profile."""

        return ProfileWithTies(
            [g.ranking() for g in self._grades],
            rcounts=self.gcounts,
            candidates=self.candidates,
            cmap=self.cmap,
        )

    def to_votekit(self):
        """
        Returns a VoteKit ``PreferenceProfile`` of score ballots (requires the optional dependency votekit).  Only defined for profiles with numeric grades.  See ``pref_voting.interfaces.votekit_interface.grade_profile_to_votekit``.

        """
        from pref_voting.interfaces.votekit_interface import grade_profile_to_votekit

        return grade_profile_to_votekit(self)

    @classmethod
    def from_votekit(cls, vk_profile, grades=None, scale_weights=False):
        """
        Convert a VoteKit ``PreferenceProfile`` of score ballots to a GradeProfile (requires the optional dependency votekit).  See ``pref_voting.interfaces.votekit_interface.votekit_to_grade_profile``.

        """
        from pref_voting.interfaces.votekit_interface import votekit_to_grade_profile

        return votekit_to_grade_profile(
            vk_profile, grades=grades, scale_weights=scale_weights
        )

    def to_abcvoting(self):
        """
        Returns an abcvoting ``Profile`` (requires the optional dependency abcvoting).  Only defined for profiles with grades 0 and 1.  See ``pref_voting.interfaces.abcvoting_interface.to_abcvoting_profile``.

        """
        from pref_voting.interfaces.abcvoting_interface import to_abcvoting_profile

        return to_abcvoting_profile(self)

    @classmethod
    def from_abcvoting(cls, abc_profile, scale_weights=False):
        """
        Convert an abcvoting ``Profile`` to a GradeProfile with grades 0 and 1 (requires the optional dependency abcvoting).  See ``pref_voting.interfaces.abcvoting_interface.abcvoting_to_grade_profile``.

        """
        from pref_voting.interfaces.abcvoting_interface import (
            abcvoting_to_grade_profile,
        )

        return abcvoting_to_grade_profile(abc_profile, scale_weights=scale_weights)

    def write(self):
        """Write the profile to a string."""

        gprof_str = (
            f"{len(self.candidates)};{self.num_voters};{self.grades};{self.grade_order}"
        )
        for g in self.grade_functions:
            g_str = ""
            for c in g.graded_candidates:
                g_str += f"{c}:{g(c)},"
            gprof_str += f";{g_str[0:-1]}"
        return str(gprof_str)

    @classmethod
    def from_string(cls, gprof_str):
        gprof_data = gprof_str.split(";")
        num_alternatives = int(gprof_data[0])
        num_voters = int(gprof_data[1])
        grades = ast.literal_eval(gprof_data[2])
        grade_order = ast.literal_eval(gprof_data[3])
        grade_by_str = {
            str(g): g for g in grades
        }  # recover str OR numeric grade values
        grade_strs = gprof_data[4:]  # grade maps now start at field[4]
        grade_maps = [
            {
                int(cg.split(":")[0]): grade_by_str[cg.split(":")[1]]
                for cg in gs.split(",")
            }
            if gs != ""
            else {}
            for gs in grade_strs
        ]
        if len(grade_maps) != num_voters:
            raise Exception("Number of voters does not match the number of grade maps.")
        return cls(
            grade_maps,
            grades,
            candidates=list(range(num_alternatives)),
            grade_order=grade_order,
        )

    def display(self, show_totals=False, average_median_ties=False):
        """Display a grade profile as an ascii table (using tabulate). If ``show_totals`` is true then the sum, min, and max of the grades are displayed."""

        if show_totals:
            sum_grade_fnc = self.sum_grade_function()
            headers = [""] + self.gcounts + ["Sum", "Median"]
            tbl = [
                [self.cmap[c]]
                + [self.gmap[g(c)] if g.has_grade(c) else "" for g in self._grades]
                + [sum_grade_fnc(c), self.median(c)]
                for c in self.candidates
            ]

        else:
            headers = [""] + self.gcounts
            tbl = [
                [self.cmap[c]]
                + [self.gmap[g(c)] if g.has_grade(c) else "" for g in self._grades]
                for c in self.candidates
            ]
        print(tabulate(tbl, headers=headers))

    def visualize(self):
        """Visualize a grade profile as a stacked bar plot."""
        data_for_df = {"Candidate": [], "Grade": [], "Proportion": []}

        for c in self.candidates:
            for g in [None] + self.grades:
                data_for_df["Candidate"].append(self.cmap[c])
                data_for_df["Grade"].append(self.gmap[g] if g is not None else "None")
                data_for_df["Proportion"].append(self.proportion(c, g))
        df = pd.DataFrame(data_for_df)

        # Pivot the DataFrame to organize it for the stacked bar plot
        df_pivot = df.pivot(index="Candidate", columns="Grade", values="Proportion")

        df_pivot
        # # Create the stacked bar plot
        ax = df_pivot.plot(kind="barh", stacked=True, figsize=(10, 6), rot=0)
        ax.set_ylabel("Candidate")
        ax.set_xlabel("Proportion")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        # Show the plot

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.1),
            ncol=len(self.grades) + 1,
            title="Grades",
        )

        plt.show()
