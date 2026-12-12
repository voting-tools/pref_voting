"""Time the shortlisting simulation on the same panels as the top-ten rules.

The two scoring workloads follow shortlisting_repo/integration/benchmark.py.
They build both profiles inside the timer. The other rows isolate particular
operations or measure the path from random draws to the seven shortlists.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components

from pref_voting import scoring_methods
from pref_voting.grade_profiles import GradeProfile
from pref_voting.profiles_with_ties import ProfileWithTies

from panels import (N, K, LOAD, CUTOFFS, SEED, draw_inputs, population_scores,
                    grade_profiles, minimax_tiers, panel, rank)


PASSES = 3

# shortlisting_repo/source/analysis/reviewer_severity/simulate.py
METHODS = ("mean", "borda", "copeland", "adjusted", "plurality", "plurality_one_vote", "minimax", "median")
VARIANCE_FLOOR = 0.25**2  # On the 0–4 grade scale, for the two-stage benchmark.


class ReviewerAdjustment:
    """Two-stage item + reviewer regression on the submitted numerical labels."""

    def __init__(self, assignments):
        self.design = np.zeros((len(assignments), N))
        np.put_along_axis(self.design, assignments, 1.0, axis=1)
        self.assignments = assignments
        self.workload = assignments.shape[1]
        self.equal_weights = np.ones(len(assignments))
        self.connected = connected_components(
            self.design.T @ self.design, directed=False, return_labels=False
        ) == 1
        if self.connected:
            self.first_factor = self.factor(self.equal_weights)

    def factor(self, weights):
        # Profile out the reviewer intercepts by centering within reviewers.
        weighted = weights[:, None] * self.design
        matrix = np.diag(weighted.sum(axis=0)) - self.design.T @ weighted / self.workload
        # Fix the last item effect at zero. Changing the origin preserves all ranks.
        return cho_factor(matrix[:-1, :-1], check_finite=False)

    def fit(self, centered, weights, factor):
        rhs = np.bincount(self.assignments.ravel(),
                          weights=(centered * weights[:, None]).ravel(), minlength=N)
        return np.append(cho_solve(factor, rhs[:-1], check_finite=False), 0.0)

    def score(self, ballots):
        if not self.connected:
            return None, np.nan
        centered = ballots - ballots.mean(axis=1, keepdims=True)
        initial = self.fit(centered, self.equal_weights, self.first_factor)
        fitted = initial[self.assignments]
        residual = centered - (fitted - fitted.mean(axis=1, keepdims=True))
        variance = np.mean(residual**2, axis=1)
        weights = 1 / np.maximum(variance, VARIANCE_FLOOR)
        scores = self.fit(centered, weights, self.factor(weights))
        # Remove floating-point noise at theoretically tied fitted scores.
        return np.round(scores, 10), np.mean(variance < VARIANCE_FLOOR)


# shortlisting_repo/source/pref_backend.py
def mean_borda(grades, profile):
    if hasattr(scoring_methods, "marginal_borda_scores"):
        return grades.mean_scores(), scoring_methods.marginal_borda_scores(profile)
    candidates = profile.candidates
    return ({c: grades.avg(c) for c in candidates},
            {c: sum(profile.margin(c, opponent) for opponent in candidates) for c in candidates})


def score(ballots, assignments, n, *, all_rules=False, upper_on_even=None):
    """Use integer candidate IDs 0..n-1, and exactly the observed grades 0..4."""
    grades, profile = grade_profiles(ballots, assignments, n)
    candidates = profile.candidates
    margins = profile.margin_matrix
    mean, borda = mean_borda(grades, profile)
    scores = {"mean": mean, "borda": borda, "copeland": profile.copeland_scores(scores=(1, 0.5, 0))}
    if all_rules:
        scores["minimax"] = minimax_tiers(profile)
        scores["plurality"] = profile.tops_scores(score_type="approval")
        counts = np.bincount(assignments.ravel(), minlength=n)
        even = (counts > 0) & (counts % 2 == 0)
        if even.any() and upper_on_even is None:
            upper_on_even = np.random.default_rng().integers(2, size=n)
        if hasattr(grades, "median_scores"):
            median = grades.median_scores()
            if even.any():
                upper = grades.median_scores(even="upper")
                for c in np.flatnonzero(even & np.asarray(upper_on_even, dtype=bool)):
                    median[c] = upper[c]
        else:
            median = {}
            for c in candidates:
                if even[c] and upper_on_even[c]:
                    median[c] = grades.median(c, use_lower=False)[-1]
                else:
                    median[c] = grades.median(c)
        scores["median"] = median
    return {key: np.array([values[c] for c in candidates], dtype=float)
            for key, values in scores.items()}, margins


# Only the pref_voting branches of simulate.score_three and simulate.score_ballots.
def score_three(ballots, assignments, n):
    """Mean, marginal Borda and Copeland for the reviewer allocation comparison."""
    return score(ballots, assignments, n)


def score_ballots(ballots, adjustment, first_priorities, upper_on_even=None):
    assignment = adjustment.assignments
    scores, margins = score(ballots, assignment, N, all_rules=True,
                             upper_on_even=upper_on_even)
    # Use the panel's existing lottery to give exactly one vote per reviewer.
    first = ballots == ballots.max(axis=1, keepdims=True)
    chosen = np.where(first, first_priorities, -1).argmax(axis=1)
    scores["plurality_one_vote"] = np.bincount(assignment[np.arange(len(ballots)), chosen], minlength=N)
    scores["adjusted"], floor = adjustment.score(ballots)
    return {name: scores[name] for name in METHODS}, margins, floor


# talk_gaps.py. This is one call of the original 4,000-trial experiment.
METRICS = ("overlap", "best_invited")


def gaps_grades(values):
    """Batch the original agent's stable largest-gap midpoint rule, one row per reviewer."""
    ordered = np.sort(values, axis=1)
    split = np.argsort(-np.diff(ordered, axis=1), axis=1, kind="stable")[:, :len(CUTOFFS)]
    midpoints = (np.take_along_axis(ordered, split, 1) + np.take_along_axis(ordered, split + 1, 1)) / 2
    return (values[:, :, None] >= midpoints[:, None, :]).sum(axis=2)


def outcomes(grades, model, priorities, upper, quality, top, lottery):
    scores, _, _ = score_ballots(grades, model, priorities, upper)
    best = np.argmax(quality)
    values = np.empty((len(METHODS), len(METRICS)), dtype=np.uint8)
    for i, method in enumerate(METHODS):
        selected = rank(scores[method], lottery)[:K]
        values[i] = [top[selected].sum(), best in selected]
    return values


def fixed_panel(trial):
    q, files, noise, _, personal, lottery, priorities, _ = draw_inputs(trial, SEED)
    quality = population_scores(q, 10)
    values = quality[files] + 10 * noise
    shared = np.random.default_rng([SEED, trial, 119]).standard_normal()
    args = (ReviewerAdjustment(files), priorities, None, quality,
            np.isin(np.arange(N), np.argsort(quality)[-K:]), lottery)
    grades = [np.searchsorted(CUTOFFS, values - offset, side="right")
              for offset in (0, 15 * shared, 15 * personal)]
    return np.stack([outcomes(ballot, *args) for ballot in [*grades, gaps_grades(values)]])


def generate_shortlists(load, trial):
    """One individual-shift panel through selection, before evaluating the lists."""
    ballots, assignment, priority, first = panel(load, trial)
    scores, _, _ = score_ballots(ballots, ReviewerAdjustment(assignment), first)
    # talk_fixed_budget.RULES leaves the historical adjustment out of the invitations.
    return {rule: rank(scores[rule], priority)[:K] for rule in METHODS if rule != "adjusted"}


def operations(load, trial):
    """Prepare shared inputs outside the individual timers."""
    ballots, assignment, _, first = panel(load, trial)
    adjustment = ReviewerAdjustment(assignment)
    grades, profile = grade_profiles(ballots, assignment, N)
    reports, counts = grades.grades_counts
    rankings = [g.ranking() for g in reports]
    _ = profile.margin_matrix  # Only the repeat-access row uses this prepared object.

    def build_grade_profile():
        reports = [dict(zip(ids, row)) for ids, row in zip(assignment.tolist(), ballots.tolist(), strict=True)]
        return GradeProfile(reports, list(range(5)), candidates=range(N))

    def means():
        if hasattr(grades, "mean_scores"):
            return grades.mean_scores()
        return {c: grades.avg(c) for c in grades.candidates}

    def medians():
        # Every candidate has exactly five grades, so there is one middle grade.
        if hasattr(grades, "median_scores"):
            return grades.median_scores()
        return {c: grades.median(c) for c in grades.candidates}

    tasks = {}
    if load == LOAD:
        tasks["One full Shortlisting trial"] = lambda: fixed_panel(trial)
    tasks.update({
        "Generate a panel": lambda: panel(load, trial),
        "Prepare the reviewer adjustment": lambda: ReviewerAdjustment(assignment),
        "Build a GradeProfile": build_grade_profile,
        "Rank each reviewer’s graded candidates": lambda: [g.ranking() for g in reports],
        "Convert grades to ProfileWithTies": grades.to_ranking_profile,
        "Build ProfileWithTies from existing rankings": lambda: ProfileWithTies(
            rankings, rcounts=counts, candidates=grades.candidates, cmap=grades.cmap),
        "Request the margin matrix again": lambda: profile.margin_matrix,
        "Mean grade per candidate": means,
        "Median grade per candidate": medians,
        "Approval scores": lambda: profile.tops_scores(score_type="approval"),
        "Adjust scores for reviewer severity": lambda: adjustment.score(ballots),
        "Mean, Borda and Copeland": lambda: score_three(ballots, adjustment.assignments, N),
        "All eight scores": lambda: score_ballots(ballots, adjustment, first),
        "Generate a panel and select seven shortlists": lambda: generate_shortlists(load, trial),
    })
    return tasks
