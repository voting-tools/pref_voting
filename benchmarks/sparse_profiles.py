"""Measure one pref_voting operation at a time on incomplete grade ballots."""

import random
from copy import copy
from functools import partial

from pref_voting import scoring_methods
from pref_voting.grade_profiles import GradeProfile
from pref_voting.margin_based_methods import minimax_scores
from pref_voting.profiles_with_ties import ProfileWithTies


CANDIDATES = list(range(100))
VOTERS = 100
GRADES = [0, 1, 2, 3, 4]
WIDTHS = (5, 25, 100)


def ballots(width, seed):
    """Keep the first 5, 25 or 100 candidates from the same random order per voter."""
    rng = random.Random(seed)
    reports = []
    for _ in range(VOTERS):
        order = rng.sample(CANDIDATES, len(CANDIDATES))
        # Draw every grade before taking a prefix so the three sizes agree.
        values = rng.choices(GRADES, k=len(CANDIDATES))
        reports.append(dict(zip(order[:width], values[:width])))
    return reports


def operations(width, seed):
    """Prepare inputs before timing. Each returned callable is one library call."""
    reports = ballots(width, seed)
    grades = GradeProfile(reports, GRADES, candidates=CANDIDATES)
    candidate = next(iter(reports[0]))  # This candidate has at least one grade.
    profile = grades.to_ranking_profile()  # Ordinary strict preference.
    rankings, counts = profile.rankings_as_dicts_counts

    # A first call must start without a saved margin matrix. Each copy shares
    # the read-only ballots and support counts but saves its own matrix.
    first_matrix = copy(profile)
    first_borda = copy(profile)
    first_scores = copy(profile)
    _ = profile.margin_matrix

    tasks = {
        "GradeProfile construction": partial(GradeProfile, reports, GRADES, candidates=CANDIDATES),
        "GradeProfile.avg_grade_function()": grades.avg_grade_function,
        "GradeProfile.median(c)": partial(grades.median, candidate),
        "GradeProfile.to_ranking_profile()": grades.to_ranking_profile,
        "ProfileWithTies construction": partial(
            ProfileWithTies, rankings, rcounts=counts, candidates=CANDIDATES
        ),
        "ProfileWithTies.margin_matrix (first call)": partial(getattr, first_matrix, "margin_matrix"),
        "ProfileWithTies.margin_matrix (saved matrix)": partial(getattr, profile, "margin_matrix"),
        "tops_scores(score_type='approval')": partial(profile.tops_scores, score_type="approval"),
        "tops_scores(score_type='split')": partial(profile.tops_scores, score_type="split"),
        "copeland_scores(scores=(1, 0.5, 0))": partial(profile.copeland_scores, scores=(1, 0.5, 0)),
        "minimax_scores()": partial(minimax_scores, profile),
        "borda(algorithm='marginal') (first call)": partial(scoring_methods.borda, first_borda, algorithm="marginal"),
        "borda(algorithm='marginal') (saved matrix)": partial(scoring_methods.borda, profile, algorithm="marginal"),
    }
    # Older releases can still run the other rows, including the Borda winners.
    if hasattr(scoring_methods, "marginal_borda_scores"):
        tasks["marginal_borda_scores() (first call)"] = partial(
            scoring_methods.marginal_borda_scores, first_scores
        )
        tasks["marginal_borda_scores() (saved matrix)"] = partial(
            scoring_methods.marginal_borda_scores, profile
        )
    return tasks
