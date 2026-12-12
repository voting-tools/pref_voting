"""Top-ten timings from shortlisting_repo, using its pref_voting backend.

The project scores several rules together. Here each timer runs just one
of its scoring expressions and the same final selection. The project
paths below identify the original code. They are not runtime dependencies.
"""

import numpy as np
from scipy.special import ndtr, ndtri

from pref_voting import scoring_methods
from pref_voting.grade_profiles import GradeProfile
from pref_voting.margin_based_methods import minimax_scores


# source/analysis/reviewer_severity/{simulate,ability_strictness,talk_evaluations}.py
N, K, REVIEWS = 100, 10, 5
LOAD = 25
LOADS = (5, 25, 100)
SEED = 20261206
SHIFT_SD = 15
CUTOFFS = np.array([20, 40, 60, 80])


# ability_strictness.py. Keep the full random draw sequence, including unused draws.
def population_scores(quantiles, sd):
    """Match candidate ranks across uniform and truncated-normal populations."""
    if sd is None:
        return 100 * quantiles
    left, right = ndtr(-50 / sd), ndtr(50 / sd)
    probability = left + (right - left) * quantiles
    probability = np.clip(probability, np.nextafter(0., 1.), np.nextafter(1., 0.))
    return np.clip(50 + sd * ndtri(probability), 0, 100)


def draw_inputs(trial, seed):
    """Matched candidate, reviewer and lottery draws for a single panel."""
    rng = np.random.default_rng([seed, trial])
    candidate_quantiles = rng.random(N)
    files = np.array([rng.permutation(N) for _ in range(REVIEWS)]).reshape(-1, LOAD)
    errors = rng.standard_normal(files.shape)
    guesses = rng.random(files.shape)
    offsets = rng.standard_normal((len(files), 1))
    priority = rng.permutation(N)
    first_place_priority = rng.random(files.shape)
    informative_draw = rng.random(files.shape)
    return candidate_quantiles, files, errors, guesses, offsets, priority, first_place_priority, informative_draw


def panel(load, trial):
    """The individual shifts condition in talk_fixed_budget.panel."""
    q, files, errors, _, original_z, priority, first, _ = draw_inputs(trial, SEED)
    quality = population_scores(q, 10)
    assessments = quality[files] + 10 * errors
    assigned = files.reshape(-1, load)
    personal_z = (original_z if load == 25 else
                  np.random.default_rng([SEED, trial, 721, load]).standard_normal((len(assigned), 1)))
    grades = np.searchsorted(CUTOFFS, assessments.reshape(assigned.shape) - SHIFT_SD * personal_z,
                             side="right")
    return grades, assigned, priority, first.reshape(assigned.shape)


# source/pref_backend.py
def grade_profiles(ballots, assignments, n):
    reports = [dict(zip(ids, grades)) for ids, grades in zip(assignments.tolist(), ballots.tolist(), strict=True)]
    grades = GradeProfile(reports, list(range(5)), candidates=range(n))
    return grades, grades.to_ranking_profile()  # Ordinary strict preferences are the default.


def minimax_tiers(profile):
    remaining = list(profile.candidates)
    tiers = {}
    tier = 0
    while remaining:
        current = minimax_scores(profile, curr_cands=remaining, score_method="margins")
        best = max(current.values())
        for candidate, value in current.items():
            if value == best:
                tiers[candidate] = -tier
        remaining = [candidate for candidate in remaining if candidate not in tiers]
        tier += 1
    return tiers


# source/analysis/reviewer_severity/coverage.py
def rank(score, priority):
    return priority[np.argsort(-score[priority], kind="stable")]


def operations(load, trial):
    """Prepare the common inputs once, as in pref_backend.score and simulate.score_ballots."""
    ballots, assignment, priority, first_priorities = panel(load, trial)
    grades, profile = grade_profiles(ballots, assignment, N)
    candidates = profile.candidates
    _ = profile.margin_matrix  # The project requests this once before scoring the rules.

    def select(values):
        score = np.array([values[c] for c in candidates], dtype=float)
        return rank(score, priority)[:K]

    def borda():
        # Only the Borda part of pref_backend.mean_borda.
        if hasattr(scoring_methods, "marginal_borda_scores"):
            return select(scoring_methods.marginal_borda_scores(profile))
        return select({c: sum(profile.margin(c, opponent) for opponent in candidates) for c in candidates})

    def plurality():
        # simulate.score_ballots, pref_voting branch, "plurality_one_vote".
        first = ballots == ballots.max(axis=1, keepdims=True)
        chosen = np.where(first, first_priorities, -1).argmax(axis=1)
        score = np.bincount(assignment[np.arange(len(ballots)), chosen], minlength=N)
        return rank(score, priority)[:K]

    # article_experiments.METHODS calls the project's "plurality" score Approval.
    return {
        "Minimax top 10": lambda: select(minimax_tiers(profile)),
        "Borda top 10": borda,
        "Copeland top 10": lambda: select(profile.copeland_scores(scores=(1, 0.5, 0))),
        "Plurality top 10": plurality,
        "Approval top 10": lambda: select(profile.tops_scores(score_type="approval")),
    }
