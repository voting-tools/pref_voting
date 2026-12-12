"""A paired experiment on one sample of polarized spatial elections."""

from functools import partial
from statistics import median
from time import perf_counter

import numpy as np

from benchmark_utils import BenchTimeout, _call_with_timeout
from pref_voting.c1_methods import copeland
from pref_voting.generate_spatial_profiles import generate_spatial_profile_polarized
from pref_voting.iterative_methods import instant_runoff_for_truncated_linear_orders
from pref_voting.margin_based_methods import beat_path, minimax, ranked_pairs, split_cycle, stable_voting
from pref_voting.other_methods import bucklin_for_truncated_linear_orders
from pref_voting.profiles_with_ties import ProfileWithTies
from pref_voting.scoring_methods import borda_for_profile_with_ties, plurality
from pref_voting.utility_functions import quadratic_utility


ELECTIONS = 1000
FULL, TOP = "Complete rankings", "Top 3"
METHODS = {
    "Plurality": plurality,
    "Borda": borda_for_profile_with_ties,
    "Instant Runoff": instant_runoff_for_truncated_linear_orders,
    "Bucklin": bucklin_for_truncated_linear_orders,
    "Copeland": copeland,
    "Minimax": minimax,
    "Ranked Pairs": ranked_pairs,
    "Beat Path": beat_path,
    "Split Cycle": split_cycle,
    "Stable Voting": stable_voting,
}


def generate(count, seed):
    """Draw two normal clusters in the plane, with unit variance on each axis."""
    left, right = (-1.5, 0), (1.5, 0)
    cov = np.eye(2)
    # The library generator uses NumPy's global random state.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        models = generate_spatial_profile_polarized(
            [(left, cov, 3), (right, cov, 2)],
            [(left, cov, 51), (right, cov, 50)],
            num_profiles=count,
        )
        return [models] if count == 1 else models
    finally:
        np.random.set_state(state)


def top_three(profile):
    """Omit ranks 4 and 5. Ranked candidates beat both omitted candidates."""
    ballots, counts = profile.rankings_as_dicts_counts
    truncated = ProfileWithTies(
        [{c: r for c, r in ballot.items() if r <= 3} for ballot in ballots],
        rcounts=counts, candidates=profile.candidates, cmap=profile.cmap,
    )
    truncated.use_extended_strict_preference()
    return truncated


def elect(method, profile):
    start = perf_counter()
    winners = method(profile)
    return perf_counter() - start, winners


def run(seed, timeout, count=ELECTIONS):
    """Time one complete experiment and each method call on a prepared profile."""
    # One warm-up election outside the timed experiment.
    example = generate(1, seed)[0].to_utility_profile(utility_function=quadratic_utility).to_ranking_profile()
    for profile in (example, top_three(example)):
        profile.condorcet_winner()
        for method in METHODS.values():
            try:
                _call_with_timeout(partial(method, profile), timeout)
            except BenchTimeout:
                pass

    rows = {}
    for kind in (FULL, TOP):
        for name in METHODS:
            rows[kind, name] = dict(suite="spatial", input=kind, size="5x101", name=name,
                                    planned=count, times=[], wins=0, errors=0, error=None,
                                    empty=0, declined=0, timeouts=0)

    cw_counts = {FULL: 0, TOP: 0}
    stages = dict(generation=0., utilities=0., rankings=0., truncation=0., condorcet=0., methods=0.)
    start = perf_counter()
    models = generate(count, seed)
    stages["generation"] = perf_counter() - start
    for i, model in enumerate(models):
        t = perf_counter()
        utilities = model.to_utility_profile(utility_function=quadratic_utility)
        u = perf_counter()
        full = utilities.to_ranking_profile()
        v = perf_counter()
        truncated = top_three(full)
        stages["truncation"] += perf_counter() - v
        stages["utilities"] += u - t
        stages["rankings"] += v - u
        for kind, profile in ((FULL, full), (TOP, truncated)):
            t = perf_counter()
            cw = profile.condorcet_winner()
            stages["condorcet"] += perf_counter() - t
            cw_counts[kind] += int(cw is not None)
            for name, method in METHODS.items():
                row = rows[kind, name]
                try:
                    elapsed, winners = _call_with_timeout(partial(elect, method, profile), timeout)
                    if not winners:
                        row["empty"] += 1
                        raise ValueError("Empty winner list" if winners == [] else "Returned no winners")
                    # Same criterion as analysis.record_condorcet_efficiency_data.
                    row["wins"] += int(cw is not None and winners == [cw])
                    row["times"].append(elapsed)
                    stages["methods"] += elapsed
                except BenchTimeout:
                    row["timeouts"] += 1
                    row.setdefault("seeds", {}).setdefault("timeouts", []).append(i)
                except Exception as exc:
                    row["errors"] += 1
                    row["error"] = row["error"] or f"{type(exc).__name__}: {exc}"
                    row.setdefault("seeds", {}).setdefault("errors", []).append(i)

    for row in rows.values():
        times = row.pop("times")
        row["completed"] = len(times)
        row["median_s"] = median(times) if times else None
        row["status"] = "ok" if len(times) == count else "partial"
        if not times:
            row["status"] = "error" if row["errors"] else "timeout"
        row["cw_count"] = cw_counts[row["input"]]
        row["efficiency"] = (row["wins"] / row["cw_count"]
                             if row["status"] == "ok" and row["cw_count"] else None)
    info = dict(elapsed_s=perf_counter() - start, stages_s=stages, elections=count,
                seed=seed, workers=1, cw_counts=cw_counts)
    return list(rows.values()), info
