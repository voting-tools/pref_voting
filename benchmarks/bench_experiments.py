"""
End-to-end experiment workloads, timed like every other benchmark.  These
chain many pref_voting functions into one realistic research task, so the
times here reflect whole-experiment speed (and compare meaningfully
across numba / no-numba runs):

  * Condorcet efficiency experiment -- one iteration: generate an
    impartial-culture profile, find its Condorcet winner, compute the
    winning sets of the methods in config.experiment_methods(), and check
    whether each method's unique winner is the Condorcet winner.

  * Utilitarian experiment -- one iteration: generate a spatial model,
    convert it to a utility profile, find the Sum-Utilitarian winners,
    convert to a ranking profile (ProfileWithTies), compute the winning
    sets of the methods in config.experiment_pwt_methods(), and check
    whether each elects a Sum-Utilitarian winner.

Each cell of the table runs the iteration on NUM_INSTANCES different
seeds and reports the median per-iteration time.  The report adds an
"average" column: the mean of the per-cell medians -- the single summary
number per workload.
"""

import numpy as np

import config

SUITE = "experiments"


def _condorcet_iteration(num_cands, num_voters, seed, methods):
    from pref_voting.generate_profiles import generate_profile

    prof = generate_profile(num_cands, num_voters, seed=seed)
    cw = prof.condorcet_winner()
    results = {e["name"]: e["vm"](prof) for e in methods}
    if cw is not None:
        return {name: ws == [cw] for name, ws in results.items()}
    return None


def _utilitarian_iteration(num_cands, num_voters, seed, methods):
    from pref_voting.generate_spatial_profiles import generate_spatial_profile
    from pref_voting.utility_methods import sum_utilitarian

    np.random.seed(seed)  # generate_spatial_profile uses np.random
    sp = generate_spatial_profile(num_cands, num_voters,
                                  config.EXPERIMENT_SPATIAL_DIMS)
    up = sp.to_utility_profile()
    util_winners = set(sum_utilitarian(up))
    pwt = up.to_ranking_profile()
    return {e["name"]: bool(util_winners & set(e["vm"](pwt))) for e in methods}


def _social_utility_iteration(num_cands, num_voters, seed, methods):
    """Expected-social-utility pipeline: spatial model -> utility profile ->
    ranking profile -> each method's winners scored by their social utility
    performance (normalized so the utilitarian optimum is 1)."""
    from pref_voting.analysis import social_utility_performance
    from pref_voting.generate_spatial_profiles import generate_spatial_profile

    np.random.seed(seed)  # generate_spatial_profile uses np.random
    sp = generate_spatial_profile(num_cands, num_voters,
                                  config.EXPERIMENT_SPATIAL_DIMS)
    up = sp.to_utility_profile()
    pwt = up.to_ranking_profile()
    return {e["name"]: social_utility_performance(up, e["vm"](pwt))
            for e in methods}


def get_benchmarks(quick=False):
    cands = config.EXPERIMENT_CANDS[:2] if quick else config.EXPERIMENT_CANDS
    voters = config.EXPERIMENT_VOTERS[:2] if quick else config.EXPERIMENT_VOTERS
    n = config.NUM_QUICK_INSTANCES if quick else config.NUM_INSTANCES

    methods = config.experiment_methods()
    pwt_methods = config.experiment_pwt_methods()

    benchmarks = []
    for nc in cands:
        for nv in voters:
            params = f"{nc}c-{nv}v"
            benchmarks.append(
                (SUITE,
                 f"Condorcet efficiency experiment ({len(methods)} methods)",
                 params,
                 [lambda nc=nc, nv=nv, seed=config.SEED + i:
                      _condorcet_iteration(nc, nv, seed, methods)
                  for i in range(n)]))
            benchmarks.append(
                (SUITE,
                 f"Utilitarian experiment (spatial pipeline, {len(pwt_methods)} methods)",
                 params,
                 [lambda nc=nc, nv=nv, seed=config.SEED + i:
                      _utilitarian_iteration(nc, nv, seed, pwt_methods)
                  for i in range(n)]))
            benchmarks.append(
                (SUITE,
                 f"Expected social utility experiment ({len(pwt_methods)} methods)",
                 params,
                 [lambda nc=nc, nv=nv, seed=config.SEED + i:
                      _social_utility_iteration(nc, nv, seed, pwt_methods)
                  for i in range(n)]))

    return benchmarks
