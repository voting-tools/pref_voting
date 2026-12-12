"""
Benchmarks for voting methods running on ProfileWithTies:

  * vms-with-ties:  the same fixed-seed linear profiles as the
    voting-methods suite, converted to ProfileWithTies -- so a method's
    time here is directly comparable to its time on a Profile.
  * vms-truncated:  the same profiles with every ballot randomly truncated
    (uniform truncation point, fixed seed), so voters rank only a prefix
    of the candidates.

Only methods registered as accepting a ProfileWithTies are included
(config.pwt_voting_methods); algorithm variants follow config.  Like the
voting-methods suite, each cell sweeps config.NUM_INSTANCES sample
profiles and reports the completion count alongside the median time.
Methods that raise on truncated input are reported as FAILED on the
console and left out of the table.
"""

import numpy as np

from pref_voting.generate_profiles import generate_profile

import config
from bench_voting_methods import method_variants

SUITE_PWT = "vms-with-ties"
SUITE_TRUNCATED = "vms-truncated"


def get_benchmarks(quick=False, all_methods=False):
    sizes = config.sizes_for(quick, config.PWT_SIZES)
    n = config.NUM_QUICK_INSTANCES if quick else config.NUM_INSTANCES

    pwt_instances, truncated_instances = {}, {}
    # NOTE: randomly_truncate uses np.random.default_rng(seed), which
    # ignores np.random.seed -- the seed must be passed explicitly or the
    # truncated inputs differ between runs.
    for params, num_cands, num_voters in sizes:
        lin_profs = [generate_profile(num_cands, num_voters, seed=config.SEED + i)
                     for i in range(n)]
        pwt_instances[params] = [p.to_profile_with_ties() for p in lin_profs]
        truncated_instances[params] = [
            p.randomly_truncate(seed=config.SEED + i)
            for i, p in enumerate(lin_profs)]

    benchmarks = []
    for entry in config.pwt_voting_methods(all_methods):
        for variant_name, kwargs in method_variants(entry):
            for params, _, _ in sizes:
                benchmarks.append(
                    (SUITE_PWT, variant_name, params,
                     [lambda vm=entry["vm"], prof=prof, kw=kwargs: vm(prof, **kw)
                      for prof in pwt_instances[params]]))
                benchmarks.append(
                    (SUITE_TRUNCATED, variant_name, params,
                     [lambda vm=entry["vm"], prof=prof, kw=kwargs: vm(prof, **kw)
                      for prof in truncated_instances[params]]))

    return benchmarks
