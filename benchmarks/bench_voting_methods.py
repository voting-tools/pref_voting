"""
Benchmarks for voting methods.

The list of methods and the size grid live in config.py -- edit
voting_methods() / VM_SIZES there to add methods or change sizes.  A
method with an "algorithms" list gets one row per algorithm so the
algorithms can be compared.

Each cell runs the method once on each of config.NUM_INSTANCES profiles
(seeds SEED, SEED+1, ...), reporting the median time over the profiles
that finished within config.TIMEOUT_S and the completion count -- so the
report distinguishes "always times out" from "times out on some
profiles".  The whole sweep for a cell is capped at config.CELL_BUDGET_S.
"""

from pref_voting.generate_profiles import generate_profile

import config

SUITE = "voting-methods"


_instance_cache = {}


def generate_instances(quick, sizes):
    """num_instances fixed-seed profiles per size (shared across suites)."""
    n = config.NUM_QUICK_INSTANCES if quick else config.NUM_INSTANCES
    key = (n, tuple(sizes))
    if key not in _instance_cache:
        _instance_cache[key] = {
            params: [generate_profile(num_cands, num_voters, seed=config.SEED + i)
                     for i in range(n)]
            for params, num_cands, num_voters in sizes
        }
    return _instance_cache[key]


def method_variants(entry):
    algorithms = entry.get("algorithms")
    if algorithms:
        return [(f"{entry['name']} ({alg})", {"algorithm": alg})
                for alg in algorithms]
    return [(entry["name"], {})]


def warm_up():
    """Trigger the one-time numba compilations before any timing starts."""
    from pref_voting.scoring_methods import plurality, borda
    from pref_voting.iterative_methods import instant_runoff, coombs
    prof = generate_profile(4, 10, seed=config.SEED)
    for vm in (plurality, borda, instant_runoff, coombs):
        vm(prof)
    prof.remove_candidates([0])
    prof.borda_scores()


def get_benchmarks(quick=False, all_methods=False):
    sizes = config.sizes_for(quick, config.VM_SIZES, config.VM_QUICK_COUNT)
    warm_up()
    instances = generate_instances(quick, sizes)

    benchmarks = []
    entries = (config.all_registered_methods() if all_methods
               else config.voting_methods())
    for entry in entries:
        for variant_name, kwargs in method_variants(entry):
            for params, _, _ in sizes:
                benchmarks.append(
                    (SUITE, variant_name, params,
                     [lambda vm=entry["vm"], prof=prof, kw=kwargs: vm(prof, **kw)
                      for prof in instances[params]]))

    return benchmarks
