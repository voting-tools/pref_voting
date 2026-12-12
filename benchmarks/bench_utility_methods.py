"""
Benchmarks for utility methods and utility SWFs on UtilityProfiles:
everything in config.utility_methods(), run on NUM_INSTANCES fixed-seed
uniform utility profiles per cell.

generate_utility_profile_uniform has no seed parameter but draws from
numpy's global RNG, so each instance is generated after np.random.seed
(verified deterministic), keeping the inputs byte-identical across runs.
"""

import numpy as np

import config
from pref_voting.generate_utility_profiles import generate_utility_profile_uniform

SUITE = "utility-methods"

_instance_cache = {}


def generate_instances(quick, sizes):
    n = config.NUM_QUICK_INSTANCES if quick else config.NUM_INSTANCES
    key = (n, tuple(sizes))
    if key not in _instance_cache:
        instances = {}
        for params, num_cands, num_voters in sizes:
            profs = []
            for i in range(n):
                np.random.seed(config.SEED + i)
                profs.append(generate_utility_profile_uniform(num_cands, num_voters))
            instances[params] = profs
        _instance_cache[key] = instances
    return _instance_cache[key]


def get_benchmarks(quick=False):
    sizes = config.sizes_for(quick, config.UM_SIZES, config.VM_QUICK_COUNT)
    instances = generate_instances(quick, sizes)

    benchmarks = []
    for entry in config.utility_methods():
        for params, _, _ in sizes:
            benchmarks.append(
                (SUITE, entry["name"], params,
                 [lambda vm=entry["vm"], prof=prof: vm(prof)
                  for prof in instances[params]]))
    return benchmarks
