"""
Benchmarks for social welfare functions (SWFs) on Profiles: every SWF in
config.swf_methods(), run on NUM_INSTANCES fixed-seed profiles per cell,
exactly like the voting-methods suite.
"""

import config
from pref_voting.generate_profiles import generate_profile

SUITE = "swf-methods"

_instance_cache = {}


def generate_instances(quick, sizes):
    n = config.NUM_QUICK_INSTANCES if quick else config.NUM_INSTANCES
    key = (n, tuple(sizes))
    if key not in _instance_cache:
        _instance_cache[key] = {
            params: [generate_profile(num_cands, num_voters, seed=config.SEED + i)
                     for i in range(n)]
            for params, num_cands, num_voters in sizes
        }
    return _instance_cache[key]


def get_benchmarks(quick=False):
    sizes = config.sizes_for(quick, config.VM_SIZES, config.VM_QUICK_COUNT)
    instances = generate_instances(quick, sizes)

    benchmarks = []
    for entry in config.swf_methods():
        for params, _, _ in sizes:
            benchmarks.append(
                (SUITE, entry["name"], params,
                 [lambda swf=entry["swf"], prof=prof: swf(prof)
                  for prof in instances[params]]))
    return benchmarks
