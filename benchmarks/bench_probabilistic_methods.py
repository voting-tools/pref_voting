"""
Benchmarks for probabilistic voting methods (each returns a probability
distribution over candidates rather than a set of winners).

The methods are discovered automatically from
pref_voting.probabilistic_methods (config.probabilistic_methods) and run
on the same fixed-seed impartial-culture profiles as the voting-methods
suite.
"""

from pref_voting.generate_profiles import generate_profile

import config

SUITE = "probabilistic-methods"


def get_benchmarks(quick=False):
    from bench_voting_methods import generate_instances

    sizes = config.sizes_for(quick, config.VM_SIZES, config.VM_QUICK_COUNT)
    instances = generate_instances(quick, sizes)

    benchmarks = []
    for entry in config.probabilistic_methods():
        for params, _, _ in sizes:
            benchmarks.append(
                (SUITE, entry["name"], params,
                 [lambda vm=entry["vm"], prof=prof: vm(prof)
                  for prof in instances[params]]))

    return benchmarks
