"""
Benchmarks for grade methods on GradeProfiles: everything in
config.grade_methods(), run on NUM_INSTANCES fixed-seed grade profiles per
cell.  Each method gets the kind of profile it requires (approval needs
grades {0,1}, dis&approval {-1,0,1}, STAR/score/majority-judgement 0..5,
cumulative voting ballots summing to 5), all generated from seeded numpy
Generators so the inputs are byte-identical across runs.

Also times GradeProfile construction itself (dict-backed, pure Python).
"""

import numpy as np

import config
from pref_voting.grade_profiles import GradeProfile

SUITE = "grade-methods"

_instance_cache = {}


def _make_grade_profile(kind, num_cands, num_voters, seed):
    rng = np.random.default_rng(seed)
    cands = list(range(num_cands))
    if kind == "binary":
        grades = [0, 1]
        gm = rng.integers(0, 2, size=(num_voters, num_cands))
    elif kind == "tri":
        grades = [-1, 0, 1]
        gm = rng.integers(-1, 2, size=(num_voters, num_cands))
    elif kind == "six":
        grades = list(range(config.NUM_GRADES))
        gm = rng.integers(0, config.NUM_GRADES, size=(num_voters, num_cands))
    elif kind == "cumulative":
        # each ballot distributes exactly 5 points over the candidates
        # (multinomial cells are bounded by the total, so grades stay in 0..5)
        grades = list(range(config.NUM_GRADES))
        gm = rng.multinomial(config.NUM_GRADES - 1,
                             [1 / num_cands] * num_cands, size=num_voters)
    else:
        raise ValueError(kind)
    grade_maps = [{c: int(row[c]) for c in cands} for row in gm]
    return {"grade_maps": grade_maps, "grades": grades, "candidates": cands}


def generate_instances(quick, sizes):
    n = config.NUM_QUICK_INSTANCES if quick else config.NUM_INSTANCES
    key = (n, tuple(sizes))
    if key not in _instance_cache:
        instances = {}
        for params, num_cands, num_voters in sizes:
            per_kind = {}
            for kind in ("binary", "tri", "six", "cumulative"):
                per_kind[kind] = [
                    GradeProfile(**_make_grade_profile(kind, num_cands,
                                                       num_voters,
                                                       config.SEED + i))
                    for i in range(n)
                ]
            instances[params] = per_kind
        _instance_cache[key] = instances
    return _instance_cache[key]


def get_benchmarks(quick=False):
    sizes = config.sizes_for(quick, config.GM_SIZES, config.VM_QUICK_COUNT)
    instances = generate_instances(quick, sizes)

    benchmarks = []
    for entry in config.grade_methods():
        kind = entry["profile_kind"]
        for params, _, _ in sizes:
            benchmarks.append(
                (SUITE, entry["name"], params,
                 [lambda vm=entry["vm"], prof=prof: vm(prof)
                  for prof in instances[params][kind]]))

    # construction of the six-grade profile, timed on the first instance's raw data
    for params, num_cands, num_voters in sizes:
        raw = _make_grade_profile("six", num_cands, num_voters, config.SEED)
        benchmarks.append(
            (SUITE, "GradeProfile construction (6 grades)", params,
             lambda raw=raw: GradeProfile(**raw)))
    return benchmarks
