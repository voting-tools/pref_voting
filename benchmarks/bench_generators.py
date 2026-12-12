"""
Benchmarks for profile generation:

  * generate_profile under the probability models in config.PROBMODELS
  * generate_spatial_profile with the dimensions in config.SPATIAL_DIMS
  * generate_utility_profile_uniform / _normal
  * spatial profile -> utility profile -> ranking profile pipeline
  * Profile.randomly_truncate (truncated-profile generation)

Sizes come from config.SIZES.  Generators without a seed parameter draw
from numpy's global RNG, so np.random.seed is called first — every run
generates byte-identical profiles.
"""

import numpy as np

from pref_voting.generate_profiles import generate_profile
from pref_voting.generate_spatial_profiles import generate_spatial_profile
from pref_voting.generate_utility_profiles import (
    generate_utility_profile_normal,
    generate_utility_profile_uniform,
)

import config

SUITE = "generators"


def _seeded(fn):
    """Run fn after reseeding numpy's global RNG (for generators without
    a seed parameter), so timed calls are deterministic."""
    np.random.seed(config.SEED)
    return fn()


def get_benchmarks(quick=False, sizes=None):
    benchmarks = []

    for params, num_cands, num_voters in config.sizes_for(quick, sizes):
        for model_name, kwargs in config.PROBMODELS:
            benchmarks.append(
                (SUITE, f"generate_profile ({model_name})", params,
                 lambda nc=num_cands, nv=num_voters, kw=kwargs:
                     generate_profile(nc, nv, seed=config.SEED, **kw)))

        for dims in config.SPATIAL_DIMS:
            benchmarks.append(
                (SUITE, f"generate_spatial_profile ({dims} dims)", params,
                 lambda nc=num_cands, nv=num_voters, d=dims:
                     _seeded(lambda: generate_spatial_profile(nc, nv, d))))

        benchmarks.extend([
            (SUITE, "generate_utility_profile (uniform)", params,
             lambda nc=num_cands, nv=num_voters:
                 _seeded(lambda: generate_utility_profile_uniform(nc, nv))),
            (SUITE, "generate_utility_profile (normal)", params,
             lambda nc=num_cands, nv=num_voters:
                 _seeded(lambda: generate_utility_profile_normal(nc, nv))),
        ])

        # truncated-profile generation from a fixed linear profile
        lin_prof = generate_profile(num_cands, num_voters, seed=config.SEED)
        benchmarks.append(
            (SUITE, "randomly_truncate (Profile -> ProfileWithTies)", params,
             lambda p=lin_prof: p.randomly_truncate(seed=config.SEED)))

        # spatial profile -> utility profile -> ranking profile pipeline.
        # to_ranking_profile() returns a ProfileWithTies (utilities can tie
        # candidates), so it is the "to profile with ties" stage.
        dims = config.SPATIAL_DIMS[0]
        sp = _seeded(lambda: generate_spatial_profile(num_cands, num_voters, dims))
        up = sp.to_utility_profile()
        benchmarks.extend([
            (SUITE, "spatial -> utility profile", params,
             lambda sp=sp: sp.to_utility_profile()),
            (SUITE, "utility -> ranking profile (ProfileWithTies)", params,
             lambda up=up: up.to_ranking_profile()),
            (SUITE, "pipeline: spatial -> utility -> ProfileWithTies", params,
             lambda nc=num_cands, nv=num_voters, d=dims:
                 _seeded(lambda: generate_spatial_profile(nc, nv, d)
                         .to_utility_profile()
                         .to_ranking_profile())),
        ])

    return benchmarks
