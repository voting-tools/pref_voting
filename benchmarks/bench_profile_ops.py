"""
Benchmarks for basic Profile operations.

Covers the operations backed by the numba-compiled helpers in
pref_voting/profiles.py (_support, _margin, _num_rank, _borda_score,
_find_updated_profile) as well as the common derived queries.

Profile sizes come from config.VM_SIZES (the full grid).  To add an operation, append a
(name, lambda) pair to the list in profile_operations().
"""

from pref_voting.generate_profiles import generate_profile
from pref_voting.profiles import Profile

import config

SUITE = "profile-ops"


def profile_operations(prof, rankings, rcounts, cands_to_remove):
    """The Profile operations to benchmark, as (name, callable) pairs."""
    return [
        ("Profile construction", lambda: Profile(rankings, rcounts=rcounts)),
        ("support", lambda: prof.support(0, 1)),
        ("margin", lambda: prof.margin(0, 1)),
        ("margin_matrix", lambda: prof.margin_matrix),
        ("strength_matrix", lambda: prof.strength_matrix()),
        ("majority_prefers", lambda: prof.majority_prefers(0, 1)),
        ("plurality_scores", lambda: prof.plurality_scores()),
        ("borda_scores", lambda: prof.borda_scores()),
        ("copeland_scores", lambda: prof.copeland_scores()),
        ("num_rank", lambda: prof.num_rank(0, 1)),
        ("condorcet_winner", lambda: prof.condorcet_winner()),
        ("condorcet_loser", lambda: prof.condorcet_loser()),
        ("weak_condorcet_winner", lambda: prof.weak_condorcet_winner()),
        ("dominators", lambda: prof.dominators(0)),
        ("dominates", lambda: prof.dominates(0)),
        ("cycles", lambda: prof.cycles()),
        ("is_uniquely_weighted", lambda: prof.is_uniquely_weighted()),
        ("remove_candidates (half)", lambda: prof.remove_candidates(cands_to_remove)),
        ("anonymize", lambda: prof.anonymize()),
        ("apply_cand_permutation (reverse)",
         lambda: prof.apply_cand_permutation(
             {c: prof.num_cands - 1 - c for c in prof.candidates})),
        ("randomly_truncate", lambda: prof.randomly_truncate(seed=config.SEED)),
        ("to_profile_with_ties", lambda: prof.to_profile_with_ties()),
        ("to_utility_profile (seeded)", lambda: prof.to_utility_profile(seed=config.SEED)),
        ("margin_graph", lambda: prof.margin_graph()),
        ("majority_graph", lambda: prof.majority_graph()),
        ("support_graph", lambda: prof.support_graph()),
    ]


def get_benchmarks(quick=False):
    benchmarks = []
    for params, num_cands, num_voters in config.sizes_for(quick, config.VM_SIZES, config.VM_QUICK_COUNT):
        prof = generate_profile(num_cands, num_voters, seed=config.SEED)
        rankings = [list(r) for r in prof._rankings]
        rcounts = list(prof._rcounts)
        cands_to_remove = list(range(num_cands // 2))

        for name, fn in profile_operations(prof, rankings, rcounts, cands_to_remove):
            benchmarks.append((SUITE, name, params, fn))

    return benchmarks
