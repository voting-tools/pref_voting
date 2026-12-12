"""
Benchmarks for ProfileWithTies operations.

ProfileWithTies is pure Python (the support matrix is memoized in the
constructor), so construction is expected to dominate.  We benchmark both
linear-order profiles converted to ProfileWithTies and truncated profiles.
(Voting methods running on a ProfileWithTies are benchmarked separately
in the vms-with-ties / vms-truncated suites.)

Sizes come from config.PWT_SIZES.  To add an operation, append a
(name, lambda) pair in pwt_operations().
"""

from pref_voting.generate_profiles import generate_profile
from pref_voting.profiles_with_ties import ProfileWithTies

import config

SUITE = "profiles-with-ties"


def pwt_operations(lin_prof, prof, rmaps, rcounts, cands_to_remove):
    """The ProfileWithTies operations to benchmark, as (name, callable) pairs."""
    return [
        ("ProfileWithTies construction",
         lambda: ProfileWithTies(rmaps, rcounts=rcounts)),
        ("Profile -> ProfileWithTies", lambda: lin_prof.to_profile_with_ties()),
        ("support", lambda: prof.support(0, 1)),
        ("margin", lambda: prof.margin(0, 1)),
        ("margin_matrix", lambda: prof.margin_matrix),
        ("strength_matrix", lambda: prof.strength_matrix()),
        ("plurality_scores", lambda: prof.plurality_scores()),
        ("borda_scores", lambda: prof.borda_scores()),
        ("copeland_scores", lambda: prof.copeland_scores()),
        ("majority_prefers", lambda: prof.majority_prefers(0, 1)),
        ("condorcet_winner", lambda: prof.condorcet_winner()),
        ("condorcet_loser", lambda: prof.condorcet_loser()),
        ("weak_condorcet_winner", lambda: prof.weak_condorcet_winner()),
        ("dominators", lambda: prof.dominators(0)),
        ("dominates", lambda: prof.dominates(0)),
        ("cycles", lambda: prof.cycles()),
        ("is_uniquely_weighted", lambda: prof.is_uniquely_weighted()),
        ("tops_scores", lambda: prof.tops_scores()),
        ("anonymize", lambda: prof.anonymize()),
        ("remove_candidates (half)", lambda: prof.remove_candidates(cands_to_remove)),
        ("to_linear_profile", lambda: prof.to_linear_profile()),
        ("margin_graph", lambda: prof.margin_graph()),
        ("majority_graph", lambda: prof.majority_graph()),
        ("support_graph", lambda: prof.support_graph()),
        ("use_extended_strict_preference",
         lambda: prof.use_extended_strict_preference()),
    ]


def get_benchmarks(quick=False):
    benchmarks = []

    for params, num_cands, num_voters in config.sizes_for(quick, config.PWT_SIZES):
        lin_prof = generate_profile(num_cands, num_voters, seed=config.SEED)
        prof = lin_prof.to_profile_with_ties()
        rmaps = [r.rmap for r in prof._rankings]
        rcounts = list(prof.rcounts)
        cands_to_remove = prof.candidates[: num_cands // 2]

        for name, fn in pwt_operations(lin_prof, prof, rmaps, rcounts, cands_to_remove):
            benchmarks.append((SUITE, name, params, fn))

        # truncated profiles (rankings that omit candidates); seeded so
        # every run benchmarks byte-identical inputs
        trunc_prof = lin_prof.randomly_truncate(seed=config.SEED)
        trunc_rmaps = [r.rmap for r in trunc_prof._rankings]
        trunc_rcounts = list(trunc_prof.rcounts)
        benchmarks.extend([
            (SUITE, "construction (truncated)", params,
             lambda rm=trunc_rmaps, rc=trunc_rcounts, cands=trunc_prof.candidates:
                 ProfileWithTies(rm, rcounts=rc, candidates=cands)),
            (SUITE, "margin_matrix (truncated)", params,
             lambda prof=trunc_prof: prof.margin_matrix),
            (SUITE, "add_unranked_candidates (truncated)", params,
             lambda prof=trunc_prof: prof.add_unranked_candidates()),
        ])

    return benchmarks
