"""
Central configuration for the pref_voting benchmark suite.

This is the file to edit:

  * SIZES / PWT_SIZES   -- the (candidates, voters) grid used by every suite
  * VOTING_METHODS      -- add or remove voting methods to benchmark
  * PROBMODELS          -- probability models passed to generate_profile
  * SPATIAL_DIMS        -- dimensions for generate_spatial_profile
  * SEED                -- the seed used to generate every benchmark profile

The bench_*.py modules read everything from here; you should not need to
touch them to change sizes or add a voting method.
"""

SEED = 42

# Per-call timeout in seconds.  Every benchmark runs on every size;
# if a single call takes longer than this, that call is recorded as
# timed out (shown in red in the report) instead of being skipped.
# Override per run with: run_benchmarks.py --timeout <seconds>
TIMEOUT_S = 10.0

# The voting-method suites run each method on NUM_INSTANCES different
# fixed-seed profiles per cell (seeds SEED, SEED+1, ...), so the report
# can show how many sample profiles completed within the timeout
# ("12/20") -- distinguishing methods that are always slow from methods
# that are slow only on unlucky profiles.  CELL_BUDGET_S caps the total
# time spent per cell, so a method that times out on every profile costs
# at most that much wall-clock time.
NUM_INSTANCES = 20
NUM_QUICK_INSTANCES = 5  # instances per cell with --quick
CELL_BUDGET_S = 10.0

# (label, num_candidates, num_voters).  Used by profile-ops and
# generators.  Labels appear as table columns in the report, so keep them
# short.  Add or change entries freely; --quick uses the first
# NUM_QUICK_SIZES entries.
SIZES = [
    ("5c-101v", 5, 101),
    ("10c-1001v", 10, 1001),
    ("20c-5001v", 20, 5001),
]

# Sizes for the voting-methods and probabilistic-methods suites: the full
# grid VM_CANDS x VM_VOTERS.  Voter counts come in even/odd pairs: with an
# even number of voters, tied margins and missing Condorcet winners are
# possible, which sends many methods down different (often much slower)
# code paths.  The odd-voter column right next to it isolates exactly that
# effect.  The report shows one candidate count (or one voter count) at a
# time, selectable above the table.
VM_CANDS = [3, 4, 5, 10, 20]
VM_VOTERS = [10, 11, 100, 101, 10000, 10001]
VM_SIZES = [(f"{c}c-{v}v", c, v) for c in VM_CANDS for v in VM_VOTERS]

# The ProfileWithTies suites use the same full grid as the voting-method
# suites (slow cells are protected by the timeout).
PWT_SIZES = VM_SIZES

NUM_QUICK_SIZES = 2   # how many sizes --quick keeps (SIZES)
VM_QUICK_COUNT = 6    # --quick keeps the first candidate count's columns


def voting_methods():
    """The voting methods benchmarked by the voting-methods suite.

    Each entry is a dict:
        name       -- display name (rows in the report)
        vm         -- the voting method (callable taking a Profile)
        algorithms -- optional list of values for the method's `algorithm`
                      keyword.  One benchmark row is created per algorithm,
                      named "<name> (<algorithm>)", so the algorithms can be
                      compared directly.  List the method's default first.

    Every method/algorithm runs on every size; a single call that takes
    longer than TIMEOUT_S (e.g., a worst-case-exponential algorithm on a
    large profile) is reported as timed out rather than skipped.

    To add a method, import it and append an entry.
    """
    from pref_voting.scoring_methods import plurality, borda
    from pref_voting.iterative_methods import (
        instant_runoff, coombs, strict_nanson, weak_nanson,
    )
    from pref_voting.margin_based_methods import (
        minimax, split_cycle, beat_path, ranked_pairs, MWSL, stable_voting,
    )
    from pref_voting.other_methods import kemeny_young
    from pref_voting.c1_methods import copeland

    return [
        {"name": "Plurality", "vm": plurality},
        {"name": "Borda", "vm": borda,
         "algorithms": ["positional", "marginal"]},
        {"name": "Instant Runoff (IRV)", "vm": instant_runoff,
         "algorithms": ["basic", "recursive"]},
        {"name": "Coombs", "vm": coombs},
        {"name": "Strict Nanson", "vm": strict_nanson},
        {"name": "Weak Nanson", "vm": weak_nanson},
        {"name": "Minimax", "vm": minimax},
        # split_cycle also has 'basic_parallel' (multiprocessing); add it
        # here if you want to benchmark it.
        {"name": "Split Cycle", "vm": split_cycle,
         "algorithms": ["basic", "floyd_warshall"]},
        {"name": "Beat Path", "vm": beat_path,
         "algorithms": ["floyd_warshall", "basic", "schwartz_sequential_dropping"]},
        {"name": "MWSL", "vm": MWSL},
        {"name": "Copeland", "vm": copeland},
        {"name": "Stable Voting", "vm": stable_voting,
         "algorithms": ["with_condorcet_check_and_early_termination",
                        "with_condorcet_check",
                        "with_early_termination",
                        "basic"]},
        # worst-case exponential; expected to time out on larger profiles
        {"name": "Ranked Pairs", "vm": ranked_pairs,
         "algorithms": ["basic", "from_stacks"]},
        # factorial in the number of candidates; expected to time out
        # beyond ~10 candidates
        {"name": "Kemeny-Young", "vm": kemeny_young,
         "algorithms": ["marginal", "Kendall tau"]},
    ]


def all_registered_methods():
    """Every registered voting method that accepts a Profile.

    Used by run_benchmarks.py --all-methods.  Returns the curated entries
    from voting_methods() first (keeping their algorithm variants), then
    every other Profile-compatible method from the registry in alphabetical
    order, run with its default settings.  Methods that are too slow simply
    hit the TIMEOUT_S timeout.
    """
    from pref_voting.voting_methods_registry import voting_methods as registry
    from pref_voting.voting_method_properties import ElectionTypes

    entries = voting_methods()
    curated_vms = {id(e["vm"]) for e in entries}
    for name in sorted(registry.methods):
        details = registry.methods[name]
        if ElectionTypes.PROFILE not in details["election_types"]:
            continue
        if id(details["method"]) in curated_vms:
            continue
        entries.append({"name": name, "vm": details["method"]})
    return entries


def pwt_voting_methods(all_methods=False):
    """The voting methods benchmarked on ProfileWithTies (linear and
    truncated): the entries from voting_methods() / the registry that are
    registered as accepting a ProfileWithTies.

    With all_methods=True, also includes every other registered method
    accepting ProfileWithTies (e.g., Approval IRV, Split IRV), run with
    default settings.
    """
    from pref_voting.voting_method_properties import ElectionTypes

    def accepts_pwt(vm):
        return ElectionTypes.PROFILE_WITH_TIES in (getattr(vm, "input_types", None) or [])

    entries = [e for e in voting_methods() if accepts_pwt(e["vm"])]
    if all_methods:
        from pref_voting.voting_methods_registry import voting_methods as registry
        curated_vms = {id(e["vm"]) for e in entries}
        for name in sorted(registry.methods):
            details = registry.methods[name]
            if (ElectionTypes.PROFILE_WITH_TIES in details["election_types"]
                    and id(details["method"]) not in curated_vms):
                entries.append({"name": name, "vm": details["method"]})
    return entries


def probabilistic_methods():
    """All probabilistic voting methods (ProbVotingMethod instances) in
    pref_voting.probabilistic_methods, discovered automatically.  Each
    returns a probability distribution over candidates."""
    import inspect
    import pref_voting.probabilistic_methods as pm
    from pref_voting.prob_voting_method import ProbVotingMethod

    found = inspect.getmembers(pm, lambda m: isinstance(m, ProbVotingMethod))
    return [{"name": obj.name, "vm": obj}
            for _, obj in sorted(found, key=lambda kv: kv[1].name)]


# Probability models for the generators suite: (display name, kwargs
# passed to generate_profile in addition to num_candidates/num_voters/seed).
PROBMODELS = [
    ("IC", {}),
    ("IAC", {"probmodel": "IAC"}),
    ("MALLOWS phi=0.8", {"probmodel": "MALLOWS", "phi": 0.8}),
    ("URN alpha=10", {"probmodel": "URN", "alpha": 10}),
]

# Dimensions for generate_spatial_profile.
SPATIAL_DIMS = [2, 4]


def sizes_for(quick, sizes=None, quick_count=None):
    """The size grid to use for a run (helper for the bench modules)."""
    sizes = SIZES if sizes is None else sizes
    quick_count = NUM_QUICK_SIZES if quick_count is None else quick_count
    return sizes[:quick_count] if quick else sizes


# ---------------------------------------------------------------------------
# End-to-end experiment workloads (timed like everything else): realistic
# research tasks that chain many pref_voting functions together, so the
# numba / no-numba comparison reflects whole-experiment speed.
# ---------------------------------------------------------------------------

EXPERIMENT_CANDS = [3, 4, 5, 10]
EXPERIMENT_VOTERS = [100, 101, 10000, 10001]
EXPERIMENT_SPATIAL_DIMS = 2


def experiment_methods():
    """The voting methods used in the Condorcet-efficiency experiment."""
    from pref_voting.scoring_methods import plurality, borda
    from pref_voting.iterative_methods import instant_runoff, coombs, weak_nanson
    from pref_voting.margin_based_methods import minimax, split_cycle, beat_path, MWSL
    from pref_voting.c1_methods import copeland

    return [
        {"name": "Plurality", "vm": plurality},
        {"name": "Borda", "vm": borda},
        {"name": "Instant Runoff (IRV)", "vm": instant_runoff},
        {"name": "Coombs", "vm": coombs},
        {"name": "Weak Nanson", "vm": weak_nanson},
        {"name": "Minimax", "vm": minimax},
        {"name": "Split Cycle", "vm": split_cycle},
        {"name": "Beat Path", "vm": beat_path},
        {"name": "MWSL", "vm": MWSL},
        {"name": "Copeland", "vm": copeland},
    ]


def experiment_pwt_methods():
    """The subset of experiment_methods() accepting a ProfileWithTies (used
    by the utilitarian experiment, which ends in a ProfileWithTies)."""
    from pref_voting.voting_method_properties import ElectionTypes
    return [e for e in experiment_methods()
            if ElectionTypes.PROFILE_WITH_TIES in (getattr(e["vm"], "input_types", None) or [])]


# ---------------------------------------------------------------------------
# SWF / grade / utility method suites
# ---------------------------------------------------------------------------

# Grade and utility profiles are dict/function-backed (pure Python), so the
# grids stop at ~1000 voters; the even/odd voter pairs mirror VM_SIZES.
GM_VOTERS = [10, 11, 100, 101, 1000, 1001]
GM_SIZES = [(f"{c}c-{v}v", c, v) for c in VM_CANDS for v in GM_VOTERS]
UM_SIZES = GM_SIZES

# Number of distinct grades for the six-grade profiles (STAR-style 0..5).
NUM_GRADES = 6


def swf_methods():
    """Social welfare functions that take a Profile (ranking output).

    Discovered from the modules that define SWFs; score_ranking runs with
    its default score function."""
    from pref_voting.scoring_methods import (
        plurality_ranking, borda_ranking, anti_plurality_ranking, score_ranking)
    from pref_voting.iterative_methods import instant_runoff_ranking
    from pref_voting.c1_methods import copeland_ranking
    from pref_voting.other_methods import bradley_terry_ranking

    return [
        {"name": "Plurality ranking", "swf": plurality_ranking},
        {"name": "Borda ranking", "swf": borda_ranking},
        {"name": "Anti-Plurality ranking", "swf": anti_plurality_ranking},
        {"name": "Score ranking (default score)", "swf": score_ranking},
        {"name": "Instant Runoff ranking", "swf": instant_runoff_ranking},
        {"name": "Copeland ranking", "swf": copeland_ranking},
        {"name": "Bradley-Terry ranking", "swf": bradley_terry_ranking},
    ]


def utility_methods():
    """Utility methods (winners) and utility SWFs (rankings), all taking a
    UtilityProfile."""
    import inspect
    import pref_voting.utility_methods as um
    from pref_voting.voting_method import VotingMethod
    from pref_voting.social_welfare_function import SocialWelfareFunction

    vms = inspect.getmembers(um, lambda m: isinstance(m, VotingMethod))
    swfs = inspect.getmembers(um, lambda m: isinstance(m, SocialWelfareFunction))
    # the SWFs share display names with their winner-method counterparts,
    # so tag them to keep benchmark keys unique
    return ([{"name": obj.name, "vm": obj} for _, obj in sorted(vms, key=lambda kv: kv[1].name)]
            + [{"name": f"{obj.name} (ranking)", "vm": obj}
               for _, obj in sorted(swfs, key=lambda kv: kv[1].name)])


def grade_methods():
    """Grade methods, each with the kind of GradeProfile it requires:
    'binary' (grades {0,1}), 'tri' ({-1,0,1}), 'six' (0..5), or
    'cumulative' (0..5, ballots summing to 5)."""
    from pref_voting.grade_methods import (
        score_voting, approval, dis_and_approval, cumulative_voting, star,
        majority_judgement)

    return [
        {"name": "Approval", "vm": approval, "profile_kind": "binary"},
        {"name": "Dis&Approval", "vm": dis_and_approval, "profile_kind": "tri"},
        {"name": "Score Voting", "vm": score_voting, "profile_kind": "six"},
        {"name": "STAR", "vm": star, "profile_kind": "six"},
        {"name": "Majority Judgement", "vm": majority_judgement, "profile_kind": "six"},
        {"name": "Cumulative Voting", "vm": cumulative_voting, "profile_kind": "cumulative"},
    ]
