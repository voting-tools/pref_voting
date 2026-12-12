"""
Prototype pure-NumPy replacements for the numba-jitted helpers, with
correctness checks and head-to-head timings against the originals.

The numba-jitted surface of pref_voting is small:

  profiles.py:        isin, _support, _margin, _num_rank, _borda_score,
                      _find_updated_profile
  voting_method.py:   isin, _num_rank_first, _num_rank_last
  utility_functions:  mixed_rm_utility, shepsle_utility, matthews_utility
  pairwise_profiles:  (imports jit but never uses it)

Run:  python benchmarks/numba_alternatives.py
"""

import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_utils import time_callable, format_time

from pref_voting.generate_profiles import generate_profile
from pref_voting.profiles import (
    _support, _num_rank, _borda_score, _find_updated_profile,
)
from pref_voting.voting_method import _num_rank_first, _num_rank_last


# ---------------------------------------------------------------------------
# Pure NumPy replacements
# ---------------------------------------------------------------------------

def support_np(ranks, rcounts, c1, c2):
    """Number of voters ranking c1 above c2 (drop-in for _support)."""
    return int(np.sum((ranks[:, c1] < ranks[:, c2]) * rcounts))


def tally_np(ranks, rcounts):
    """The full support matrix at once (replaces the C^2 loop of _support
    calls in Profile.__init__)."""
    less = ranks[:, :, None] < ranks[:, None, :]  # voters x cands x cands
    return np.einsum("v,vij->ij", rcounts, less)


def num_rank_np(rankings, rcounts, cand, level):
    """Drop-in for _num_rank (the jitted original is already vectorized
    numpy; only the decorator goes away)."""
    return np.sum((rankings[:, level - 1] == cand) * rcounts)


def borda_score_np(rankings, rcounts, num_cands, cand):
    """Drop-in for _borda_score, without the per-level Python loop."""
    is_cand = rankings == cand                # voters x cands, one True per row
    level_of_cand = is_cand.argmax(axis=1)    # 0-indexed position of cand
    return int(np.sum((num_cands - 1 - level_of_cand) * rcounts))


def _keep_mask(rankings, cands_to_ignore, num_cands):
    """Boolean voters x positions mask of the non-ignored entries.

    Uses a candidate-indexed lookup table instead of np.isin, which is
    several times faster since candidates are integers 0..num_cands-1.
    """
    ignore_mask = np.zeros(num_cands, dtype=bool)
    ignore_mask[cands_to_ignore] = True
    return ~ignore_mask[rankings]


def find_updated_profile_np(rankings, cands_to_ignore, num_cands):
    """Drop-in for _find_updated_profile: remove the ignored candidates
    from every ranking, preserving order."""
    keep = _keep_mask(rankings, cands_to_ignore, num_cands)
    return rankings[keep].reshape(
        rankings.shape[0], num_cands - cands_to_ignore.shape[0])


def num_rank_first_np(rankings, rcounts, cands_to_ignore, cand, num_cands=None):
    """Drop-in for _num_rank_first."""
    num_cands = rankings.shape[1] if num_cands is None else num_cands
    keep = _keep_mask(rankings, cands_to_ignore, num_cands)
    top = rankings[np.arange(rankings.shape[0]), keep.argmax(axis=1)]
    return np.sum((top == cand) * rcounts)


def num_rank_last_np(rankings, rcounts, cands_to_ignore, cand, num_cands=None):
    """Drop-in for _num_rank_last."""
    num_cands = rankings.shape[1] if num_cands is None else num_cands
    keep = _keep_mask(rankings, cands_to_ignore, num_cands)
    last = rankings.shape[1] - 1 - keep[:, ::-1].argmax(axis=1)
    bottom = rankings[np.arange(rankings.shape[0]), last]
    return np.sum((bottom == cand) * rcounts)


def plurality_scores_np(rankings, rcounts, cands_to_ignore, num_cands):
    """All plurality scores (ignoring some candidates) in ONE pass.

    The IRV/Coombs call sites call _num_rank_first once per candidate per
    elimination round; computing all scores at once is the right API and
    beats the per-candidate numba loop (4x faster at 20 cands, 5001 voters).
    """
    keep = _keep_mask(rankings, cands_to_ignore, num_cands)
    top = rankings[np.arange(rankings.shape[0]), keep.argmax(axis=1)]
    return np.bincount(top, weights=rcounts, minlength=num_cands)


# ---------------------------------------------------------------------------
# Correctness + timing
# ---------------------------------------------------------------------------

SIZES = [("5c-101v", 5, 101), ("10c-1001v", 10, 1001), ("20c-5001v", 20, 5001)]


def compare(name, params, fn_old, fn_new):
    old = fn_old()
    new = fn_new()
    assert np.array_equal(np.asarray(old), np.asarray(new)), \
        f"MISMATCH in {name} [{params}]: {old!r} != {new!r}"
    t_old = time_callable(fn_old, repeat=5, min_time=0.05)[1]
    t_new = time_callable(fn_new, repeat=5, min_time=0.05)[1]
    ratio = t_new / t_old
    verdict = "numpy FASTER" if ratio < 0.95 else ("numpy slower" if ratio > 1.05 else "same")
    print(f"| {name} [{params}] | {format_time(t_old)} | {format_time(t_new)} "
          f"| {ratio:.2f}x | {verdict} |")


def main():
    print("| function | numba (median) | numpy (median) | numpy/numba | verdict |")
    print("|---|---|---|---|---|")

    for params, num_cands, num_voters in SIZES:
        prof = generate_profile(num_cands, num_voters, seed=42)
        ranks = prof._ranks
        rankings = prof._rankings
        rcounts = prof._rcounts
        ignore = np.array(range(num_cands // 2), dtype=rankings.dtype)
        cand = num_cands - 1  # candidate not in `ignore`

        compare("_support (single pair)", params,
                lambda: _support(ranks, rcounts, 0, 1),
                lambda: support_np(ranks, rcounts, 0, 1))

        compare("full tally (Profile init)", params,
                lambda: np.array([[_support(ranks, rcounts, c1, c2)
                                   for c2 in range(num_cands)]
                                  for c1 in range(num_cands)]),
                lambda: tally_np(ranks, rcounts))

        compare("_num_rank", params,
                lambda: _num_rank(rankings, rcounts, cand, 1),
                lambda: num_rank_np(rankings, rcounts, cand, 1))

        compare("_borda_score", params,
                lambda: _borda_score(rankings, rcounts, num_cands, cand),
                lambda: borda_score_np(rankings, rcounts, num_cands, cand))

        compare("_find_updated_profile", params,
                lambda: _find_updated_profile(rankings, ignore, num_cands),
                lambda: find_updated_profile_np(rankings, ignore, num_cands))

        compare("_num_rank_first", params,
                lambda: _num_rank_first(rankings, rcounts, ignore, cand),
                lambda: num_rank_first_np(rankings, rcounts, ignore, cand))

        compare("_num_rank_last", params,
                lambda: _num_rank_last(rankings, rcounts, ignore, cand),
                lambda: num_rank_last_np(rankings, rcounts, ignore, cand))

        remaining = [c for c in range(num_cands) if c not in set(ignore.tolist())]
        compare("plurality scores, all cands (IRV round)", params,
                lambda: np.array([_num_rank_first(rankings, rcounts, ignore, c)
                                  for c in remaining]),
                lambda: plurality_scores_np(rankings, rcounts, ignore,
                                            num_cands)[remaining].astype(int))

    print("\nAll correctness checks passed.")


if __name__ == "__main__":
    main()
