"""
Worker process for the method-suite sweep: runs every method of one suite
on ONE size column, emitting one JSON line per cell as it finishes.

Protocol (stdout, one JSON object per line):
    {"start": "<variant name>"}                    -- about to run this cell
    {"done": "<variant name>", ...result fields}   -- cell finished

The parent (run_method_sweep.py) watches the stream with a wall-clock
deadline per cell; if a method gets stuck inside C code (where SIGALRM
cannot interrupt), the parent kills this worker and restarts it with the
hung method added to the skip list.  Run via:

    python cell_worker.py --suite voting-methods --size 10c-100v --all-methods
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark_utils import time_instances


def emit(obj):
    print(json.dumps(obj), flush=True)


def build_profiles(suite, size_entry, n):
    from pref_voting.generate_profiles import generate_profile

    _, num_cands, num_voters = size_entry
    lin = [generate_profile(num_cands, num_voters, seed=config.SEED + i)
           for i in range(n)]
    if suite in ("voting-methods", "probabilistic-methods"):
        return lin
    if suite == "vms-with-ties":
        return [p.to_profile_with_ties() for p in lin]
    if suite == "vms-truncated":
        import numpy as np
        np.random.seed(config.SEED)
        return [p.randomly_truncate() for p in lin]
    raise ValueError(suite)


def get_entries(suite, all_methods):
    if suite == "voting-methods":
        return (config.all_registered_methods() if all_methods
                else config.voting_methods())
    if suite in ("vms-with-ties", "vms-truncated"):
        return config.pwt_voting_methods(all_methods)
    if suite == "probabilistic-methods":
        return config.probabilistic_methods()
    raise ValueError(suite)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--size", required=True, help="size label, e.g. 10c-100v")
    parser.add_argument("--all-methods", action="store_true")
    parser.add_argument("--num-instances", type=int, default=None)
    parser.add_argument("--skip", default=None,
                        help="file with one variant name per line to skip")
    args = parser.parse_args()

    sizes = config.VM_SIZES if args.suite in (
        "voting-methods", "probabilistic-methods") else config.PWT_SIZES
    size_entry = next((s for s in sizes if s[0] == args.size), None)
    if size_entry is None:
        raise SystemExit(f"unknown size {args.size!r} for suite {args.suite}")

    skip = set()
    if args.skip and os.path.exists(args.skip):
        with open(args.skip) as f:
            skip = {line.rstrip("\n") for line in f if line.strip()}

    n = args.num_instances or config.NUM_INSTANCES
    profiles = build_profiles(args.suite, size_entry, n)

    from bench_voting_methods import method_variants, warm_up
    if args.suite != "probabilistic-methods":
        warm_up()

    for entry in get_entries(args.suite, args.all_methods):
        for variant_name, kwargs in method_variants(entry):
            if variant_name in skip:
                continue
            emit({"start": variant_name})
            fns = [lambda vm=entry["vm"], prof=prof, kw=kwargs: vm(prof, **kw)
                   for prof in profiles]
            try:
                times, attempted, error = time_instances(
                    fns, timeout=config.TIMEOUT_S, budget=config.CELL_BUDGET_S)
            except Exception as e:
                emit({"done": variant_name, "error": f"{type(e).__name__}: {e}"})
                continue
            if times:
                import statistics
                emit({"done": variant_name,
                      "min_s": min(times),
                      "median_s": statistics.median(times),
                      "mean_s": statistics.fmean(times),
                      "stdev_s": statistics.stdev(times) if len(times) > 1 else 0.0,
                      "repeat": len(times), "number": 1, "timed_out": False,
                      "instances_attempted": attempted,
                      "instances_completed": len(times)})
            elif error is not None:
                emit({"done": variant_name, "error": f"{type(error).__name__}: {error}"})
            else:
                emit({"done": variant_name,
                      "min_s": config.TIMEOUT_S, "median_s": config.TIMEOUT_S,
                      "mean_s": config.TIMEOUT_S, "stdev_s": 0.0,
                      "repeat": 0, "number": 1, "timed_out": True,
                      "instances_attempted": attempted, "instances_completed": 0})

    emit({"column_done": args.size})


if __name__ == "__main__":
    main()
