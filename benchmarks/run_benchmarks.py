"""
Run the pref_voting benchmark suite.

Usage (from the repo root):

    python benchmarks/run_benchmarks.py                       # run everything
    python benchmarks/run_benchmarks.py --quick               # smaller sizes, fewer repeats
    python benchmarks/run_benchmarks.py --suite voting-methods
    python benchmarks/run_benchmarks.py --filter borda        # only matching benchmarks
    python benchmarks/run_benchmarks.py --label numba-baseline
    python benchmarks/run_benchmarks.py --compare benchmarks/results/numba-baseline.json

Results are saved as JSON under benchmarks/results/ so runs can be
compared (e.g., before and after replacing numba).

The `coldstart` suite measures, in a fresh subprocess, the cost of
importing pref_voting and of the first call to the JIT-compiled helpers
(numba compilation happens on first use).  These costs are invisible to
the steady-state benchmarks but are a large part of the user experience.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_utils import (
    environment_info,
    format_time,
    load_results,
    merge_results,
    print_comparison,
    print_results_table,
    run_benchmarks,
    save_results,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

COLDSTART_SCRIPT = r"""
import json, time

t0 = time.perf_counter()
import pref_voting.profiles as P
import_time = time.perf_counter() - t0

from pref_voting.generate_profiles import generate_profile
prof = generate_profile(6, 100, seed=42)

t0 = time.perf_counter()
prof.margin(0, 1)                       # compiles _support / _margin
first_margin = time.perf_counter() - t0

t0 = time.perf_counter()
prof.remove_candidates([0, 1])          # compiles isin / _find_updated_profile
first_remove = time.perf_counter() - t0

t0 = time.perf_counter()
prof.plurality_scores()                 # compiles _num_rank_first
first_plurality = time.perf_counter() - t0

t0 = time.perf_counter()
prof.borda_scores()                     # compiles _num_rank / _borda_score
first_borda = time.perf_counter() - t0

print(json.dumps({
    "import pref_voting.profiles": import_time,
    "first margin call (JIT compile)": first_margin,
    "first remove_candidates (JIT compile)": first_remove,
    "first plurality_scores (JIT compile)": first_plurality,
    "first borda_scores (JIT compile)": first_borda,
}))
"""


def run_coldstart(repeats=3, verbose=True):
    """Measure import + first-call (JIT compile) costs in fresh subprocesses."""
    from benchmark_utils import BenchResult

    samples = []
    for i in range(repeats):
        if verbose:
            print(f"  coldstart: fresh interpreter run {i + 1}/{repeats} ...", flush=True)
        out = subprocess.run(
            [sys.executable, "-c", COLDSTART_SCRIPT],
            capture_output=True, text=True, check=True,
        )
        samples.append(json.loads(out.stdout.strip().splitlines()[-1]))

    results = []
    for key in samples[0]:
        vals = [s[key] for s in samples]
        results.append(BenchResult(
            suite="coldstart",
            name=key,
            params="6c-100v",
            min_s=min(vals),
            median_s=statistics.median(vals),
            mean_s=statistics.fmean(vals),
            stdev_s=statistics.stdev(vals) if len(vals) > 1 else 0.0,
            repeat=len(vals),
            number=1,
        ))
        if verbose:
            print(f"  coldstart: {key}: {format_time(statistics.median(vals))}")
    return results


def collect_suites(suites, quick, all_methods=False):
    import bench_profile_ops
    import bench_generators
    import bench_voting_methods
    import bench_vms_with_ties
    import bench_probabilistic_methods
    import bench_profiles_with_ties
    import bench_swf_methods
    import bench_grade_methods
    import bench_utility_methods
    import bench_experiments

    # (module, suites it provides, takes the all_methods flag)
    modules = [
        (bench_profile_ops, ["profile-ops"], False),
        (bench_generators, ["generators"], False),
        (bench_voting_methods, ["voting-methods"], True),
        (bench_vms_with_ties, ["vms-with-ties", "vms-truncated"], True),
        (bench_probabilistic_methods, ["probabilistic-methods"], False),
        (bench_profiles_with_ties, ["profiles-with-ties"], False),
        (bench_swf_methods, ["swf-methods"], False),
        (bench_grade_methods, ["grade-methods"], False),
        (bench_utility_methods, ["utility-methods"], False),
        (bench_experiments, ["experiments"], False),
    ]
    benchmarks = []
    for mod, provided, takes_all_methods in modules:
        if suites and not set(provided) & set(suites):
            continue
        print(f"Setting up suite{'s' if len(provided) > 1 else ''}: "
              f"{', '.join(provided)} ...")
        if takes_all_methods:
            collected = mod.get_benchmarks(quick=quick, all_methods=all_methods)
        else:
            collected = mod.get_benchmarks(quick=quick)
        if suites:
            collected = [b for b in collected if b[0] in suites]
        benchmarks.extend(collected)
    return benchmarks


def main():
    parser = argparse.ArgumentParser(description="pref_voting benchmark suite")
    parser.add_argument(
        "--suite", action="append", default=None,
        choices=["profile-ops", "generators", "voting-methods",
                 "vms-with-ties", "vms-truncated", "probabilistic-methods",
                 "profiles-with-ties", "swf-methods", "grade-methods",
                 "utility-methods", "experiments", "coldstart"],
        help="suite(s) to run (default: all); may be given multiple times")
    parser.add_argument("--quick", action="store_true",
                        help="smaller sizes and fewer repeats")
    parser.add_argument("--filter", default=None,
                        help="only run benchmarks whose name contains this substring")
    parser.add_argument("--label", default=None,
                        help="label stored with the results (e.g. 'numba-baseline')")
    parser.add_argument("--save", default=None,
                        help="path for the results JSON (default: benchmarks/results/<label-or-timestamp>.json)")
    parser.add_argument("--no-save", action="store_true", help="do not write a results file")
    parser.add_argument("--fresh", action="store_true",
                        help="overwrite an existing results file instead of merging "
                             "this run's results into it")
    parser.add_argument("--all-methods", action="store_true",
                        help="benchmark every registered voting method that accepts "
                             "a Profile (default: the curated list in config.py)")
    parser.add_argument("--compare", default=None,
                        help="path to a previously saved results JSON to compare against")
    parser.add_argument("--repeat", type=int, default=None,
                        help="number of timing repeats per benchmark")
    parser.add_argument("--report", action="store_true",
                        help="regenerate benchmarks/report.html from all saved results "
                             "after this run")
    parser.add_argument("--timeout", type=float, default=None,
                        help="per-benchmark timeout in seconds "
                             "(default: config.TIMEOUT_S)")
    args = parser.parse_args()

    import config

    suites = args.suite
    repeat = args.repeat or (3 if args.quick else 5)
    min_time = 0.02 if args.quick else 0.05
    timeout = args.timeout if args.timeout is not None else config.TIMEOUT_S

    meta = environment_info(label=args.label)
    print("Environment:")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    print()

    results = []

    run_cold = suites is None or "coldstart" in suites
    timed_suites = None if suites is None else [s for s in suites if s != "coldstart"]
    run_timed = suites is None or bool(timed_suites)

    if run_cold and not args.filter:
        print("Running coldstart suite (fresh subprocesses) ...")
        results.extend(run_coldstart(repeats=2 if args.quick else 3))
        print()

    if run_timed:
        benchmarks = collect_suites(timed_suites, args.quick, args.all_methods)
        print(f"\nRunning {len(benchmarks)} benchmarks (timeout: {timeout}s per call, "
              f"cell budget: {config.CELL_BUDGET_S}s) ...")
        results.extend(run_benchmarks(
            benchmarks, repeat=repeat, min_time=min_time, name_filter=args.filter,
            timeout=timeout, cell_budget=config.CELL_BUDGET_S))

    print_results_table(results)

    if args.compare:
        print_comparison(load_results(args.compare), results)

    if not args.no_save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default_name = (args.label or meta["timestamp"].replace(" ", "_").replace(":", "-")) + ".json"
        path = args.save or os.path.join(RESULTS_DIR, default_name)
        if os.path.exists(path) and not args.fresh:
            old = load_results(path)
            if not args.filter:
                # A full-suite run is the authoritative snapshot of that
                # suite: drop its old entries first, so stale rows/sizes
                # (e.g., after changing the size grid in config.py) don't
                # linger.  --filter runs are partial and merge in place.
                ran_suites = {(r.to_dict() if hasattr(r, "to_dict") else r)["suite"]
                              for r in results}
                old["results"] = [r for r in old["results"]
                                  if r["suite"] not in ran_suites]
            merged, merged_meta = merge_results(old, results, meta)
            save_results(path, merged, merged_meta)
            print(f"(merged {len(results)} results into the existing file; "
                  f"use --fresh to overwrite instead)")
        else:
            save_results(path, results, meta)

    if args.report:
        import make_report as mk
        sys.argv = [sys.argv[0]]
        mk.main()


if __name__ == "__main__":
    main()
