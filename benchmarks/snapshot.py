"""Build a reproducible, self-contained benchmark data set for the documentation."""

import argparse
import copy
import hashlib
import importlib
import inspect
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import bench_generators
import config
import panels
import pref_voting
import simulation
import spatial
from bench_grade_methods import _make_grade_profile
from bench_profile_ops import profile_operations
from bench_profiles_with_ties import pwt_operations
from benchmark_utils import (BenchTimeout, _call_with_timeout, environment_info,
                             format_time, time_callable)
from pref_voting.generate_profiles import generate_profile
from pref_voting.generate_utility_profiles import generate_utility_profile_uniform
from pref_voting.grade_profiles import GradeProfile
from pref_voting.pairwise_profiles import PairwiseProfile
from pref_voting.prob_voting_method import ProbVotingMethod
from pref_voting.profiles_with_ties import ProfileWithTies
from pref_voting.social_welfare_function import SocialWelfareFunction
from pref_voting.voting_method import VotingMethod
from pref_voting.voting_method_properties import ElectionTypes as E
from pref_voting.voting_methods_registry import voting_methods as registry


# Discover and fingerprint the source we actually imported, even when the
# benchmark files and the library are in neighboring folders.
LIBRARY = Path(pref_voting.__file__).resolve().parent
REPORT_DIR = ROOT / "docs/source/_static/benchmarks"

# Pair each power of ten with the next odd voter count.
VOTERS = (10, 11, 100, 101, 1000, 1001, 10000, 10001)
SIZES = [f"{c}x{v}" for c in range(3, 11) for v in VOTERS]
PANEL_SUITES = ("panels", "simulation")
SUITES = ("methods", "operations", "generators", *PANEL_SUITES, "spatial")
ABSOLUTE_MAJORITY = "other_methods.absolute_majority"
TEST_METHODS = {
    "margin_based_methods.ranked_pairs_with_test",
    "margin_based_methods.river_with_test",
}


def method_group(method):
    # Keep both outputs of each UtilityProfile rule in the same section.
    if method.__module__.endswith(".utility_methods"):
        return "utility"
    if isinstance(method, SocialWelfareFunction):
        return "swf"
    if isinstance(method, ProbVotingMethod):
        return "probabilistic"
    if method.__module__.endswith(".grade_methods"):
        return "grading"
    if method.__module__.endswith(".proportional_methods"):
        return "multiwinner"
    return "voting"


def methods():
    """Discover named objects at their definitions, including nonregistry methods."""
    method_types = (VotingMethod, ProbVotingMethod, SocialWelfareFunction)
    for path in sorted(LIBRARY.glob("*_methods.py")):
        module = importlib.import_module(f"pref_voting.{path.stem}")
        for name, obj in inspect.getmembers(module):
            if (not name.startswith("_") and isinstance(obj, method_types)
                    and obj.__module__ == module.__name__):
                key = f"{path.stem}.{name}"
                if key not in TEST_METHODS:
                    yield key, obj


def inputs(method):
    if method.__module__.endswith(".grade_methods"):
        kinds = {e["vm"]: e["profile_kind"] for e in config.grade_methods()}
        return [f"Grades · {kinds[method]}"]
    if method.__module__.endswith(".utility_methods"):
        return ["Utility"]
    types = getattr(method, "input_types", None) or [E.PROFILE]
    kinds = []
    if E.PROFILE in types:
        kinds.append("Profile")
    if E.TRUNCATED_LINEAR_PROFILE in types or E.PROFILE_WITH_TIES in types:
        kinds.append("Truncated")
    if E.PROFILE_WITH_TIES in types:
        kinds.append("Complete PWT")
        # Despite the broader registry type, Bucklin requires no overvotes.
        if method.__name__ != "bucklin_for_truncated_linear_orders":
            kinds.append("Tied & partial")
    if not kinds:
        raise ValueError(f"Add a suitable benchmark input for {method.name}")
    return kinds


def make_input(kind, c, v, seed):
    if kind.startswith("Grades"):
        return GradeProfile(**_make_grade_profile(kind.split()[-1], c, v, seed))
    if kind == "Utility":
        np.random.seed(seed)
        return generate_utility_profile_uniform(c, v)
    prof = generate_profile(c, v, seed=seed)
    if kind == "Profile":
        return prof
    if kind == "Complete PWT":
        return prof.to_profile_with_ties()
    if kind == "Truncated":
        # A candidate can be missing from all prefixes. Keep the original universe.
        maps, counts = prof.randomly_truncate(seed=seed).rankings_as_dicts_counts
        return ProfileWithTies(maps, rcounts=counts, candidates=prof.candidates)
    if kind == "Tied & partial":
        maps = [{a: i // 2 + 1 for i, a in enumerate(row[:-1])} for row in prof.rankings]
        return ProfileWithTies(maps, candidates=prof.candidates)
    raise ValueError(kind)


def method_cases(c, v, n, match=""):
    by_input = {}
    for key, method in methods():
        name = method.name
        if method_group(method) == "utility":
            name += " (ranking)" if isinstance(method, SocialWelfareFunction) else " (winners)"
        if match not in f"{name} {key}".casefold():
            continue
        for kind in inputs(method):
            by_input.setdefault(kind, []).append((key, method, name))
    for kind, entries in by_input.items():
        profiles = [make_input(kind, c, v, config.SEED + i) for i in range(n)]
        for key, method, name in entries:
            params = inspect.signature(method).parameters
            calls = []
            for i, profile in enumerate(profiles):
                kwargs = {}
                if "seed" in params:
                    kwargs["seed"] = config.SEED + i
                if "rng" in params:
                    kwargs["rng"] = random.Random(config.SEED + i)
                calls.append(partial(method, profile, **kwargs))
            registered = registry.methods.get(method.name, {}).get("method") is method
            yield kind, name, calls, key, registered
            # Pareto can change the preference mode before an interruption.
            # Do not let an unfinished call affect the next method.
            if key == "other_methods.pareto" and kind != "Profile":
                for profile in profiles:
                    profile.use_strict_preference()


def operation_cases(c, v):
    prof = generate_profile(c, v, seed=config.SEED)
    rows, counts = prof.rankings_counts
    remove = prof.candidates[:c // 2]
    for name, fn in profile_operations(prof, rows.tolist(), counts.tolist(), remove):
        yield "Profile", name, fn
    tied = prof.to_profile_with_ties()
    for name, fn in pwt_operations(prof, tied, *tied.rankings_as_dicts_counts, remove):
        yield "Complete PWT", name, fn
    truncated = make_input("Truncated", c, v, config.SEED)
    maps, weights = truncated.rankings_as_dicts_counts
    yield "Truncated", "ProfileWithTies construction", partial(
        ProfileWithTies, maps, rcounts=weights, candidates=prof.candidates)
    yield "Truncated", "margin_matrix", lambda: truncated.margin_matrix
    yield "Truncated", "add_unranked_candidates", truncated.add_unranked_candidates
    raw = _make_grade_profile("six", c, v, config.SEED)
    grades = GradeProfile(**raw)
    for name, fn in {
        "GradeProfile construction": lambda: GradeProfile(**raw),
        "margin": lambda: grades.margin(0, 1),
        "sum (all candidates)": lambda: {a: grades.sum(a) for a in grades.candidates},
        "avg (all candidates)": lambda: {a: grades.avg(a) for a in grades.candidates},
        "median (all candidates)": lambda: {a: grades.median(a) for a in grades.candidates},
        "min (all candidates)": lambda: {a: grades.min(a) for a in grades.candidates},
        "max (all candidates)": lambda: {a: grades.max(a) for a in grades.candidates},
        "proportion_with_grade": lambda: grades.proportion_with_grade(0, 3),
        "to_ranking_profile": grades.to_ranking_profile,
    }.items():
        yield "GradeProfile", name, fn

    # Each voter supplies exactly one ordered pair. Keep the full candidate set.
    ballots = [[(int(r[0]), int(r[1]))] for r in prof.rankings]
    construct = partial(PairwiseProfile, ballots, candidates=prof.candidates)
    yield "PairwiseProfile", "PairwiseProfile construction", construct
    pairs = construct()
    for name in ("support", "margin", "majority_prefers", "is_tied"):
        yield "PairwiseProfile", name, partial(getattr(pairs, name), 0, 1)
    for name in ("dominators", "dominates"):
        yield "PairwiseProfile", name, partial(getattr(pairs, name), 0)
    for name in ("copeland_scores", "condorcet_winner", "weak_condorcet_winner",
                 "condorcet_loser", "strict_maj_size", "margin_graph", "majority_graph"):
        yield "PairwiseProfile", name, getattr(pairs, name)


def measure(calls, repeat, timeout, budget, *, method=None, first_id=config.SEED, passes=1):
    """Warm up once, then pool the individual timings across passes over the inputs."""
    if not isinstance(calls, list):
        try:
            _, med, _, sd, repeats, loops = time_callable(
                calls, repeat=repeat, min_time=.02, timeout=timeout)
            return dict(median_s=med, stdev_s=sd, repeats=repeats, loops=loops, status="ok")
        except BenchTimeout:
            return dict(median_s=None, status="timeout")
        except Exception as exc:
            return dict(median_s=None, status="error", error=f"{type(exc).__name__}: {exc}")

    def timed(fn):
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        return elapsed, result

    times = []
    errors = []
    # Only Absolute Majority has a defined, successful no-winner outcome.
    outcomes = {"no_majority": [], "empty": [], "timeouts": [], "errors": []}
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    try:
        warm = calls[0]
        if isinstance(warm, partial) and "rng" in warm.keywords:
            warm = partial(warm, rng=copy.copy(warm.keywords["rng"]))
        _call_with_timeout(warm, timeout)
    except Exception:
        # The measured attempts below determine the outcome, including failures.
        pass
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    # The simulation benchmark runs three passes over the same prepared panels.
    planned = len(calls) * passes
    deadline = time.perf_counter() + budget * passes
    for i in range(planned):
        trial = i % len(calls)
        fn = calls[trial]
        seed = first_id + trial
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        try:
            elapsed, value = _call_with_timeout(partial(timed, fn), min(timeout, remaining))
            if value is None:
                outcomes["errors"].append(seed)
                errors.append("Returned None")
            elif isinstance(value, (list, tuple, dict, set)) and not value:
                if method == ABSOLUTE_MAJORITY:
                    outcomes["no_majority"].append(seed)
                    times.append(elapsed)
                else:
                    outcomes["empty"].append(seed)
                    errors.append("Empty winner list" if isinstance(value, list) else "Empty result")
            else:
                times.append(elapsed)
            del value
        except BenchTimeout:
            outcomes["timeouts"].append(seed)
        except Exception as exc:
            outcomes["errors"].append(seed)
            errors.append(f"{type(exc).__name__}: {exc}")
    status = "ok" if len(times) == planned else "partial"
    if not times:
        status = "error" if errors else "timeout"
    result = dict(median_s=statistics.median(times) if times else None, status=status,
                  completed=len(times), planned=planned, error=errors[0] if errors else None)
    if passes > 1:
        result["passes"] = passes
    result.update({k: len(outcomes[k]) for k in ("empty", "timeouts")})
    result["declined"] = 0  # Keep the protocol 2 JSON layout for existing reports.
    result["errors"] = len(errors)  # Includes invalid empty results.
    if outcomes["no_majority"]:
        result["no_majority"] = len(outcomes["no_majority"])
    if any(outcomes.values()):
        result["seeds"] = {k: seeds for k, seeds in outcomes.items() if seeds}
    return result


def cases(args):
    for size in args.sizes:
        c, v = map(int, size.split("x"))
        if "operations" in args.suite:
            for kind, name, fn in operation_cases(c, v):
                yield "operations", size, kind, name, fn, None, False
        if "generators" in args.suite:
            for _, name, _, fn in bench_generators.get_benchmarks(sizes=[(size, c, v)]):
                yield "generators", size, "Generators", name, fn, None, False
        if "methods" in args.suite:
            for case in method_cases(c, v, args.samples, args.method.casefold()):
                yield "methods", size, *case
    for suite, module, kind in (("panels", panels, "GradeProfile"), ("simulation", simulation, "Simulation")):
        if suite not in args.suite:
            continue
        for width in panels.LOADS:
            ops = [module.operations(width, trial) for trial in range(args.samples)]
            for name in ops[0]:
                yield suite, str(width), kind, name, [o[name] for o in ops], None, False


def metadata(args):
    meta = environment_info(args.label)
    # Also identify uncommitted library changes and new Python modules.
    digest = hashlib.sha256()
    for path in sorted(LIBRARY.rglob("*.py")):
        digest.update(str(path.relative_to(LIBRARY.parent)).encode())
        digest.update(path.read_bytes())
    try:
        revision = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                           cwd=LIBRARY.parent, text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = None
    meta.update(revision=revision, source=digest.hexdigest()[:12], seed=config.SEED,
                samples=args.samples, repeats=args.repeat, timeout=args.timeout,
                budget=args.budget, registry=len(registry), protocol=2,
                workers=args.jobs, sizes=args.sizes, suites=args.suite,
                threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")})
    for suite in PANEL_SUITES:
        if suite in args.suite:
            name = "shortlisting" if suite == "panels" else "simulation"
            meta[name] = dict(seed=panels.SEED, condition="individual", shift_sd=panels.SHIFT_SD,
                              candidates=panels.N, reviews=panels.REVIEWS, k=panels.K, workers=1)
    if "simulation" in args.suite:
        meta["simulation"].update(passes=simulation.PASSES, full_trial_load=panels.LOAD,
                                  full_trial_conditions=["fixed", "shared", "individual", "gaps"])
    return meta


def split_sizes(args):
    """Keep a size together so its methods can share prepared elections."""
    suites = [s for s in args.suite if s not in PANEL_SUITES and s != "spatial"]
    if suites:
        for size in reversed(args.sizes):
            yield argparse.Namespace(**{**vars(args), "sizes": [size], "suite": suites})
    workloads = [s for s in args.suite if s in PANEL_SUITES]
    if workloads:
        yield argparse.Namespace(**{**vars(args), "sizes": [], "suite": workloads})


def run_cases(args):
    rows = []
    # Each parallel worker handles a whole election size or the shortlisting suite.
    summarize_size = args.docs and args.jobs > 1
    for suite, size, kind, name, calls, key, registered in cases(args):
        label = f"{suite} {size} {kind} · {name}"
        # The shortlisting project uses a fixed seed and zero-based trial numbers.
        result = measure(calls, args.repeat, args.timeout, args.budget, method=key,
                         first_id=0 if suite in PANEL_SUITES else config.SEED,
                         passes=simulation.PASSES if suite == "simulation" else 1)
        row = dict(suite=suite, size=size, input=kind, name=name, **result)
        if key:
            row.update(method=key, registered=registered, group=method_group(calls[0].func))
        rows.append(row)
        if row.get("error"):
            print(f"ERROR {label} · {row['error']} · {row.get('seeds', {})}", file=sys.stderr, flush=True)
        elif not summarize_size:
            elapsed = format_time(row["median_s"]) if row["median_s"] is not None else "—"
            print(label, elapsed, row["status"], row.get("error") or "", flush=True)
    if summarize_size:
        label = args.sizes[0] if args.sizes else " and ".join(args.suite)
        print(f"Finished {label} ({len(rows)} results)", flush=True)
    return rows


def save_run(meta, rows, output, *, docs=False, html=None):
    """Write a JSON run and optionally the docs data and a portable report."""
    # One line per result keeps the JSON easy to inspect.
    data = ('{"meta": ' + json.dumps(meta) + ', "rows": [\n' +
            ",\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows)
            + "\n]}")
    output.write_text(data + "\n", encoding="utf8")
    if html:
        page = (REPORT_DIR / "index.html").read_text(encoding="utf8")
        # File selection and comparison are for standalone reports only.
        page = page.replace("<body>", '<body class="standalone">')
        # A user-provided label or a Python exception could contain </script>.
        inline = "<script>const baseline = " + data.replace("<", r"\u003c") + "</script>"
        html.write_text(page.replace('<script src="baseline.js"></script>', inline), encoding="utf8")
    if docs:
        # Switch only after all requested files have been written successfully.
        staged = REPORT_DIR / f".baseline-{os.getpid()}.tmp"
        try:
            staged.write_text("const baseline = " + data + "\n", encoding="utf8")
            staged.replace(REPORT_DIR / "baseline.js")
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", choices=SUITES)
    parser.add_argument("--method", default="", help="only matching method names or symbols")
    parser.add_argument("--sizes", nargs="+", default=SIZES)
    parser.add_argument("--jobs", type=int, default=1, help="independent sizes to run concurrently")
    parser.add_argument("--samples", type=int, default=config.NUM_INSTANCES)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=config.TIMEOUT_S)
    parser.add_argument("--budget", type=float, default=config.CELL_BUDGET_S)
    parser.add_argument("--label", default="Baseline")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/snapshot.json")
    parser.add_argument("--html", type=Path, help="save a standalone copy of the report")
    parser.add_argument("--docs", action="store_true", help="also replace the local docs data")
    args = parser.parse_args()
    if args.html and args.html.resolve() in (args.output.resolve(), (REPORT_DIR / "index.html").resolve()):
        parser.error("Choose a separate file for --html.")
    if args.method:
        if args.suite and args.suite != ["methods"]:
            parser.error("--method requires the methods suite.")
        args.suite = ["methods"]
    args.suite = args.suite or list(SUITES)
    if not all(math.isfinite(x) and x > 0 for x in
               (args.samples, args.repeat, args.timeout, args.budget, args.jobs)):
        parser.error("Jobs, sample counts, repeats and time limits must be positive.")
    for size in args.sizes:
        parts = size.split("x")
        if len(parts) != 2 or not all(p.isdigit() for p in parts) or int(parts[0]) < 3 or int(parts[1]) < 1:
            parser.error("Use CxV sizes with at least 3 candidates and 1 voter.")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("Specify each size only once.")
    meta = metadata(args)
    if args.jobs == 1:
        rows = run_cases(args)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = [row for part in pool.map(run_cases, split_sizes(args)) for row in part]
    # The two ballot versions share a single sample, independent of the size grid.
    if "spatial" in args.suite:
        print(f"Running {spatial.ELECTIONS} polarized spatial elections", flush=True)
        results, meta["spatial"] = spatial.run(config.SEED, args.timeout)
        for row in results:
            if row["error"]:
                print(f"ERROR {row['input']} · {row['name']} · {row['error']}", file=sys.stderr)
        rows.extend(results)
        print(f"Spatial experiment took {meta['spatial']['elapsed_s']:.2f} s", flush=True)
    if not rows:
        parser.error("No matching benchmarks.")
    save_run(meta, rows, args.output, docs=args.docs, html=args.html)
    print(f"{len(rows)} results in {args.output}.")
    failures = sum(bool(row.get("error")) for row in rows)
    if failures:
        print(f"ERROR in {failures} benchmark cases. See the details above.", file=sys.stderr)


if __name__ == "__main__":
    main()
