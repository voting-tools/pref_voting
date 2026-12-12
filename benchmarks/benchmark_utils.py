"""
Timing harness for the pref_voting benchmark suite.

Each benchmark is a zero-argument callable.  Timing protocol:

  1. Call the function once as a warmup (this also triggers any JIT
     compilation, so steady-state numbers are reported separately from
     cold-start costs -- see the `coldstart` suite in run_benchmarks.py).
  2. Auto-calibrate an inner loop count so that one measurement takes at
     least `min_time` seconds.
  3. Take `repeat` measurements and report the per-call min / median / mean.

Results are plain dicts so they can be serialized to JSON and compared
across runs (e.g., before and after removing the numba dependency).
"""

import gc
import json
import platform
import signal
import statistics
import sys
import time
from dataclasses import dataclass


@dataclass
class BenchResult:
    suite: str
    name: str
    params: str
    min_s: float
    median_s: float
    mean_s: float
    stdev_s: float
    repeat: int
    number: int
    timed_out: bool = False
    # instance mode (voting-method suites): how many of the sample
    # profiles were attempted / finished within the per-call timeout
    instances_attempted: int = None
    instances_completed: int = None

    def to_dict(self):
        return dict(self.__dict__)


class BenchTimeout(Exception):
    """Raised when a single benchmark call exceeds the timeout."""

    def __init__(self, timeout):
        self.timeout = timeout
        super().__init__(f"benchmark call exceeded {timeout}s")


def _call_with_timeout(fn, timeout):
    """Call fn(), raising BenchTimeout if it runs longer than `timeout` seconds.

    Uses SIGALRM, so it interrupts pure-Python execution (e.g., the recursion
    in stable_voting).  A call stuck inside a single long C/numba routine
    is only interrupted once control returns to the interpreter.
    """
    if not timeout or not hasattr(signal, "SIGALRM"):
        return fn()

    def handler(signum, frame):
        raise BenchTimeout(timeout)

    old_handler = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def format_time(seconds):
    """Render a per-call time with an appropriate unit."""
    if seconds < 1e-6:
        return f"{seconds * 1e9:.1f} ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def time_callable(fn, repeat=5, min_time=0.05, max_total=10.0, timeout=None):
    """Time fn() and return (min, median, mean, stdev, repeat, number) of per-call seconds.

    Raises BenchTimeout if the warmup call exceeds `timeout` seconds.
    """
    _call_with_timeout(fn, timeout)  # warmup / JIT compile

    # Calibrate the inner loop so one measurement takes >= min_time.
    number = 1
    while True:
        start = time.perf_counter()
        for _ in range(number):
            fn()
        elapsed = time.perf_counter() - start
        if elapsed >= min_time:
            break
        number *= 2

    # If a single call is already slow, don't take the full set of repeats.
    per_call = elapsed / number
    if per_call * number * repeat > max_total:
        repeat = max(2, int(max_total / (per_call * number)))

    times = [elapsed / number]
    gcold = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeat - 1):
            start = time.perf_counter()
            for _ in range(number):
                fn()
            elapsed = time.perf_counter() - start
            times.append(elapsed / number)
    finally:
        if gcold:
            gc.enable()

    return (
        min(times),
        statistics.median(times),
        statistics.fmean(times),
        statistics.stdev(times) if len(times) > 1 else 0.0,
        len(times),
        number,
    )


def time_instances(fns, timeout=None, budget=None):
    """Call each zero-arg fn once (one fn per sample profile).

    Returns (times, attempted, error): per-call seconds for the calls
    that finished within `timeout`, how many calls were attempted before
    the cumulative `budget` ran out, and the last non-timeout exception
    (if any) -- a call that raises (e.g. a method that rejects the input,
    or a MemoryError) counts as attempted but not completed.
    """
    times = []
    attempted = 0
    error = None
    sweep_start = time.perf_counter()
    for fn in fns:
        call_timeout = timeout
        if budget is not None:
            remaining = budget - (time.perf_counter() - sweep_start)
            if remaining <= 0:
                break
            call_timeout = min(timeout, remaining) if timeout else remaining
        attempted += 1
        start = time.perf_counter()
        try:
            _call_with_timeout(fn, call_timeout)
            times.append(time.perf_counter() - start)
        except BenchTimeout:
            pass
        except Exception as e:
            error = e
    return times, attempted, error


def run_benchmarks(benchmarks, repeat=5, min_time=0.05, name_filter=None,
                   timeout=None, cell_budget=None, verbose=True):
    """Run a list of (suite, name, params, callable) and return a list of BenchResult.

    If the callable slot holds a list of callables (one per sample
    profile), each is called once -- the result records how many finished
    within `timeout` and the median time over those that did, with the
    whole sweep capped at `cell_budget` seconds.  A single callable is
    timed with the warmup/calibrated-batch protocol; if its call exceeds
    `timeout` it is recorded with timed_out=True and the timeout as its
    time (i.e., "at least this slow").
    """
    results = []
    for suite, name, params, fn in benchmarks:
        label = f"{name} [{params}]" if params else name
        if name_filter and name_filter.lower() not in f"{suite} {label}".lower():
            continue
        if verbose:
            print(f"  {suite}: {label} ...", end="", flush=True)

        if isinstance(fn, (list, tuple)):  # instance mode
            times, attempted, error = time_instances(
                fn, timeout=timeout, budget=cell_budget)
            if times:
                results.append(BenchResult(
                    suite, name, params, min(times), statistics.median(times),
                    statistics.fmean(times),
                    statistics.stdev(times) if len(times) > 1 else 0.0,
                    repeat=len(times), number=1,
                    instances_attempted=attempted, instances_completed=len(times)))
                if verbose:
                    print(f" {format_time(statistics.median(times))} "
                          f"({len(times)}/{attempted} profiles)")
            elif error is not None:
                # every attempt raised (or raised + timed out): treat as
                # unsupported input rather than a timeout
                if verbose:
                    print(f" FAILED ({type(error).__name__}: {error})")
            else:
                results.append(BenchResult(
                    suite, name, params, timeout, timeout, timeout, 0.0,
                    repeat=0, number=1, timed_out=True,
                    instances_attempted=attempted, instances_completed=0))
                if verbose:
                    print(f" TIMEOUT (0/{attempted} profiles within {format_time(timeout)})")
            continue

        try:
            mn, med, mean, sd, rep, num = time_callable(
                fn, repeat=repeat, min_time=min_time, timeout=timeout)
        except BenchTimeout as e:
            results.append(BenchResult(
                suite, name, params, e.timeout, e.timeout, e.timeout, 0.0,
                repeat=1, number=1, timed_out=True))
            if verbose:
                print(f" TIMEOUT (>{format_time(e.timeout)})")
            continue
        except Exception as e:  # report and keep going
            if verbose:
                print(f" FAILED ({type(e).__name__}: {e})")
            continue
        results.append(BenchResult(suite, name, params, mn, med, mean, sd, rep, num))
        if verbose:
            print(f" {format_time(med)}")
    return results


def environment_info(label=None):
    info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    if label:
        info["label"] = label
    for mod in ("numpy", "numba", "prefsampling"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "not installed"
    try:
        import pref_voting
        info["pref_voting"] = getattr(pref_voting, "__version__", "unknown")
    except Exception:
        pass
    return info


def save_results(path, results, meta):
    payload = {
        "meta": meta,
        "results": [r.to_dict() if isinstance(r, BenchResult) else r for r in results],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved results to {path}")


def load_results(path):
    with open(path) as f:
        return json.load(f)


def merge_results(old_payload, results, meta):
    """Merge fresh results into a previously saved payload.

    Entries with the same (suite, name, params) are replaced in place (so a
    re-run of one suite updates just that suite); new entries are appended.
    Returns (merged_results, merged_meta).
    """
    new = {}
    for r in results:
        d = r.to_dict() if isinstance(r, BenchResult) else r
        new[(d["suite"], d["name"], d["params"])] = d
    merged = []
    for r in old_payload.get("results", []):
        key = (r["suite"], r["name"], r["params"])
        merged.append(new.pop(key, r))
    merged.extend(new.values())
    merged_meta = {**old_payload.get("meta", {}), **meta}
    return merged, merged_meta


def print_results_table(results):
    """Print results grouped by suite as a markdown table."""
    by_suite = {}
    for r in results:
        d = r.to_dict() if isinstance(r, BenchResult) else r
        by_suite.setdefault(d["suite"], []).append(d)

    for suite, rows in by_suite.items():
        print(f"\n### {suite}\n")
        name_w = max(len(f"{r['name']} [{r['params']}]") for r in rows)
        print(f"| {'benchmark'.ljust(name_w)} | {'median':>10} | {'min':>10} | {'stdev':>10} |")
        print(f"|{'-' * (name_w + 2)}|{'-' * 12}|{'-' * 12}|{'-' * 12}|")
        for r in rows:
            label = f"{r['name']} [{r['params']}]" if r["params"] else r["name"]
            if r.get("timed_out"):
                t = f"timeout (>{format_time(r['median_s'])})"
                print(f"| {label.ljust(name_w)} | {t:>10} | {'—':>10} | {'—':>10} |")
            else:
                print(
                    f"| {label.ljust(name_w)} | {format_time(r['median_s']):>10} "
                    f"| {format_time(r['min_s']):>10} | {format_time(r['stdev_s']):>10} |"
                )


def print_comparison(old_payload, new_results, threshold=1.05):
    """Compare a saved baseline against fresh results.

    Ratio > 1 means the new run is slower; < 1 means faster.
    """
    old = {
        (r["suite"], r["name"], r["params"]): r
        for r in old_payload["results"]
    }
    old_label = old_payload.get("meta", {}).get("label") or old_payload.get("meta", {}).get("timestamp", "baseline")

    print(f"\n## Comparison against baseline: {old_label}\n")
    print("| benchmark | baseline | current | ratio |")
    print("|---|---|---|---|")
    for r in new_results:
        d = r.to_dict() if isinstance(r, BenchResult) else r
        key = (d["suite"], d["name"], d["params"])
        if key not in old:
            continue
        label = f"{d['suite']}: {d['name']} [{d['params']}]"
        base_row, cur_row = old[key], d
        base_str = (f"timeout (>{format_time(base_row['median_s'])})"
                    if base_row.get("timed_out") else format_time(base_row["median_s"]))
        cur_str = (f"timeout (>{format_time(cur_row['median_s'])})"
                   if cur_row.get("timed_out") else format_time(cur_row["median_s"]))
        if base_row.get("timed_out") or cur_row.get("timed_out"):
            print(f"| {label} | {base_str} | {cur_str} | — |")
            continue
        base, cur = base_row["median_s"], cur_row["median_s"]
        ratio = cur / base if base > 0 else float("inf")
        marker = ""
        if ratio > threshold:
            marker = " **slower**"
        elif ratio < 1 / threshold:
            marker = " **faster**"
        print(f"| {label} | {base_str} | {cur_str} | {ratio:.2f}x{marker} |")
