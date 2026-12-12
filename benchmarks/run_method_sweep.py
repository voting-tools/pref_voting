"""
Hang-proof sweep of the voting-method suites.

Runs cell_worker.py per (suite, size column) in a subprocess and watches
its JSON line stream with wall-clock deadlines.  A method stuck inside C
code (where the in-process SIGALRM timeout cannot fire) trips the
deadline; the worker is killed, the method is recorded as timed out, and
a fresh worker resumes the column after it.  Results merge into the
results file suite-by-suite, so progress is banked incrementally.

    python benchmarks/run_method_sweep.py --all-methods --label numba-baseline
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config
from benchmark_utils import (
    environment_info, format_time, load_results, merge_results, save_results,
)

RESULTS_DIR = os.path.join(HERE, "results")

SUITES = ["voting-methods", "probabilistic-methods", "vms-with-ties", "vms-truncated"]

# generous startup allowance: imports + numba warmup + generating the
# column's sample profiles (large columns take a few seconds per profile)
STARTUP_DEADLINE_S = 300.0
CELL_SLACK_S = 30.0  # extra wall-clock allowed beyond the cell budget


def reader_thread(proc, out_queue):
    for line in proc.stdout:
        out_queue.put(line)
    out_queue.put(None)  # EOF


def run_column(suite, size_label, all_methods, log, initial_skip=()):
    """Run one worker (restarting on hangs) until the column is complete.

    Returns a list of result dicts for this column.
    """
    results = []
    skip = set(initial_skip)
    cell_deadline = config.CELL_BUDGET_S + config.TIMEOUT_S + CELL_SLACK_S
    skip_path = os.path.join(HERE, f".skip-{suite}-{size_label}.tmp")

    while True:
        with open(skip_path, "w") as f:
            f.write("\n".join(sorted(skip)))
        cmd = [sys.executable, os.path.join(HERE, "cell_worker.py"),
               "--suite", suite, "--size", size_label, "--skip", skip_path]
        if all_methods:
            cmd.append("--all-methods")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True)
        q = queue.Queue()
        threading.Thread(target=reader_thread, args=(proc, q), daemon=True).start()

        current = None  # variant currently running in the worker
        deadline = STARTUP_DEADLINE_S
        column_complete = False
        restart = False

        while True:
            try:
                line = q.get(timeout=deadline)
            except queue.Empty:
                # hang: kill the worker, record the in-flight cell as timed out
                proc.kill()
                proc.wait()
                if current is not None:
                    log(f"  {suite} [{size_label}] {current}: HUNG "
                        f"(no result within {cell_deadline:.0f}s wall clock) -> "
                        f"recorded as timeout, restarting worker")
                    results.append({
                        "suite": suite, "name": current, "params": size_label,
                        "min_s": config.TIMEOUT_S, "median_s": config.TIMEOUT_S,
                        "mean_s": config.TIMEOUT_S, "stdev_s": 0.0,
                        "repeat": 0, "number": 1, "timed_out": True,
                        "instances_attempted": 1, "instances_completed": 0})
                    skip.add(current)
                else:
                    log(f"  {suite} [{size_label}]: worker produced nothing within "
                        f"{deadline:.0f}s -> giving up on this column")
                    column_complete = True
                restart = True
                break

            if line is None:  # EOF
                if proc.wait() != 0 and not column_complete:
                    if current is not None:
                        log(f"  {suite} [{size_label}] {current}: worker CRASHED -> "
                            f"recorded as failed, restarting")
                        skip.add(current)
                        restart = True
                        break
                column_complete = True
                break

            try:
                msg = json.loads(line)
            except ValueError:
                continue

            if "start" in msg:
                current = msg["start"]
                deadline = cell_deadline
            elif "done" in msg:
                name = msg.pop("done")
                skip.add(name)
                current = None
                deadline = cell_deadline
                if "error" in msg:
                    log(f"  {suite} [{size_label}] {name}: FAILED ({msg['error']})")
                else:
                    msg.update({"suite": suite, "name": name, "params": size_label})
                    results.append(msg)
                    t = ("timeout" if msg["timed_out"]
                         else format_time(msg["median_s"]))
                    log(f"  {suite} [{size_label}] {name}: {t} "
                        f"({msg['instances_completed']}/{msg['instances_attempted']})")
            elif "column_done" in msg:
                column_complete = True

        if column_complete and not restart:
            break
        if column_complete:
            break

    try:
        os.remove(skip_path)
    except OSError:
        pass
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-methods", action="store_true")
    parser.add_argument("--label", default="numba-baseline")
    parser.add_argument("--suite", action="append", default=None, choices=SUITES)
    parser.add_argument("--log", default=os.path.join(HERE, "sweep.log"))
    args = parser.parse_args()

    logf = open(args.log, "a", buffering=1)

    def log(message):
        stamp = time.strftime("%H:%M:%S")
        logf.write(f"[{stamp}] {message}\n")

    suites = args.suite or SUITES
    path = os.path.join(RESULTS_DIR, args.label + ".json")
    meta = environment_info(label=args.label)

    log(f"=== method sweep starting: suites={suites}, all_methods={args.all_methods}, "
        f"timeout={config.TIMEOUT_S}s, budget={config.CELL_BUDGET_S}s, "
        f"instances={config.NUM_INSTANCES} ===")

    for suite in suites:
        sizes = (config.VM_SIZES if suite in ("voting-methods", "probabilistic-methods")
                 else config.PWT_SIZES)
        suite_results = []
        suite_start = time.time()
        for size_label, _, _ in sizes:
            log(f"-- {suite} / {size_label} --")
            suite_results.extend(run_column(suite, size_label, args.all_methods, log))

        # merge: this run is the authoritative snapshot of the suite
        if os.path.exists(path):
            old = load_results(path)
            old["results"] = [r for r in old["results"] if r["suite"] != suite]
            merged, merged_meta = merge_results(old, suite_results, meta)
        else:
            merged, merged_meta = suite_results, meta
        save_results(path, merged, merged_meta)
        log(f"== suite {suite} done: {len(suite_results)} cells in "
            f"{(time.time() - suite_start) / 60:.1f} min, merged into {path} ==")

    log("rebuilding report ...")
    import make_report as mk
    sys.argv = [sys.argv[0]]
    mk.main()
    log("=== ALL DONE ===")


if __name__ == "__main__":
    main()
