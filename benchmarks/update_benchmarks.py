"""Update the local benchmark baseline.

From the folder containing benchmarks/ and docs/, run

    python3 benchmarks/update_benchmarks.py

This saves the previous results, runs the full benchmark, then updates
docs/source/_static/benchmarks/baseline.js. Open index.html next to it.
A dated folder under benchmarks/runs/ holds the JSON files and a local
report. Nothing is published.

Use --quick to test Minimax at 5 candidates and 101 voters while keeping
the existing baseline.
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/source/_static/benchmarks"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="check the runner and leave the baseline unchanged")
    args = parser.parse_args()

    # After transfer the library lives here. In the separate benchmark folder
    # it lives in the neighboring checkout. All outputs stay under ROOT.
    source = ROOT if (ROOT / "pref_voting/__init__.py").is_file() else ROOT.parent / "pref_voting"
    if not (source / "pref_voting/__init__.py").is_file():
        parser.error("Place the benchmark folder next to the pref_voting checkout or copy benchmarks/ and docs/ into it.")
    if not (REPORT / "index.html").is_file():
        parser.error(f"Cannot find the report template at {REPORT / 'index.html'}")
    venv = source / ".venv/bin/python"
    python = venv if venv.is_file() and sys.prefix == sys.base_prefix else sys.executable
    baseline = REPORT / "baseline.js"
    print("Quick check. The baseline stays unchanged." if args.quick else
          "Updating the local baseline for all 64 sizes, sparse profiles and polarized elections.")
    print(f"Reading the library from {source / 'pref_voting'}")
    print(f"Baseline file   {baseline}", flush=True)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder = ROOT / "benchmarks/runs" / (stamp + ("-quick" if args.quick else ""))
    folder.mkdir(parents=True)
    command = [
        str(python), "-B", str(ROOT / "benchmarks/snapshot.py"),
        "--samples", "20", "--repeat", "5", "--timeout", "2", "--budget", "5",
        "--output", str(folder / "results.json"), "--html", str(folder / "report.html"),
    ]
    if args.quick:
        command += ["--method", "minimax", "--sizes", "5x101"]
    else:
        if baseline.exists():
            text = baseline.read_text(encoding="utf8")
            if not text.startswith("const baseline = "):
                parser.error("Unrecognized baseline.js. The existing file was left in place.")
            (folder / "previous.json").write_text(text.removeprefix("const baseline = "), encoding="utf8")
            print(f"Previous results saved in {folder / 'previous.json'}")
        command += ["--jobs", "5", "--docs"]

    # Keep Python, Numba and plotting caches out of the measured library.
    print(f"Saving this run in {folder}", flush=True)
    with TemporaryDirectory(dir=folder) as cache:
        env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1",
                   NUMBA_CACHE_DIR=cache, MPLCONFIGDIR=cache, XDG_CACHE_HOME=cache, TMPDIR=cache,
                   PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   NUMBA_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
        result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode:
        raise SystemExit(result.returncode)
    if args.quick:
        print("Quick check finished. Baseline unchanged.")
        print("To update the baseline, run  python3 benchmarks/update_benchmarks.py")
    else:
        print(f"Baseline updated. Open or reload {REPORT / 'index.html'}")
    print(f"Local report    {folder / 'report.html'}")


if __name__ == "__main__":
    main()
