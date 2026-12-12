# pref_voting benchmarks

**Update the baseline** from the folder containing `benchmarks/` and `docs/`.

```sh
python3 benchmarks/update_benchmarks.py
```

Open or reload [the updated report](../docs/source/_static/benchmarks/index.html)
when the command finishes. It saves the previous results automatically.
No manual JSON import is needed. [See what the updater saves](#what-the-updater-saves).

## Current benchmark report

Open [the report](../docs/source/_static/benchmarks/index.html) in a browser
and click **Median time** to sort. The documentation shows one saved
run. To measure a code change locally, use the separate HTML export below.
**Multiwinner methods** lists the nine STV rules, each filling two seats.
**UtilityProfile methods** shows the winner and ranking versions of the
five utility rules. Earlier saved results appear in this section too.

Choose 3–10 candidates and 10/11, 100/101, 1,000/1,001 or 10,000/10,001
voters. **All profile types** gives one **Overall median** per method
or operation across the profile types it supports. Expand the count to
see the types. Selecting **All** for both candidates and voters combines
up to 64 sizes. Each available profile type and size combination
contributes its saved median once.

Rows with timeouts appear in light red at the bottom. Select
**Timeouts only** to see these rows.
**All** excludes the entire profile type and size combination if a
single call times out or the time budget runs out. The report shows
the median of the remaining cases and how many it excluded. If every
selected case times out, it shows **Timed out**.
Expand **Excluded from the median** below the method name to see
the profile types and sizes. Expand the completion count for seeds.

The runner automatically writes JSON to `benchmarks/snapshot.json` or
the path given by `--output`. Reusing a filename replaces that file.

### What the updater saves

The updater measures the checkout containing these files. When the
benchmark folder is separate, it reads the neighboring `pref_voting`
checkout and writes the results under the benchmark folder. It prints
both paths before starting. It uses an active Python environment or the
checkout's `.venv/bin/python` when available.

The update measures your checkout across all 64 sizes, Shortlisting
and the polarized elections. Five workers handle the size grid. Standard
method rows use 20 elections with a two-second limit per call and five
seconds per row. Operations use up to five batches. The two experiments
have separate timing rules below.

Each full run creates a dated folder under `benchmarks/runs/` with
`previous.json` (the old website results, if present), `results.json`
and `report.html`. The local report opens on the new run. To check a
change, use **View saved run** to load `previous.json` first and then
**Compare with another run** to load `results.json`.

A finished run replaces `docs/source/_static/benchmarks/baseline.js`
locally. If the runner stops before the export succeeds, the old file
stays in place.
The command does not build the docs, publish results or push code.

For a quick check, run `python3 benchmarks/update_benchmarks.py --quick`.
It measures Minimax and related methods at 5 candidates and 101 voters.
It writes a dated JSON file and report and leaves the docs untouched.

### Compare a change locally

From the repository root, run the same benchmark on your machine before
and after editing the code. For example, try Minimax with 5 candidates
and 101 voters. First run

```sh
python benchmarks/snapshot.py --method minimax --sizes 5x101 --output before.json --html before.html
```

After your change, run

```sh
python benchmarks/snapshot.py --method minimax --sizes 5x101 --output after.json
```

Open `before.html`, click **Compare with another run** and select
`after.json`. Both files stay local. These controls appear only in
standalone reports generated with `--html`.

- **View saved run** displays one JSON file in place of the original.
  **Show original run** brings back the results included with the page.
- **Compare with another run** adds a second file side by side.
  **Close comparison** leaves the first run on screen.
- **Download JSON copy** at the bottom is optional. It downloads the
  complete first run, including rows hidden by filters.

### Reproduce the fixed run

Run from the repository root with the project dependencies installed.
This example uses the settings of the December 12, 2026 run. Five workers
handle different election sizes. Each method uses 20 prepared inputs.
A call gets up to two seconds, with five seconds total for a row after
warm-up. A large run takes time. Use a fresh output filename.

```sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/snapshot.py --jobs 5 --timeout 2 --budget 5 \
    --label current --output current.json --html current.html
```

The optional `--html` file works offline on its own. The default command
without `--jobs` uses one worker. The default limits without `--timeout` and
`--budget` are 10 seconds each. Keep the same settings and machine for
timing comparisons. Supply `--docs` only to replace the embedded
documentation data in `docs/source/_static/benchmarks/baseline.js`.

To check just one workload, choose a suite or filter by method name.
`--suite` accepts `methods`, `operations`, `generators`, `panels`,
`simulation` and `spatial`. It can be repeated. `--method` searches both names and Python symbols.

```sh
python benchmarks/snapshot.py --method minimax --sizes 5x101 --output minimax.json
python benchmarks/snapshot.py --suite panels --output shortlisting.json
python -m pytest -q benchmarks/test_snapshot.py
```

### What the numbers mean

The [timing guide](../docs/source/benchmarks.rst) describes the inputs and
limits. [snapshot.py](snapshot.py) combines the existing operation lists,
generator suite, grade generator, timing helpers and [shortlisting
workload](panels.py). Each election size uses a single set of inputs per
ballot type. `--samples` sets the number of method inputs or Shortlisting panels.
`--repeat` changes how many batches the timer runs for a single operation.

#### Shortlisting

[panels.py](panels.py) contains the code needed from `shortlisting_repo`.
You can run it without a separate checkout of the simulation. The original
project scores several rules together. The benchmark times each scoring
expression and its top-10 selection separately. The simulation generates
the submitted grades, builds a `GradeProfile`, converts it to a
`ProfileWithTies` and gets the margins before timing these five rules.
It also draws tie priorities before timing.

| Part of the benchmark | Original project code |
|---|---|
| Panel draws and grades | `source/analysis/reviewer_severity/ability_strictness.py` and the individual shifts in `talk_fixed_budget.py` |
| Minimax, Borda, Copeland and Approval | `source/pref_backend.py`, including the Borda expression from `mean_borda` |
| Plurality with one random favorite | The `plurality_one_vote` calculation in `simulate.score_ballots` |
| Which candidates get invited | `coverage.rank` with the project's random priority, then the first 10 entries |

The project calls the score for every tied favorite `plurality` internally
and labels it Approval in `article_experiments.py`. A grade of 4 is not
required. The `pref_voting` backend computes the full Minimax ranking.
The default workloads are 5, 25 and 100 grades per reviewer with five
reviews per candidate. The 20 trials use seed 20261206 and individual
reviewer shifts with standard deviation 15. This seed applies only to
Shortlisting.

#### Shortlisting simulation

Open [Shortlisting simulation](../docs/source/_static/benchmarks/index.html#simulation).
Choose **25 grades per reviewer** to see **One full Shortlisting trial**.
The benchmark uses the project's `talk_gaps.fixed_panel` calculation in
[simulation.py](simulation.py). Each trial draws a panel, applies fixed
cutoffs, a shared shift, individual shifts and the largest-gap rule, then
scores eight rules under each condition. It records how many true top-ten
candidates made each shortlist and whether it included the best candidate.
This measures one step of the 4,000-trial run. It excludes process startup
and writing files.

For the individual operations, the simulation draws the grades that the
reviewers submit. NumPy handles assignments, errors, shifts, random priorities
and grade cutoffs. SciPy converts random quantiles to candidate quality.
**Generate a panel** includes those draws. **Build a GradeProfile** begins
with the resulting arrays. A grade of zero counts. A reviewer who omitted a
candidate contributes no comparison involving that candidate.

The two scoring benchmarks follow `shortlisting_repo/integration/benchmark.py`.
**Mean, Borda and Copeland** and **All eight scores** both start with the
submitted grades, build both profiles and request the margin matrix. The
second also computes reviewer-adjusted scores, Approval, Plurality, Minimax
and Median. It uses the existing reviewer model. The separate seven-shortlist
task uses `talk_fixed_budget`'s rules, which omit the reviewer adjustment
from selection. Each row measures its own task. The timings overlap.

One warm-up precedes three passes over the same 20 panels, for a median
over 60 calls. The total time allowance is three times `--budget`.
To run the five top-ten methods and the simulation together, use

```sh
python benchmarks/snapshot.py --suite panels --suite simulation --timeout 2 --budget 5 --output shortlisting.json --html shortlisting.html
```

#### Polarized elections

[spatial.py](spatial.py) uses `generate_spatial_profile_polarized` with
seed 42 for 1,000 two-dimensional elections. The clusters centered at
(−1.5, 0) and (1.5, 0) have identity covariance. They contain 3 and 2
candidates and 51 and 50 voters respectively. Each spatial model becomes a
`UtilityProfile` using `quadratic_utility` (negative squared distance), then
a `ProfileWithTies` using `to_ranking_profile()`.

The same election supplies a complete ballot and a top-three ballot for
each voter. **Only the spatial top-three ballots** use
`use_extended_strict_preference()`. A ranked candidate beats both omitted
candidates. The omitted candidates tie with each other.

The experiment finds a Condorcet winner separately for each ballot version.
It times ten methods on every election. In keeping with
`analysis.record_condorcet_efficiency_data`, efficiency counts elections
where the method elects the Condorcet winner alone, divided by all elections
with a Condorcet winner. Each row stores `wins`, `cw_count` and `efficiency`.
The complete elapsed time and step totals are in `meta.spatial`. They cover
both ballot versions together after one warm-up election. The per-call
timeout applies to every method. The fixed experiment runs once regardless
of the size grid, `--samples` or `--budget`.

```sh
python benchmarks/snapshot.py --suite spatial --timeout 2 --output spatial.json --html spatial.html
```

#### Saved results

The JSON has run information in `meta` and one entry per measurement in
`rows`. The runner counts completed calls, timeouts and errors.
**Not run** counts calls that never started because the time budget
for that size ran out. The JSON retains the median of completed calls.
The report excludes cases with timeouts or errors from the overall
median. Absolute Majority’s `no_majority` count is part of its completed
calls. The `seeds` field identifies individual elections.

The runner and report exclude `ranked_pairs_with_test` and
`river_with_test`. Regular Ranked Pairs and River stay in the benchmark.

The report accepts protocol 2 JSON files. Each pair of results must share
a seed, suite, input, function or operation, and size. The speedup is
baseline time divided by new time. Both calls must have complete results
with equal sample or batch counts for a ratio to appear. With **All**,
this must hold for every included profile type and size. The page flags
differences in settings. The older `results/` files belong to the
original suite below and use a separate format.

## Original benchmark suite

The remaining instructions cover `run_benchmarks.py` and `make_report.py`.
These tools support algorithm variants, cold start, generators, experiment
workloads and a different grid of sizes. Their JSON format and speed ratios
differ from the documentation snapshot. Use the snapshot for the current documentation report.

A small, dependency-free benchmark suite for tracking the performance of the
core operations in `pref_voting`, with an HTML report in the style of the
[abcvoting benchmarks](https://martinlackner.github.io/abcvoting/benchmark/).
Its main purpose is to provide a baseline for performance work — in
particular, for evaluating the removal or replacement of the `numba`
dependency (see `NUMBA_ANALYSIS.md`).

## Quick start

```bash
# run everything and (re)build benchmarks/report.html
python benchmarks/run_benchmarks.py --label numba-baseline --report

# open the report
open benchmarks/report.html
```

## Files

| file | purpose |
|---|---|
| `config.py` | **The file to edit.** Profile sizes, voting methods, probability models, seed. |
| `run_benchmarks.py` | Runs the suites, prints tables, saves JSON to `results/`. |
| `make_report.py` | Builds `report.html` from one or more results JSONs. |
| `benchmark_utils.py` | Timing harness (warmup, calibration, median of repeats). |
| `bench_profile_ops.py` | `Profile` operations (margins, scores, remove_candidates, …). |
| `bench_generators.py` | `generate_profile`, `generate_spatial_profile`. |
| `bench_voting_methods.py` | The voting methods listed in `config.voting_methods()`. |
| `bench_profiles_with_ties.py` | `ProfileWithTies` operations (linear and truncated). |
| `numba_alternatives.py` | Pure-NumPy replacements for the jitted helpers, with correctness checks and head-to-head timings. |
| `NUMBA_ANALYSIS.md` | Findings and the recommended migration plan. |
| `results/` | Saved runs (JSON), one per `--label`. |

## Customizing (edit `config.py`)

* **Change profile sizes**: edit `SIZES` (generators),
  `VM_SIZES` (profile operations, voting methods and probabilistic methods), or `PWT_SIZES`
  (ProfileWithTies suites). Each entry is
  `("label", num_candidates, num_voters)`; the label becomes a column in the
  report. `VM_SIZES` comes in even/odd voter pairs (10/11, 100/101,
  10000/10001): even voter counts allow tied margins and missing Condorcet
  winners, which push many methods onto different (often much slower) code
  paths, and the adjacent odd-voter column isolates that effect.
* **Add a voting method**: import it in `config.voting_methods()` and append
  `{"name": "My Method", "vm": my_method}`.
* **Compare a method's algorithms**: add an `"algorithms"` list to its entry,
  e.g. `{"name": "Beat Path", "vm": beat_path, "algorithms":
  ["floyd_warshall", "basic", "schwartz_sequential_dropping"]}` — one report
  row per algorithm, named `Beat Path (<algorithm>)`.
* **Change the timeout**: edit `TIMEOUT_S` (default 10 s) or pass
  `--timeout <seconds>`. Every method runs on every size; a call that
  exceeds the timeout shows as a red **timeout** cell in the report
  ("at least this slow") instead of being skipped.
* **Add a probability model**: append to `PROBMODELS`, e.g.
  `("MALLOWS phi=0.5", {"probmodel": "MALLOWS", "phi": 0.5})`.
* **Add a Profile / ProfileWithTies operation**: append a `(name, lambda)`
  pair in `bench_profile_ops.profile_operations()` /
  `bench_profiles_with_ties.pwt_operations()`.

## Comparing approaches (e.g., numba replacement candidates)

Each run is saved under its `--label`. The report shows every saved run side
by side, with per-cell ratios against the baseline (green = faster,
red = slower; the fastest run per cell is bold):

```bash
# 1. baseline on the current numba code (already saved: results/numba-baseline.json)
python benchmarks/run_benchmarks.py --label numba-baseline

# 2. try an approach (e.g., pure-numpy helpers), then:
python benchmarks/run_benchmarks.py --label no-numba-numpy

# 3. try another approach on a different branch / stash:
python benchmarks/run_benchmarks.py --label no-numba-batched

# 4. build the comparison report (baseline goes first)
python benchmarks/make_report.py --baseline numba-baseline
open benchmarks/report.html
```

To compare only specific runs, pass the files explicitly (first = baseline):

```bash
python benchmarks/make_report.py results/numba-baseline.json results/no-numba-batched.json
```

A quick console-only comparison is also available:

```bash
python benchmarks/run_benchmarks.py --compare benchmarks/results/numba-baseline.json
```

## Updating a saved run

Saving to an existing label **merges**.  A full-suite run (no `--filter`)
replaces that suite's previous entries entirely — so changed size grids or
removed methods don't leave stale rows — while other suites are kept.
A `--filter` run merges just the matching entries in place.  So after
adding a voting method or operation to `config.py`, updating the saved
baseline only requires re-running the affected suite:

```bash
python benchmarks/run_benchmarks.py --suite voting-methods --label numba-baseline --report
```

Use `--fresh` to overwrite the whole file instead (e.g., after switching
machines or Python versions, when stale numbers would be misleading).

## Runner options

```
--suite SUITE     profile-ops | generators | voting-methods |
                  profiles-with-ties | coldstart   (repeatable; default all)
--quick           first NUM_QUICK_SIZES sizes only, fewer repeats
--filter STR      only benchmarks whose name contains STR
--label NAME      label stored with the results (filename in results/)
--timeout SECS    per-benchmark timeout (default: config.TIMEOUT_S = 10)
--all-methods     benchmark every registered voting method that accepts a
                  Profile (87 methods at 4d19826) instead of the curated list
--report          rebuild report.html from all saved results after the run
--no-save         don't write a results file
--fresh           overwrite the results file instead of merging into it
```

## Suites

| suite | what it measures |
|---|---|
| `coldstart` | In a fresh interpreter: time to `import pref_voting.profiles` and the *first* call to each numba-backed operation (JIT compilation cost). |
| `profile-ops` | Basic `Profile` operations: construction, `support`, `margin`, `margin_matrix`, `strength_matrix`, `plurality_scores`, `borda_scores`, `copeland_scores`, `condorcet_winner`, `remove_candidates`, `margin_graph`. |
| `generators` | `generate_profile` (models in `config.PROBMODELS`) and `generate_spatial_profile`, plus spatial → utility profile conversion. |
| `voting-methods` | The methods in `config.voting_methods()` on fixed-seed impartial-culture profiles, with one row per algorithm for methods that implement several (IRV, Borda, Split Cycle, Beat Path, Stable Voting). |
| `vms-with-ties` | The same elections converted to `ProfileWithTies`, run through every method registered as accepting one — directly comparable to the `voting-methods` table. |
| `vms-truncated` | The same methods on randomly truncated ballots (uniform truncation point, fixed seed). |
| `probabilistic-methods` | All `ProbVotingMethod`s in `probabilistic_methods.py` (auto-discovered): Random Dictator, Proportional Borda, Maximal Lottery, etc. |
| `profiles-with-ties` | `ProfileWithTies`: construction (linear and truncated), margins, scores, `remove_candidates`, `use_extended_strict_preference`, `add_unranked_candidates`. |
| `experiments` | Realistic research workloads timed end to end (one row per workload, `config.EXPERIMENT_*`): the *Condorcet efficiency experiment* (generate profile → Condorcet winner → 10 methods' winners → compare) and the *utilitarian experiment* (`generate_spatial_profile` → `to_utility_profile` → `sum_utilitarian` → `to_ranking_profile` → 6 methods → compare). Cells are median per-iteration times; the **average** column is the mean over all cells — the single summary number per workload. |

## Timing methodology

* **Same election every time** — profiles are generated with a fixed seed
  (`config.SEED`), so every method and every saved run is timed on identical
  inputs.
* **Warmup first** — each operation is run once, untimed, before measuring.
  The first call often pays one-time costs (numba compiling the function,
  caches filling) that would otherwise pollute the steady-state number.
  Those one-time costs aren't ignored: the `coldstart` suite measures them
  explicitly in a fresh Python process.
* **Fast operations are timed in batches** — a microsecond-scale call can't
  be timed reliably on its own, so it's called in a loop sized to take at
  least ~50 ms total, and the loop time is divided by the number of calls.
* **Median of 5** — the batch measurement is repeated 5 times and the median
  reported, so a momentary system hiccup doesn't distort the result.  The
  garbage collector is paused during measurement for the same reason.
* **Timeouts instead of skipping** — every benchmark runs at every size; a
  single call exceeding `config.TIMEOUT_S` (default 10 s) is recorded as
  timed out ("at least this slow") and shown as a red cell in the report.
* **Voting methods run on many sample profiles** — each cell in the
  voting-method suites runs the method once on each of
  `config.NUM_INSTANCES` (20) fixed-seed profiles, reporting the median over
  the ones that finished within the timeout; a red `timeout` cell means no
  sampled profile finished (`config.CELL_BUDGET_S` caps the total time spent
  per cell, so always-slow methods stop early).  Per-cell completion counts
  (`instances_completed` / `instances_attempted`) are recorded in the
  results JSON but not currently displayed in the report.  Operation-style
  suites (profile-ops, generators, ProfileWithTies ops) keep the precise
  single-profile batch timing.
