"""
Generate an HTML benchmark report (in the style of
https://martinlackner.github.io/abcvoting/benchmark/) from one or more
saved results JSON files.

Usage:

    # report over every results file (baseline = numba-baseline.json if present)
    python benchmarks/make_report.py

    # compare specific runs; the first one is the baseline
    python benchmarks/make_report.py results/numba-baseline.json results/no-numba.json

    python benchmarks/make_report.py --baseline numba-baseline -o benchmarks/report.html

When several runs are given, each size column is split into one
sub-column per run, with the ratio to the baseline shown next to each
time (green = faster than baseline, red = slower).  This is how to
compare different approaches to the numba replacement: save each
approach with its own --label and rerun this script.
"""

import argparse
import glob
import html
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from benchmark_utils import format_time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")

SUITE_ORDER = ["coldstart", "profile-ops", "generators",
               "voting-methods", "vms-with-ties", "vms-truncated",
               "probabilistic-methods", "profiles-with-ties", "experiments"]

SUITE_TITLES = {
    "coldstart": "Cold start (fresh interpreter)",
    "profile-ops": "Profile operations",
    "generators": "Profile generation",
    "voting-methods": "Voting methods",
    "vms-with-ties": "Voting methods on ProfileWithTies",
    "vms-truncated": "Voting methods on truncated ProfileWithTies",
    "probabilistic-methods": "Probabilistic methods",
    "profiles-with-ties": "ProfileWithTies operations",
    "experiments": "End-to-end experiments",
}

# suites whose rows are voting methods: sorted alphabetically and labeled
# "Voting Method" instead of "benchmark"
VM_SUITES = {"voting-methods", "vms-with-ties", "vms-truncated",
             "probabilistic-methods"}

SUITE_NOTES = {
    "coldstart": "Time to import pref_voting and to make the <em>first</em> call to each "
                 "numba-backed operation in a fresh Python process (JIT compilation cost). "
                 "These costs never appear in the steady-state numbers below but dominate "
                 "short scripts and test runs.",
    "profile-ops": "Basic operations on a <code>Profile</code> (linear orders). "
                   "Profiles are generated from the impartial culture model with a fixed seed.",
    "generators": "Generating profiles with <code>generate_profile</code> (prefsampling) "
                  "and <code>generate_spatial_profile</code>.",
    "voting-methods": "Each cell runs the method on a set of fixed-seed "
                      "impartial-culture profiles and reports the median time over "
                      "the profiles that finished within the timeout; a red "
                      "<span style='color:#c0392b'>timeout</span> cell means no "
                      "sampled profile finished. "
                      "Voter counts come in even/odd pairs (10/11, 100/101, "
                      "10000/10001): an <em>even</em> number of voters allows tied "
                      "margins and missing Condorcet winners, which push many methods "
                      "onto different (often much slower) code paths &mdash; compare "
                      "each even column with the odd column next to it.",
    "vms-with-ties": "The same fixed-seed elections as the Voting methods table, "
                     "converted to <code>ProfileWithTies</code> &mdash; so a method's time "
                     "here is directly comparable to its time on a <code>Profile</code> "
                     "above.  Only methods registered as accepting a "
                     "<code>ProfileWithTies</code> are included.",
    "vms-truncated": "The same elections with every ballot randomly truncated "
                     "(uniform truncation point, fixed seed), so voters rank only "
                     "a prefix of the candidates.",
    "probabilistic-methods": "Methods returning a probability distribution over "
                             "candidates rather than a set of winners, on the same "
                             "fixed-seed profiles as the Voting methods table.",
    "profiles-with-ties": "Operations on <code>ProfileWithTies</code> (pure Python). "
                          "Sizes differ from the other suites (see column headers).",
    "experiments": "Realistic research workloads timed end to end.  One iteration of "
                   "the <em>Condorcet efficiency experiment</em>: generate a profile, "
                   "find its Condorcet winner, compute every method's winners, compare. "
                   "One iteration of the <em>utilitarian experiment</em>: "
                   "<code>generate_spatial_profile</code> &rarr; "
                   "<code>to_utility_profile</code> &rarr; <code>sum_utilitarian</code> "
                   "&rarr; <code>to_ranking_profile</code> &rarr; voting methods, compare. "
                   "Each cell is the median time of one full iteration; the "
                   "<strong>average</strong> column is the mean of the cell medians "
                   "&mdash; the single summary number per workload.",
}

CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial,
       sans-serif; margin: 0; color: #1c1e21; background: #fff; }
.page { max-width: 1100px; margin: 0 auto; padding: 24px 32px 80px; }
h1 { font-size: 1.7em; border-bottom: 2px solid #e3e5e8; padding-bottom: 10px; }
h2 { font-size: 1.25em; margin-top: 44px; border-bottom: 1px solid #e3e5e8;
     padding-bottom: 6px; }
p.note { color: #555; font-size: 0.92em; margin-top: 4px; }
table { border-collapse: collapse; margin-top: 12px; font-size: 0.9em; width: 100%; }
th, td { border: 1px solid #d8dbdf; padding: 5px 10px; text-align: right;
         white-space: nowrap; }
th { background: #f4f5f7; font-weight: 600; }
td.name, th.name { text-align: left; font-family: ui-monospace, SFMono-Regular, Menlo,
                   monospace; font-size: 0.95em; white-space: normal; }
tr:nth-child(even) td { background: #fafbfc; }
tr:hover td { background: #eaf1fb; }
td.best { font-weight: 700; }
span.ratio { font-size: 0.85em; padding: 1px 5px; border-radius: 8px; margin-left: 6px; }
span.faster { background: #d8f5dc; color: #1a7f37; }
span.slower { background: #ffe2e0; color: #c0392b; }
span.same   { background: #eef0f2; color: #666; }
span.partial { background: #fff1cc; color: #8a6d00; }
.envtable td, .envtable th { text-align: left; white-space: normal; }
.about { background: #f6f8fa; border: 1px solid #e3e5e8; border-radius: 8px;
         padding: 14px 18px; font-size: 0.92em; margin-top: 20px; }
.about h3 { margin-top: 0; }
code { background: #eef0f2; padding: 1px 4px; border-radius: 4px;
       font-size: 0.92em; }
.missing { color: #bbb; }
td.timeout { background: #ffe2e0 !important; color: #c0392b; font-weight: 600; }
th.sortable { cursor: pointer; user-select: none; }
th.sortable:hover { background: #e8eaee; }
th.sorted-asc::after { content: " ▲"; font-size: 0.8em; }
th.sorted-desc::after { content: " ▼"; font-size: 0.8em; }
input.filter { margin-top: 14px; padding: 6px 10px; width: 280px; font-size: 0.9em;
               border: 1px solid #d8dbdf; border-radius: 6px; }
label.tierlabel { margin-left: 16px; font-size: 0.88em; color: #444; }
select.tiercol { padding: 4px 6px; font-size: 0.95em; border: 1px solid #d8dbdf;
                 border-radius: 6px; }
td.name.tier-0 { background: #d9f2dd !important; }
td.name.tier-1 { background: #f6f3cf !important; }
td.name.tier-2 { background: #fce7c8 !important; }
td.name.tier-3 { background: #fbd7cb !important; }
td.name.tier-t { background: #f6c8c3 !important; }
.sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px;
      margin: 0 3px 0 10px; vertical-align: -1px; border: 1px solid rgba(0,0,0,.15); }
.sw.tier-0 { background: #d9f2dd; } .sw.tier-1 { background: #f6f3cf; }
.sw.tier-2 { background: #fce7c8; } .sw.tier-3 { background: #fbd7cb; }
.sw.tier-t { background: #f6c8c3; }
"""

ABOUT = """
<div class="about">
<h3>How the timings are made</h3>
<ul>
<li><strong>Same election every time.</strong> All profiles are generated with a
fixed random seed, so every method (and every saved run) is timed on
identical inputs.  Column groups are profile sizes written as
<code>&lt;candidates&gt;c-&lt;voters&gt;v</code>.</li>
<li><strong>Warmup first.</strong> Before the clock starts, the operation is run
once and the result discarded.  The very first call often pays one-time costs
(numba compiling the function, caches filling) that would otherwise be mixed
into the timing.  Those one-time costs are not ignored &mdash; they are
reported separately in the <em>Cold start</em> table, which measures a fresh
Python process.</li>
<li><strong>Fast operations are timed in batches.</strong> Many operations here
take microseconds, which is too short to time reliably with a single call.
So the operation is called in a loop &mdash; enough times that the whole loop
takes at least ~50&nbsp;ms &mdash; and the loop time is divided by the number
of calls, giving a stable per-call time.</li>
<li><strong>Median of 5 measurements.</strong> The batch measurement is repeated
5 times and the median is reported, so a one-off hiccup (a background process
stealing the CPU for a moment) doesn't distort the number.  Python's garbage
collector is paused during measurement for the same reason.</li>
<li><strong>Timeouts instead of skipping.</strong> Every benchmark runs on every
size.  If a single call takes longer than the timeout
(<code>config.TIMEOUT_S</code>, default 10&nbsp;s), it is reported as a red
<span style="color:#c0392b">timeout</span> cell &mdash; meaning "at least this
slow" &mdash; rather than left out of the table.</li>
<li><strong>Voting methods run on many sample profiles.</strong> Each cell in the
voting-method tables runs the method once on each of
<code>config.NUM_INSTANCES</code> profiles (different fixed seeds) and reports
the median over the profiles that finished within the timeout.  A red
<span style="color:#c0392b">timeout</span> cell means no sampled profile
finished.  (Per-profile completion counts are recorded in the results JSON
but not shown here.)</li>
</ul>
<p><strong>Reading the table:</strong> click a column header to sort by that
column (click again to reverse; click the <em>benchmark</em> header to restore
the original order), and use the filter box to show only matching rows.
When several runs are shown, the badge next to a time is the ratio to the
baseline run (<span class="ratio faster">0.50x</span> = twice as fast,
<span class="ratio slower">2.00x</span> = twice as slow).</p>
<p>Sizes, voting methods, probability models, and the timeout are configured
in <code>benchmarks/config.py</code>; results files are produced by
<code>benchmarks/run_benchmarks.py --label &lt;name&gt;</code>.</p>
</div>
"""

SCRIPT = r"""
<script>
function dataRows(table) {
  return Array.from(table.querySelectorAll('tr')).filter(r => r.querySelector('td'));
}
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('th.sortable').forEach(th => {
    th.title = 'click to sort';
    th.addEventListener('click', () => {
      const table = th.closest('table');
      const col = +th.dataset.col;
      const rows = dataRows(table);
      table.querySelectorAll('th.sortable').forEach(h => {
        if (h !== th) { h.removeAttribute('data-dir'); h.classList.remove('sorted-asc', 'sorted-desc'); }
      });
      if (col === 0) {            // benchmark column: restore original order
        th.removeAttribute('data-dir');
        th.classList.remove('sorted-asc', 'sorted-desc');
        rows.sort((a, b) => +a.dataset.idx - +b.dataset.idx);
      } else {
        const dir = th.dataset.dir === 'asc' ? 'desc' : 'asc';
        th.dataset.dir = dir;
        th.classList.toggle('sorted-asc', dir === 'asc');
        th.classList.toggle('sorted-desc', dir === 'desc');
        rows.sort((a, b) => {
          const av = +a.children[col].dataset.s, bv = +b.children[col].dataset.s;
          return dir === 'asc' ? av - bv : bv - av;
        });
      }
      rows.forEach(r => r.parentNode.appendChild(r));
    });
  });
  document.querySelectorAll('input.filter').forEach(inp => {
    inp.addEventListener('input', () => {
      const q = inp.value.toLowerCase();
      dataRows(inp.parentNode.querySelector('table')).forEach(r => {
        const name = r.querySelector('td.name').textContent.toLowerCase();
        r.style.display = name.includes(q) ? '' : 'none';
      });
    });
  });
  // speed groups: tint each method name by how many orders of magnitude
  // it is from the fastest method in the selected column
  const TIMEOUT_S = 1e9, MISSING_S = 1e12;
  function applyTiers(sel) {
    const table = sel.closest('div').querySelector('table');
    const runs = +(table.dataset.runs || 1);
    const rows = dataRows(table);
    rows.forEach(r => r.querySelector('td.name').classList.remove(
      'tier-0', 'tier-1', 'tier-2', 'tier-3', 'tier-t'));
    if (sel.value === 'off') return;
    const col = 1 + (+sel.value) * runs;   // baseline run's sub-column
    const vals = rows.map(r => +r.children[col].dataset.s);
    const finite = vals.filter(v => v < TIMEOUT_S);
    if (!finite.length) return;
    const fastest = Math.min.apply(null, finite);
    rows.forEach((r, i) => {
      const v = vals[i], td = r.querySelector('td.name');
      if (v >= MISSING_S || isNaN(v)) return;
      if (v >= TIMEOUT_S) { td.classList.add('tier-t'); return; }
      const tier = Math.max(0, Math.min(3, Math.floor(Math.log10(v / fastest))));
      td.classList.add('tier-' + tier);
    });
  }
  document.querySelectorAll('select.tiercol').forEach(sel => {
    sel.addEventListener('change', () => applyTiers(sel));
    applyTiers(sel);
  });
  // column views: show only the sizes for one candidate count (or one
  // voter count); 'all' shows the full grid
  function applyView(sel) {
    const table = sel.closest('div').querySelector('table');
    const runs = +(table.dataset.runs || 1);
    const sizes = JSON.parse(table.dataset.sizes || '[]');
    const v = sel.value;
    const visible = sizes.map(s => {
      if (v === 'all') return true;
      const m = s.match(/^(\d+)c-(\d+)v$/);
      if (!m) return true;
      return v === 'c:' + m[1] || v === 'v:' + m[2];
    });
    const headerRows = Array.from(table.querySelectorAll('tr'))
                            .filter(r => !r.querySelector('td'));
    const sizeHeads = headerRows[0].children;   // [name th, one th per size]
    sizes.forEach((s, i) => {
      sizeHeads[i + 1].style.display = visible[i] ? '' : 'none';
    });
    if (headerRows.length > 1) {                // multi-run leaf header row
      const leaf = headerRows[1].children;
      sizes.forEach((s, i) => {
        for (let r = 0; r < runs; r++)
          leaf[i * runs + r].style.display = visible[i] ? '' : 'none';
      });
    }
    dataRows(table).forEach(row => {
      sizes.forEach((s, i) => {
        for (let r = 0; r < runs; r++) {
          const cell = row.children[1 + i * runs + r];
          if (cell) cell.style.display = visible[i] ? '' : 'none';
        }
      });
    });
  }
  document.querySelectorAll('select.viewsel').forEach(sel => {
    sel.addEventListener('change', () => applyView(sel));
    applyView(sel);
  });
});
</script>
"""

# sort keys for cells with no plain time (timeouts sort after every real
# time; missing cells sort last)
SORT_TIMEOUT = 1e9
SORT_MISSING = 1e12


def load_run(path):
    with open(path) as f:
        payload = json.load(f)
    meta = payload.get("meta", {})
    label = meta.get("label") or os.path.splitext(os.path.basename(path))[0]
    indexed = {}
    for r in payload["results"]:
        indexed[(r["suite"], r["name"], r["params"])] = r
    return {"label": label, "meta": meta, "results": indexed,
            "raw": payload["results"], "path": path}


def ordered_unique(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def grid_views(sizes):
    """If the size labels form a full candidates x voters grid, return
    (sorted candidate counts, sorted voter counts); else None."""
    parsed = [m for m in (re.match(r"^(\d+)c-(\d+)v$", s) for s in sizes) if m]
    if not parsed:
        return None
    cands = sorted({int(m.group(1)) for m in parsed})
    voters = sorted({int(m.group(2)) for m in parsed})
    # unparseable labels (e.g. the synthetic "average" column) are allowed:
    # the view script always keeps them visible
    if len(cands) < 2 or len(voters) < 2 or len(cands) * len(voters) != len(parsed):
        return None
    return cands, voters


def ratio_badge(ratio):
    if ratio < 0.95:
        cls = "faster"
    elif ratio > 1.05:
        cls = "slower"
    else:
        cls = "same"
    return f'<span class="ratio {cls}">{ratio:.2f}x</span>'


def render_suite(suite, runs):
    rows_order = ordered_unique(
        [r["name"] for run in runs for r in run["raw"] if r["suite"] == suite])
    sizes = ordered_unique(
        [r["params"] for run in runs for r in run["raw"] if r["suite"] == suite])
    if not rows_order:
        return ""

    is_vm_suite = suite in VM_SUITES
    row_header = "Voting Method" if is_vm_suite else "benchmark"
    if is_vm_suite:
        rows_order.sort(key=str.casefold)

    # the experiments suite gets a synthetic "average" column: the mean of
    # the row's per-cell medians (the single summary number per workload)
    if suite == "experiments":
        for run in runs:
            for name in rows_order:
                meds = [run["results"][(suite, name, sz)]["median_s"]
                        for sz in sizes
                        if (suite, name, sz) in run["results"]
                        and not run["results"][(suite, name, sz)].get("timed_out")]
                if meds:
                    run["results"][(suite, name, "average")] = {
                        "suite": suite, "name": name, "params": "average",
                        "median_s": sum(meds) / len(meds), "timed_out": False}
        sizes = sizes + ["average"]

    multi = len(runs) > 1
    out = [f'<h2 id="{html.escape(suite)}">{html.escape(SUITE_TITLES.get(suite, suite))}</h2>']
    if suite in SUITE_NOTES:
        out.append(f'<p class="note">{SUITE_NOTES[suite]}</p>')
    if is_vm_suite:
        out.append(
            "<p class='note'>Method names are tinted by speed group in the "
            "selected column: <span class='sw tier-0'></span>fastest (within "
            "10&times; of the fastest method) <span class='sw tier-1'></span>"
            "10&ndash;100&times; <span class='sw tier-2'></span>"
            "100&ndash;1,000&times; <span class='sw tier-3'></span>"
            "&gt;1,000&times; <span class='sw tier-t'></span>timeout</p>")
    out.append("<div><input class='filter' type='search' "
               "placeholder='filter benchmarks&hellip;'>")
    views = grid_views(sizes)
    if views:
        cands, voters = views
        default_cand = 5 if 5 in cands else cands[0]
        opts = ["<option value='all'>all columns</option>"]
        opts += [f"<option value='c:{c}'{' selected' if c == default_cand else ''}>"
                 f"{c} candidates</option>" for c in cands]
        opts += [f"<option value='v:{v}'>{v:,} voters</option>" for v in voters]
        out.append("<label class='tierlabel'>Columns: "
                   f"<select class='viewsel'>{''.join(opts)}</select></label>")
    if is_vm_suite:
        options = "<option value='off'>off</option>" + "".join(
            f"<option value='{i}'{' selected' if i == len(sizes) - 1 else ''}>"
            f"{html.escape(s)}</option>"
            for i, s in enumerate(sizes))
        out.append("<label class='tierlabel'>Speed groups by column: "
                   f"<select class='tiercol'>{options}</select></label>")
    out.append(f"<table data-runs='{len(runs)}' "
               f"data-sizes='{html.escape(json.dumps(sizes))}'>")

    # header (data-col indexes the leaf columns for the sort script)
    if multi:
        out.append(f"<tr><th class='name sortable' data-col='0' rowspan='2'>{row_header}</th>"
                   + "".join(f"<th colspan='{len(runs)}'>{html.escape(s)}</th>"
                             for s in sizes) + "</tr>")
        out.append("<tr>" + "".join(
            f"<th class='sortable' data-col='{1 + i * len(runs) + j}'>"
            f"{html.escape(run['label'])}</th>"
            for i in range(len(sizes)) for j, run in enumerate(runs)) + "</tr>")
    else:
        out.append(f"<tr><th class='name sortable' data-col='0'>{row_header}</th>" + "".join(
            f"<th class='sortable' data-col='{i + 1}'>{html.escape(s)}</th>"
            for i, s in enumerate(sizes)) + "</tr>")

    baseline = runs[0]
    for ridx, name in enumerate(rows_order):
        cells = [f"<td class='name'>{html.escape(name)}</td>"]
        for size in sizes:
            key = (suite, name, size)
            rows = {run["label"]: run["results"].get(key) for run in runs}
            completed = [r["median_s"] for r in rows.values()
                         if r is not None and not r.get("timed_out")]
            best = min(completed) if completed else None
            base_row = baseline["results"].get(key)
            for run in runs:
                r = rows[run["label"]]
                if r is None:
                    cells.append(f"<td class='missing' data-s='{SORT_MISSING}'>&mdash;</td>")
                    continue
                if r.get("timed_out"):
                    if r.get("instances_attempted"):
                        detail = ("no sampled profile finished within the "
                                  f"{html.escape(format_time(r['median_s']))} timeout")
                    else:
                        detail = f"exceeded the {html.escape(format_time(r['median_s']))} timeout"
                    cells.append(
                        f"<td class='timeout' data-s='{SORT_TIMEOUT + r['median_s']}' "
                        f"title='{detail}'>timeout</td>")
                    continue
                m = r["median_s"]
                cls = " class='best'" if multi and m == best and len(completed) > 1 else ""
                cell = html.escape(format_time(m))
                if (multi and run is not baseline and base_row
                        and not base_row.get("timed_out") and base_row["median_s"]):
                    cell += ratio_badge(m / base_row["median_s"])
                cells.append(f"<td{cls} data-s='{m!r}'>{cell}</td>")
        out.append(f"<tr data-idx='{ridx}'>" + "".join(cells) + "</tr>")
    out.append("</table></div>")
    return "\n".join(out)


def render_env(runs):
    fields = ["label", "timestamp", "python", "numpy", "numba",
              "prefsampling", "pref_voting", "platform"]
    out = ["<table class='envtable'>",
           "<tr>" + "".join(f"<th>{f}</th>" for f in fields) + "</tr>"]
    for run in runs:
        meta = dict(run["meta"])
        meta.setdefault("label", run["label"])
        out.append("<tr>" + "".join(
            f"<td>{html.escape(str(meta.get(f, '—')))}</td>" for f in fields) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def render_conclusions(runs):
    """When comparing exactly two runs, an executive-summary panel:
    time-weighted suite totals, the regressions/improvements that matter in
    absolute time, and timeout changes.  Per-cell ratios on microsecond
    entries are noise; this panel is the altitude to read first."""
    if len(runs) != 2:
        return ""
    base, other = runs
    common = [k for k in base["results"]
              if k in other["results"]
              and base["results"][k].get("median_s")
              and other["results"][k].get("median_s")
              and not base["results"][k].get("timed_out")
              and not other["results"][k].get("timed_out")]

    # 1. time-weighted totals per suite
    totals = {}
    for k in common:
        suite = k[0]
        b, n = base["results"][k]["median_s"], other["results"][k]["median_s"]
        tb, tn = totals.get(suite, (0.0, 0.0))
        totals[suite] = (tb + b, tn + n)
    suite_rows = []
    for suite in [s for s in SUITE_ORDER if s in totals] + \
                 [s for s in totals if s not in SUITE_ORDER]:
        tb, tn = totals[suite]
        if tb <= 0:
            continue
        suite_rows.append(
            "<tr><td class='name'>"
            f"{html.escape(SUITE_TITLES.get(suite, suite))}</td>"
            f"<td>{format_time(tb)}</td><td>{format_time(tn)}</td>"
            f"<td>{ratio_badge(tn / tb)}</td></tr>")

    # 2/3. regressions and improvements that matter in absolute time
    deltas = []
    for k in common:
        b, n = base["results"][k]["median_s"], other["results"][k]["median_s"]
        deltas.append((k, b, n, n - b))
    REL, ABS_S = 1.25, 0.001
    regs = sorted([d for d in deltas if d[3] > ABS_S and d[2] / d[1] > REL],
                  key=lambda d: -d[3])
    imps = sorted([d for d in deltas if -d[3] > ABS_S and d[1] / d[2] > REL],
                  key=lambda d: d[3])

    def delta_rows(items, sign):
        rows = []
        for (suite, name, params), b, n, delta in items[:12]:
            rows.append(
                "<tr><td class='name'>"
                f"{html.escape(name)} <span class='sw'>[{html.escape(params)}, "
                f"{html.escape(SUITE_TITLES.get(suite, suite))}]</span></td>"
                f"<td>{format_time(b)}</td><td>{format_time(n)}</td>"
                f"<td>{sign}{format_time(abs(delta))}</td>"
                f"<td>{ratio_badge(n / b)}</td></tr>")
        return rows

    # 4. timeout changes
    new_to, gone_to = [], []
    for k in base["results"]:
        if k in other["results"]:
            bt = bool(base["results"][k].get("timed_out"))
            nt = bool(other["results"][k].get("timed_out"))
            if nt and not bt:
                new_to.append(k)
            elif bt and not nt:
                gone_to.append(k)

    b_lab, o_lab = html.escape(base["label"]), html.escape(other["label"])
    out = ["<h2 id='conclusions'>Conclusions</h2>",
           "<p class='note'>Read this panel first. Per-cell ratios on "
           "microsecond-scale entries are call overhead, not workload "
           "changes; what matters is total time (below) and any entry that "
           "got slower by an amount you would feel in a real experiment. "
           "The <em>experiments</em> suite is the closest proxy for real "
           "research workloads.</p>",
           "<h3>Total time per suite (sum of medians, common benchmarks)</h3>",
           "<table class='sortable'><tr><th>suite</th>"
           f"<th>{b_lab}</th><th>{o_lab}</th><th>ratio</th></tr>",
           *suite_rows, "</table>",
           f"<h3>Regressions &gt; {REL:.2f}x and &gt; 1&nbsp;ms ({len(regs)})</h3>"]
    if regs:
        out += ["<table class='sortable'><tr><th>benchmark</th>"
                f"<th>{b_lab}</th><th>{o_lab}</th><th>slower by</th><th>ratio</th></tr>",
                *delta_rows(regs, "+"), "</table>"]
        if len(regs) > 12:
            out.append(f"<p class='note'>&hellip; and {len(regs) - 12} more.</p>")
    else:
        out.append("<p class='note'>None.</p>")
    out.append(f"<h3>Largest improvements ({len(imps)} &gt; {REL:.2f}x and &gt; 1&nbsp;ms)</h3>")
    if imps:
        out += ["<table class='sortable'><tr><th>benchmark</th>"
                f"<th>{b_lab}</th><th>{o_lab}</th><th>faster by</th><th>ratio</th></tr>",
                *delta_rows(imps, "&minus;"), "</table>"]
    else:
        out.append("<p class='note'>None.</p>")
    if new_to or gone_to:
        out.append("<h3>Timeout changes</h3><ul>")
        for suite, name, params in sorted(new_to):
            out.append(f"<li>NEW timeout in {o_lab}: {html.escape(name)} "
                       f"[{html.escape(params)}, {html.escape(suite)}]</li>")
        for suite, name, params in sorted(gone_to):
            out.append(f"<li>no longer times out in {o_lab}: {html.escape(name)} "
                       f"[{html.escape(params)}, {html.escape(suite)}]</li>")
        out.append("</ul>")
    else:
        out.append("<p class='note'>Timeout behavior identical in both runs.</p>")
    return "\n".join(out)


def make_report(runs, title):
    suites = ordered_unique(
        [s for s in SUITE_ORDER if any((s == r["suite"]) for run in runs for r in run["raw"])]
        + [r["suite"] for run in runs for r in run["raw"]])

    toc = " &middot; ".join(
        f'<a href="#{html.escape(s)}">{html.escape(SUITE_TITLES.get(s, s))}</a>'
        for s in suites)

    body = [
        f"<h1>{html.escape(title)}</h1>",
        f"<p class='note'>Generated {time.strftime('%Y-%m-%d %H:%M:%S')}"
        + (f" &mdash; baseline run: <strong>{html.escape(runs[0]['label'])}</strong>"
           if len(runs) > 1 else "") + "</p>",
        render_env(runs),
        f"<p class='note'>{toc}</p>",
        render_conclusions(runs),
        ABOUT,
    ]
    for suite in suites:
        body.append(render_suite(suite, runs))

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
        f"<body><div class='page'>{''.join(body)}</div>{SCRIPT}</body></html>")


def resolve_baseline(paths, baseline):
    """Move the baseline run (by label or path fragment) to the front."""
    if baseline is None:
        for p in paths:
            if "numba-baseline" in os.path.basename(p):
                return [p] + [q for q in paths if q != p]
        return paths
    for p in paths:
        if baseline in os.path.basename(p):
            return [p] + [q for q in paths if q != p]
    raise SystemExit(f"No results file matching baseline {baseline!r} in: {paths}")


def main():
    parser = argparse.ArgumentParser(description="Generate the HTML benchmark report")
    parser.add_argument("results", nargs="*",
                        help="results JSON files (default: all in benchmarks/results/, "
                             "ordered by modification time)")
    parser.add_argument("--baseline", default=None,
                        help="label / filename fragment of the baseline run "
                             "(default: numba-baseline if present, else the first file)")
    parser.add_argument("-o", "--output",
                        default=os.path.join(HERE, "report.html"))
    parser.add_argument("--title", default="pref_voting benchmarks")
    args = parser.parse_args()

    paths = args.results or sorted(
        (p for p in glob.glob(os.path.join(RESULTS_DIR, "*.json"))
         if os.path.basename(p) != "analyses.json"),
        key=os.path.getmtime)
    if not paths:
        raise SystemExit("No results files found. Run benchmarks/run_benchmarks.py first.")
    paths = resolve_baseline(paths, args.baseline)

    runs = [load_run(p) for p in paths]
    report = make_report(runs, args.title)
    with open(args.output, "w") as f:
        f.write(report)
    print(f"Report written to {args.output}")
    print(f"Runs included (baseline first): {', '.join(r['label'] for r in runs)}")


if __name__ == "__main__":
    main()
