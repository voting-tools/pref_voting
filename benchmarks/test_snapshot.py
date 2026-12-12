"""Coverage and semantics of the published workload. No wall-clock thresholds."""

from argparse import Namespace
from collections import Counter

import numpy as np
import pytest

import panels
import simulation
import snapshot
import spatial


def test_method_coverage():
    discovered = dict(snapshot.methods())
    assert set(snapshot.registry) <= set(discovered.values())
    for method in ("ranked_pairs", "river"):
        assert f"margin_based_methods.{method}" in discovered
        assert f"margin_based_methods.{method}_with_test" not in discovered
    cases = list(snapshot.method_cases(4, 10, 1))
    assert set(discovered) == {key for _, _, _, key, _ in cases}
    assert len({(kind, key) for kind, _, _, key, _ in cases}) == len(cases)
    assert {discovered[key] for _, _, _, key, registered in cases if registered} == set(snapshot.registry)
    assert snapshot.inputs(discovered["scoring_methods.borda_for_profile_with_ties"]) == ["Truncated"]
    assert snapshot.inputs(discovered["grade_methods.approval"]) == ["Grades · binary"]
    assert snapshot.inputs(discovered["grade_methods.cumulative_voting"]) == ["Grades · cumulative"]


def test_input_types_and_seeds():
    for kind in ("Complete PWT", "Truncated", "Tied & partial"):
        profile = snapshot.make_input(kind, 5, 10, 67)
        other = snapshot.make_input(kind, 5, 10, 67)
        assert profile.candidates == list(range(5))
        assert profile.rankings_as_dicts_counts == other.rankings_as_dicts_counts
        if kind == "Tied & partial":
            assert all(len(r.rmap) == 4 and r.has_overvote() for r in profile.rankings)


def test_dont_time_missing_results():
    def error():
        raise ValueError("bad input")

    def timeout():
        raise snapshot.BenchTimeout(1)

    for calls, status in [([error], "error"), ([timeout], "timeout"), ([lambda: None], "error")]:
        result = snapshot.measure(calls, 1, 1, 1)
        assert result["status"] == status and result["median_s"] is None
    result = snapshot.measure([lambda: [0], lambda: None, error, timeout], 1, 1, 1)
    assert result["status"] == "partial"
    assert result["completed"] == result["timeouts"] == 1
    assert result["errors"] == 2 and result["declined"] == 0
    assert result["error"] == "Returned None"
    assert result["planned"] == 4 and result["median_s"] is not None
    assert result["seeds"] == {"errors": [43, 44], "timeouts": [45]}


def test_absolute_majority_is_the_only_empty_winner_exception():
    from pref_voting.other_methods import absolute_majority
    from pref_voting.profiles import Profile
    cycle = Profile([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    assert absolute_majority(cycle) == []
    calls = [lambda: absolute_majority(cycle), lambda: [1]]
    valid = snapshot.measure(calls, 1, 1, 1, method=snapshot.ABSOLUTE_MAJORITY)
    assert valid["status"] == "ok" and valid["completed"] == 2
    assert valid["no_majority"] == 1 and valid["errors"] == valid["empty"] == 0
    assert valid["seeds"] == {"no_majority": [42]}
    invalid = snapshot.measure(calls, 1, 1, 1, method="example.any_other_method")
    assert invalid["status"] == "partial" and invalid["completed"] == 1
    assert invalid["errors"] == invalid["empty"] == 1
    assert invalid["seeds"] == {"empty": [42]}
    no_times = snapshot.measure([lambda: []], 1, 1, 1)
    assert no_times["status"] == "error" and no_times["median_s"] is None
    invalid = snapshot.measure([lambda: None], 1, 1, 1, method=snapshot.ABSOLUTE_MAJORITY)
    assert invalid["status"] == "error" and invalid["median_s"] is None


def test_default_grid_and_suites():
    assert set(snapshot.SIZES) == {f"{c}x{v}" for c in range(3, 11)
                                   for v in (10, 11, 100, 101, 1000, 1001, 10000, 10001)}
    args = Namespace(sizes=snapshot.SIZES, suite=snapshot.SUITES)
    parts = list(snapshot.split_sizes(args))
    assert sorted(x for p in parts for x in p.sizes) == sorted(snapshot.SIZES)
    assert sum("panels" in p.suite for p in parts) == 1
    assert sum("simulation" in p.suite for p in parts) == 1
    assert not any("spatial" in p.suite for p in parts)  # Run once, outside the size grid.
    methods = dict(snapshot.methods())
    groups = {m: snapshot.method_group(m) for m in methods.values()}
    for category, entries, field in [
        ("probabilistic", snapshot.config.probabilistic_methods(), "vm"),
        ("grading", snapshot.config.grade_methods(), "vm"),
        ("swf", snapshot.config.swf_methods(), "swf"),
        ("utility", snapshot.config.utility_methods(), "vm"),
    ]:
        assert all(groups[entry[field]] == category for entry in entries)


def test_utility_methods_distinguish_winners_and_rankings():
    cases = list(snapshot.method_cases(4, 10, 1, "utility_methods."))
    assert {kind for kind, *_ in cases} == {"Utility"}
    assert len({name for _, name, *_ in cases}) == len(cases)
    names = {key: name for _, name, _, key, _ in cases}
    assert names["utility_methods.nash"] == "Nash (winners)"
    assert names["utility_methods.nash_ranking"] == "Nash (ranking)"
    assert all(snapshot.method_group(calls[0].func) == "utility" for _, _, calls, _, _ in cases)


def test_multiwinner_methods():
    from inspect import signature

    methods = dict(snapshot.methods())
    multiwinner = {key for key, method in methods.items()
                   if snapshot.method_group(method) == "multiwinner"}
    assert multiwinner == {key for key, method in methods.items()
                           if "num_seats" in signature(method).parameters}
    assert "proportional_methods.stv_meek" in multiwinner
    assert "proportional_methods.approval_stv" in multiwinner
    assert "proportional_methods.cpo_stv" in multiwinner
    assert all(signature(methods[key]).parameters["num_seats"].default == 2
               for key in multiwinner)
    assert snapshot.method_group(methods["scoring_methods.plurality"]) == "voting"


def test_operations_and_generators():
    ops = {(kind, name): fn for kind, name, fn in snapshot.operation_cases(4, 10)}
    pairs = ops["PairwiseProfile", "PairwiseProfile construction"]()
    assert pairs.num_voters == 10 and pairs.candidates == list(range(4))
    assert all(b.num_comparisons() == 1 for b in pairs.pairwise_comparisons)
    assert sum(pairs.support(a, b) for a in pairs.candidates for b in pairs.candidates) == 10
    assert ops["PairwiseProfile", "margin"]() == pairs.margin(0, 1)
    assert ops["Truncated", "ProfileWithTies construction"]().candidates == list(range(4))
    assert {"Profile", "Complete PWT", "GradeProfile", "PairwiseProfile"} <= {k for k, _ in ops}
    args = Namespace(sizes=["4x10"], suite=["generators"])
    cases = list(snapshot.cases(args))
    assert all(suite == "generators" and size == "4x10" for suite, size, *_ in cases)
    generated = cases[0][4]()
    assert generated.num_cands == 4 and generated.num_voters == 10


@pytest.mark.parametrize("width", [5, 25, 100])
def test_panels(width):
    ballots, ids, priority, first = panels.panel(width, 0)
    assert ballots.shape == ids.shape == first.shape == (500 // width, width)
    assert sorted(priority) == list(range(100))
    assert Counter(ids.ravel()) == {c: 5 for c in range(100)}
    for actual, repeated in zip((ballots, ids, priority, first), panels.panel(width, 0)):
        np.testing.assert_array_equal(actual, repeated)
    ops = panels.operations(width, 0)
    assert len(ops) == 5
    for select in ops.values():
        selected = select()
        assert len(selected) == len(set(selected)) == 10
        assert set(selected) <= set(range(100))


def test_project_shortlists():
    # Ordered IDs from shortlisting_repo's talk_fixed_budget.panel(0),
    # individual reviewer shifts, 25 grades per reviewer, seed 20261206.
    expected = {
        "Minimax top 10": [80, 62, 90, 45, 81, 30, 11, 6, 24, 39],
        "Borda top 10": [80, 62, 81, 24, 19, 30, 54, 90, 11, 6],
        "Copeland top 10": [62, 80, 30, 24, 81, 19, 54, 90, 11, 89],
        "Plurality top 10": [30, 81, 90, 13, 23, 11, 24, 47, 86, 89],
        "Approval top 10": [80, 24, 90, 30, 32, 54, 67, 62, 19, 45],
    }
    ops = panels.operations(25, 0)
    assert ops.keys() == expected.keys()
    for name, ids in expected.items():
        np.testing.assert_array_equal(ops[name](), ids)


def test_tied_winners_and_ungraded_candidates():
    # Removing 0 and 3 together lets 1 defeat 2 in the next round.
    assignments = np.array([[0, 1]] * 8 + [[0, 2]] + [[1, 2]] * 3)
    _, profile = panels.grade_profiles(np.tile([4, 0], (len(assignments), 1)), assignments, 4)
    assert panels.minimax_tiers(profile) == {0: 0, 3: 0, 1: -1, 2: -2}
    np.testing.assert_array_equal(panels.rank(np.zeros(4), np.array([2, 1, 3, 0])), [2, 1, 3, 0])


def test_shortlisting_ignores_omissions_and_counts_grade_zero():
    # One reviewer gave 4 to two candidates and 0 to another, omitting the fourth.
    grades, profile = panels.grade_profiles(np.array([[4, 0, 4]]), np.array([[0, 1, 2]]), 4)
    assert grades.avg(1) == 0 and grades.avg(3) is None
    assert profile.candidates == [0, 1, 2, 3]
    assert not profile.using_extended_strict_preference
    assert profile.support(0, 1) == profile.support(2, 1) == 1
    assert profile.support(0, 2) == profile.support(2, 0) == 0
    for candidate in (0, 1, 2):
        assert profile.support(candidate, 3) == profile.support(3, candidate) == 0
    assert profile.tops_scores(score_type="approval") == {0: 1, 1: 0, 2: 1, 3: 0}


def test_archived_shortlisting_trial():
    # Trial 0 from shortlisting_repo/results/checks/talk_gaps_panels.npz.
    # Rows are fixed, shared, individual and Gaps. Columns follow simulation.METHODS.
    outcomes = simulation.fixed_panel(0)
    np.testing.assert_array_equal(outcomes[:, :, 0], [
        [4, 5, 5, 5, 5, 4, 4, 2], [6, 6, 6, 6, 4, 5, 4, 2],
        [4, 5, 6, 5, 4, 4, 3, 3], [5, 5, 5, 6, 5, 5, 6, 4],
    ])
    np.testing.assert_array_equal(outcomes[:, :, 1], [
        [1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1, 0],
    ])


def test_simulation_measurements():
    tasks = simulation.operations(25, 0)
    assert "One full Shortlisting trial" in tasks
    assert "One full Shortlisting trial" not in simulation.operations(5, 0)
    scores, margins, _ = tasks["All eight scores"]()
    assert set(scores) == set(simulation.METHODS)
    np.testing.assert_array_equal(margins, tasks["Build ProfileWithTies from existing rankings"]().margin_matrix)
    for name, key in [("Mean grade per candidate", "mean"), ("Median grade per candidate", "median"),
                      ("Approval scores", "plurality")]:
        actual = tasks[name]()
        np.testing.assert_array_equal([actual[c] for c in range(100)], scores[key])
    calls = []
    result = snapshot.measure([lambda i=i: calls.append(i) or True for i in range(2)],
                              1, 1, 1, first_id=0, passes=simulation.PASSES)
    assert calls == [0, 0, 1, 0, 1, 0, 1]  # One warm-up, three passes.
    assert result["completed"] == result["planned"] == 6


def test_spatial_top_three_is_separate_from_shortlisting():
    full = spatial.ProfileWithTies([{0: 1, 1: 2, 2: 3, 3: 4, 4: 5}], rcounts=[7])
    truncated = spatial.top_three(full)
    assert truncated.candidates == full.candidates and truncated.num_voters == 7
    assert truncated.rankings_as_dicts_counts[0] == [{0: 1, 1: 2, 2: 3}]
    for c in (0, 1, 2):
        for omitted in (3, 4):
            assert truncated.support(c, omitted) == 7
            assert truncated.support(omitted, c) == 0
    assert truncated.support(3, 4) == truncated.support(4, 3) == 0
    assert full.margin(3, 4) == 7 and not full.using_extended_strict_preference


def test_spatial_experiment():
    expected = {spatial.FULL: [], spatial.TOP: []}
    for model in spatial.generate(4, 42):
        utilities = model.to_utility_profile(utility_function=spatial.quadratic_utility)
        full = utilities.to_ranking_profile()
        assert isinstance(full, spatial.ProfileWithTies)
        assert full.num_voters == 101 and len(full.candidates) == 5
        for kind, profile in [(spatial.FULL, full), (spatial.TOP, spatial.top_three(full))]:
            winner = profile.condorcet_winner()
            if winner is not None:
                expected[kind].append({name: fn(profile) == [winner] for name, fn in spatial.METHODS.items()})
    rows, info = spatial.run(42, 2, count=4)
    assert len(rows) == 20 and info["elections"] == 4
    assert info["elapsed_s"] >= sum(info["stages_s"].values())
    for row in rows:
        subset = expected[row["input"]]
        assert row["status"] == "ok" and row["completed"] == 4
        assert row["cw_count"] == len(subset)
        assert row["wins"] == sum(r[row["name"]] for r in subset)
        assert row["efficiency"] == row["wins"] / len(subset)


def test_spatial_efficiency_counts_only_sole_winners(monkeypatch):
    monkeypatch.setattr(spatial, "METHODS", {
        "All tied": lambda p: p.candidates,
        "Empty": lambda p: [],
    })
    rows, _ = spatial.run(42, 2, count=3)
    for row in rows:
        if row["name"] == "All tied":
            assert row["cw_count"] > 0 and row["efficiency"] == 0
        else:
            assert row["errors"] == 3 and row["status"] == "error"
            assert row["efficiency"] is None and row["median_s"] is None


def test_export_embeds_the_same_run_without_executing_label(tmp_path):
    import json

    output = tmp_path / "fixed.json"
    report = tmp_path / "fixed.html"
    meta = {"label": "</script><b>a label</b>"}
    rows = [{"name": "Minimax", "median_s": 1e-5}]
    snapshot.save_run(meta, rows, output, html=report)
    html = report.read_text(encoding="utf8")
    inline = html.split("<script>const baseline = ", 1)[1].split("</script>", 1)[0]
    assert meta["label"] not in html
    assert 'src="baseline.js"' not in html
    assert '<body class="standalone">' in html
    public = (snapshot.REPORT_DIR / "index.html").read_text(encoding="utf8")
    assert '<body class="standalone">' not in public
    assert json.loads(inline) == json.loads(output.read_text(encoding="utf8"))


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("separate", [False, True])
def test_update_keeps_previous_results(tmp_path, monkeypatch, capsys, quick, separate):
    from unittest.mock import patch
    import update_benchmarks as update

    source = tmp_path / "pref_voting" if separate else tmp_path
    root = tmp_path / "benchmark-files" if separate else tmp_path
    (source / "pref_voting").mkdir(parents=True)
    (source / "pref_voting/__init__.py").touch()
    (root / "benchmarks").mkdir(parents=True)
    report = root / "report"
    report.mkdir()
    (report / "index.html").touch()
    (report / "baseline.js").write_text('const baseline = {"old": true}\n')
    monkeypatch.setattr(update, "ROOT", root)
    monkeypatch.setattr(update, "REPORT", report)
    monkeypatch.setattr(update.sys, "argv", ["update_benchmarks.py"] + (["--quick"] if quick else []))
    with patch.object(update.subprocess, "run") as run:
        run.return_value.returncode = 0
        update.main()
    command = run.call_args.args[0]
    assert run.call_args.kwargs["cwd"] == root
    assert run.call_args.kwargs["env"]["PYTHONPATH"] == str(source)
    assert run.call_args.kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    output = capsys.readouterr().out
    assert str(source / "pref_voting") in output
    assert str(report / "baseline.js") in output
    assert ("Baseline unchanged" if quick else "Baseline updated") in output
    folder, = (root / "benchmarks/runs").iterdir()
    assert str(folder / "results.json") in command
    assert str(folder / "report.html") in command
    assert run.call_args.kwargs["env"]["PYTHONHASHSEED"] == "0"
    if quick:
        assert "--docs" not in command and "5x101" in command
        assert not (folder / "previous.json").exists()
    else:
        assert "--docs" in command and "--method" not in command and "--sizes" not in command
        assert (folder / "previous.json").read_text() == '{"old": true}\n'


def test_failed_export_preserves_docs(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "REPORT_DIR", tmp_path)
    baseline = tmp_path / "baseline.js"
    baseline.write_text("previous results")
    # The missing report template makes the HTML export fail.
    with pytest.raises(FileNotFoundError):
        snapshot.save_run({}, [{}], tmp_path / "results.json", docs=True, html=tmp_path / "report.html")
    assert baseline.read_text() == "previous results"
