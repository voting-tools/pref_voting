"""Coverage and semantics of the published workload. No wall-clock thresholds."""

from argparse import Namespace

import numpy as np
import pytest

import snapshot
import sparse_profiles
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
    assert sum("sparse" in p.suite for p in parts) == 1
    assert "panels" not in snapshot.SUITES and "simulation" not in snapshot.SUITES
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
def test_sparse_inputs(width):
    ballots = sparse_profiles.ballots(width, 42)
    complete = sparse_profiles.ballots(100, 42)
    assert len(ballots) == 100
    assert ballots == sparse_profiles.ballots(width, 42)
    assert ballots != sparse_profiles.ballots(width, 43)
    for ballot, full in zip(ballots, complete):
        assert len(ballot) == width
        assert ballot == dict(list(full.items())[:width])
        assert set(ballot.values()) <= set(range(5))


def test_sparse_operations_are_library_calls():
    from functools import partial

    operations = sparse_profiles.operations(5, 42)
    # If the checkout has no score function, omit its rows.
    score_rows = [name for name in operations if name.startswith("marginal_borda_scores")]
    if hasattr(sparse_profiles.scoring_methods, "marginal_borda_scores"):
        assert len(score_rows) == 2
        for name in score_rows:
            assert operations[name].func is sparse_profiles.scoring_methods.marginal_borda_scores
    else:
        assert not score_rows
    for call in operations.values():
        fn = call.func if isinstance(call, partial) else call
        if fn is getattr:
            assert isinstance(call.args[0], snapshot.ProfileWithTies)
            assert call.args[1] == "margin_matrix"
        else:
            assert fn.__module__.startswith("pref_voting.")
    assert operations["GradeProfile.avg_grade_function()"].__func__ is snapshot.GradeProfile.avg_grade_function


def test_sparse_scores_use_ordinary_strict_preference(monkeypatch):
    # One voter gives 0 a grade of zero, ties 1 and 2 above it, and omits 3.
    monkeypatch.setattr(sparse_profiles, "ballots", lambda width, seed: [{0: 0, 1: 4, 2: 4}])
    ops = sparse_profiles.operations(3, 42)
    average = ops["GradeProfile.avg_grade_function()"]()
    assert average(0) == 0 and average(3) is None
    p = ops["GradeProfile.to_ranking_profile()"]()
    assert p.candidates == list(range(100))
    assert not p.using_extended_strict_preference
    assert p.margin(1, 0) == p.margin(2, 0) == 1
    assert p.margin(1, 2) == 0
    for c in (0, 1, 2):
        assert p.support(c, 3) == p.support(3, c) == 0
    assert ops["borda(algorithm='marginal') (first call)"]() == [1, 2]
    assert ops["borda(algorithm='marginal') (saved matrix)"]() == [1, 2]
    assert ops["tops_scores(score_type='approval')"]()[1] == 1
    assert ops["tops_scores(score_type='split')"]()[1] == 0.5


def test_sparse_first_calls_are_independent():
    ops = sparse_profiles.operations(5, 43)
    names = ["ProfileWithTies.margin_matrix", "borda(algorithm='marginal')"]
    if hasattr(sparse_profiles.scoring_methods, "marginal_borda_scores"):
        names.append("marginal_borda_scores()")
    for name in names:
        first = ops[name + " (first call)"]
        saved = ops[name + " (saved matrix)"]
        assert first.args[0]._margin_cache is None
        assert saved.args[0]._margin_cache is not None
        np.testing.assert_equal(first(), saved())
        # The earlier Borda implementation summed margins directly.
        # Only the property itself must populate the cache.
        if name == "ProfileWithTies.margin_matrix":
            assert first.args[0]._margin_cache is not None


def test_sparse_warmup_uses_a_separate_profile():
    ops = sparse_profiles.operations(5, 42)
    name = "ProfileWithTies.margin_matrix (first call)"
    first = ops[name]
    warmup = sparse_profiles.operations(5, 41)[name]
    observed = []

    def score():
        observed.append(first.args[0]._margin_cache is None)
        return first()

    result = snapshot.measure([score], 1, 2, 5, warmup=warmup)
    assert result["completed"] == result["planned"] == 1
    assert observed == [True]
    assert warmup.args[0]._margin_cache is not None


def test_sparse_suite_times_only_library_operations():
    args = Namespace(sizes=["3x10", "4x10"], suite=["sparse"], samples=1,
                     repeat=1, budget=5, timeout=2, docs=False, jobs=1)
    rows = snapshot.run_cases(args)
    names = set(sparse_profiles.operations(5, 42))
    assert {(r["size"], r["name"]) for r in rows} == {
        (str(width), name) for width in sparse_profiles.WIDTHS for name in names
    }
    assert len(rows) == len(names) * 3
    assert all(r["status"] == "ok" and r["completed"] == 1 for r in rows)


def test_spatial_top_three_uses_extended_preference():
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
