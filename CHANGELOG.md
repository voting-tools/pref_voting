# Changelog

All notable changes to **pref_voting** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions are numbered sequentially; this project does **not** follow strict Semantic Versioning. Because pref_voting is a research package that updates frequently, breaking changes may appear in ordinary releases.  They are marked **⚠ breaking** below so users can check before upgrading.


## [Unreleased]

None
## [1.20.1] - 2026-12-15

### Added

- `Profile.remove_candidates()` accepts `overwrite_cmap=True` to use the new candidate IDs as display names.

### Changed

- **⚠ breaking** `PairwiseProfile` now raises `ValueError` if the number of entries in `rcounts` differs from the number of ballots. Supply one count per ballot, even if a ballot contains several comparisons. Omitting `rcounts` still assigns one voter to each ballot.

### Fixed

- `ProfileWithTies.add_unranked_candidates()` preserves voter counts and adds them together when two rankings become identical.
- `ProfileWithTies.anonymize()` preserves the full candidate set, including candidates whom no voter ranked. This applies to both strict and extended strict preference.
- `Profile.remove_candidates()` keeps each remaining candidate’s original name by default, including numerical names. It still returns the new profile and a dictionary mapping each new candidate ID to its original ID.
- `Profile.randomly_truncate()` preserves the full candidate set and candidate names, even when every voter omits a candidate.
- `GradeProfile.min()` and `GradeProfile.max()` ignore ballots with zero voters. A grade of zero still counts when at least one voter submitted it. Both methods return `None` if nobody graded the candidate.

## [1.20.0] - 2026-12-15

### Changed

- The standard installation of `pref_voting` no longer requires Numba or llvmlite. The optional VoteKit interface can still install both packages.
- `Profile` uses NumPy to count voters at each rank and compute pairwise support. `Profile.borda_scores()` now sums each candidate’s support against the other candidates. If you pass `curr_cands`, only those candidates count.
- Plurality, Anti-Plurality, and Bucklin reuse rank counts for the full profile. Instant Runoff, Coombs, Baldwin, and Nanson now use the same scoring methods as `Profile` in each round.
- For a `GradeProfile`, `marginal_borda_scores()` now computes scores directly from the submitted grades without building the full margin matrix. Each ballot contributes only to comparisons between candidates it grades.
- `SpatialProfile.to_utility_profile()` reuses voter and candidate positions when evaluating built-in utility functions. Mixed RM, Shepsle, and Matthews now use SciPy and Python. Their formulas and default parameters are unchanged.
- `Profile` converts integer voter counts to signed 64-bit integers when creating or loading a profile. It raises `OverflowError` if an unsigned 64-bit count exceeds `2**63 - 1`.

### Removed

- **⚠ breaking** Removed `isin` from `pref_voting.profiles` and `pref_voting.voting_method`. Remove the import and replace `isin(arr, val)` with `val in arr`.
- **⚠ breaking** Removed the obsolete `pref_voting.pref_grade_profile_OLD` module. Import `PrefGradeProfile` from `pref_voting.pref_grade_profile`.

### Fixed

- `matthews_utility()` now gives the same result for a reversed NumPy array such as `position[::-1]` and a copy of that array.


## [1.19.2] - 2026-12-14

> This entry covers all changes since 1.19.0. ⚠ breaking changes affect Profile.margin_matrix, MarginGraph.margin_matrix, and the benchmark runner’s --suite options.

### Added

- PairwiseProfile now provides margin_matrix, strength_matrix(), and cand_to_cindex(), consistent with Profile, ProfileWithTies, and MarginGraph.
- GradeProfile now provides margin_matrix and strength_matrix(). By default, a voter contributes to a pairwise margin only if they graded both candidates. Equal grades contribute nothing. A submitted zero counts as a grade. The matrix respects grade_order, and strength_matrix() accepts curr_cands and a custom strength_function.
- scoring_methods.marginal_borda_scores(edata, curr_cands=None) returns a dictionary mapping each candidate to the sum of their margins against the other candidates. When you supply curr_cands, only the listed candidates receive scores and count as opponents.
- You can now call marginal_borda_scores(gp) and minimax_scores(gp) directly on a GradeProfile to compute scores from its pairwise margins. Neither call requires conversion to a ProfileWithTies.
- New regression tests cover ties, omitted candidates, custom grade orders, curr_cands, and switching between strict and extended strict preference.

### Changed

- ⚠ breaking Profile.margin_matrix and MarginGraph.margin_matrix now return NumPy arrays. Use .tolist() if a list of lists is needed.
- ⚠ breaking MarginGraph.margin_matrix is now a read-only property that returns a copy of the stored margin matrix. Modifying the returned array no longer changes the graph.
- ⚠ breaking The benchmark runner replaces --suite panels and --suite simulation with --suite sparse. Older JSON files still open in the report, which skips their two Shortlisting sections.
- Improved the performance of strength_matrix() in Profile, ProfileWithTies, and MarginGraph, particularly when restricting attention to a subset of candidates using curr_cands. The rows and columns of the returned matrix follow the order of the candidates in curr_cands.
- ProfileWithTies counts pairwise support by processing groups of tied candidates together. Ordinary strict preference still compares only ranked candidates. Extended strict preference also places every ranked candidate above every unranked candidate.
- ProfileWithTies.margin_matrix builds the matrix more efficiently from stored support counts and saves it on the first request. Subsequent requests return a copy. Calling use_strict_preference() or use_extended_strict_preference() discards the saved matrix.
- ProfileWithTies.tops_scores() identifies the highest-ranked candidates once per ranking for both approval and split scoring.
- ProfileWithTies.copeland_scores() uses the margin matrix and NumPy to total each candidate’s points more efficiently on larger profiles. It preserves the order of addition and supports custom scores, including fractional points.
- Ranking.to_indiff_list() groups candidates by rank in one pass and preserves their original order within each tie.
- Grade and Utility now group tied candidates more efficiently in sorted_domain() and when converting grades or utilities to rankings.
- Comparisons between grades and between utilities avoid repeated checks that both candidates belong to the domain.
- GradeProfile.avg_grade_function() computes all candidates’ averages in one pass over the submitted grades. Each candidate’s average includes only the voters who graded that candidate.
- GradeProfile.median() counts voters at each grade without expanding repeated ballots into individual votes. It respects the specified grade order and preserves the options for selecting or averaging the two middle grades.
- borda(edata, algorithm="marginal") now uses marginal_borda_scores() to find the winners. For a ProfileWithTies, both calls use the profile’s current preference rule.
- minimax() uses minimax_scores() for the default margin calculation. On election data with a margin matrix, minimax_scores() finds each candidate’s worst loss from that candidate’s row, restricted to curr_cands when supplied. Custom strength functions and support-based scores remain available.
- swf_from_vm() uses the ranking built so far to identify the remaining candidates more efficiently between rounds.
- The Sparse profiles section times individual library operations with 100 candidates and 100 voters, each grading 5, 25, or 100 candidates. A separate warm-up profile keeps first-call timings independent of timings that reuse a saved margin matrix. See the benchmark guide (benchmarks/README.md#sparse-profiles).

### Fixed

- MarginGraph now correctly handles weighted edges supplied as an iterator.
- MarginGraph now correctly handles margins supplied as unsigned NumPy integers when computing the margin in the opposite direction.
- GradeProfile.has_grade(c) now ignores ballots with zero voters. If no voter graded c, avg(c), sum(c), and median(c) return None. A submitted grade of zero still counts.
- Corrected the GradeProfile.margin() documentation. Under ordinary strict preference, the margin is zero when no voter graded both candidates. The calculation is unchanged.

## [1.19.0] - 2026-12-13

> This release includes one **⚠ breaking** change to input validation in `ProfileWithTies`.

### Added

- An interactive performance report in the documentation covers voting methods, profile operations, generators, Shortlisting, and polarized spatial elections. Filter by profile type, number of candidates, or number of voters, sort by median time, and see which cases timed out.
- Run `python3 benchmarks/update_benchmarks.py` from the repository root to refresh the benchmark results. The script saves the previous and new results as JSON files and creates a local HTML report for comparing them. See the [benchmark guide](benchmarks/README.md).
- The `ProfileWithTies` documentation now shows how switching between strict and extended strict preference affects `support()` when a voter leaves a candidate unranked.

### Changed

- `ProfileWithTies` computes pairwise support more efficiently when voters rank only a few candidates. Strict preference remains the default and checks only pairs of ranked candidates. Extended strict preference checks each ranked candidate against every candidate in the profile. For a ballot ranking 5 of 100 candidates, this reduces the number of preference checks from 10,000 to 25 in strict mode and from 10,000 to 500 in extended mode.
- **⚠ breaking** `ProfileWithTies` now raises `ValueError` when `rankings` and `rcounts` have different lengths, even when Python runs with `-O`. Code that catches `AssertionError` for this mismatch should catch `ValueError` instead.

### Fixed

- `ProfileWithTies` now accepts rankings supplied as subclasses of `dict`, such as `collections.OrderedDict`.

## [1.18.2] - 2026-07-04

### Added

- New `pref_voting.interfaces` subpackage with converters between pref_voting election objects and those of two other voting packages, both **optional dependencies** (only imported when a conversion function is called; a plain install is unchanged). Install with `uv pip install "pref_voting[abcvoting]"`, `"pref_voting[votekit]"`, or `"pref_voting[interfaces]"` for both.
  - `interfaces.votekit_interface` ([VoteKit](https://votekit.readthedocs.io), requires Python >= 3.11): `to_votekit_profile` converts a `Profile` or `ProfileWithTies` to a VoteKit `PreferenceProfile` of ranked ballots (ties and truncation preserved; candidates named via the `cmap`); `votekit_to_profile_with_ties` converts back to a `ProfileWithTies`. `grade_profile_to_votekit` converts a `GradeProfile` with numeric grades to a VoteKit profile of score ballots (note: VoteKit does not store scores of 0); `votekit_to_grade_profile` converts back, with an optional `grades` parameter for the intended grade scale.
  - `interfaces.abcvoting_interface` ([abcvoting](https://abcvoting.readthedocs.io)): `to_abcvoting_profile` converts a `GradeProfile` with grades 0 and 1 (approval ballots, e.g. from `UtilityProfile.to_approval_profile()`) to an abcvoting `Profile`, with ballot counts as voter weights and candidate names preserved via `cand_names`; `abcvoting_to_grade_profile` converts back losslessly.
  - Weight policy for both interfaces: VoteKit ballot weights and abcvoting voter weights may be fractional, while pref_voting counts voters. Integer-valued weights convert directly; fractional weights raise a `ValueError` unless `scale_weights=True` is passed, which multiplies all weights by a common denominator (exact, preserves relative weights, changes `num_voters`).
  - Convenience methods following the `to_preflib_instance` pattern: `Profile.to_votekit()`, `ProfileWithTies.to_votekit()`/`.from_votekit()`, `GradeProfile.to_votekit()`/`.from_votekit()`/`.to_abcvoting()`/`.from_abcvoting()`.
  - New demo notebook `examples/interfaces_demo.ipynb` walking through all conversions, a documentation page (`docs/source/interfaces.md`, with the extras documented in the installation guide), and test suites `tests/test_votekit_interface.py` and `tests/test_abcvoting_interface.py` (skipped automatically if the optional packages are not installed). CI installs the `interfaces` extra.

### Changed

- Packaging fully migrated to **uv**: `pyproject.toml` now uses standard PEP 621 `[project]` metadata with the `uv_build` backend (previously Poetry-format metadata with `poetry-core`), so `uv lock`/`uv sync`/`uv add` manage the project natively. Optional dependencies are declared as extras; dev dependencies live in `[dependency-groups]`. The unused `MANIFEST.in` was removed. Version constraints are unchanged except **numba**, widened from `<0.62` to `<0.63` (votekit requires numba 0.62.1; the test suite passes on 0.62).

## [1.18.1] - 2026-06-27

### Added

- `mappings.Utility.to_truncated_ranking(method, ...)` and `utility_profiles.UtilityProfile.to_truncated_ranking_profile(method, ...)`: convert utilities to truncated ranked ballots (a `Ranking` / `ProfileWithTies`). Two scale-free criteria:  `method="radius"` ranks every candidate whose utility is within `radius` of the voter's favorite (`u(best) - u(c) < radius`); `method="gap"` ranks best-to-worst, stopping once two adjacent utility levels are closer than `min_gap`. `require_at_least_one` (default `True`) keeps a would-be-empty ballot's favorite, otherwise that voter abstains and is dropped (so `num_voters` reflects turnout).
- `generate_spatial_profile_from_binned_distribution.generate_spatial_profile_from_binned_distribution(...)`: builds `SpatialProfile`s from a `BinnedDistribution`, with a random candidate model (positions i.i.d. from the distribution) and a structured model (`candidate_counts` for exact composition or `candidate_type_probs` for a probabilistic mix; each candidate's region chosen by the given counts/probabilities, then its position drawn from that region's bins). Generates `num_profiles` profiles (returns a single `SpatialProfile`, or a list when `num_profiles > 1`). Randomness via the `seed=`/`rng=` convention.
- `analysis.social_utility_performance(utilities, winners)`: the social utility performance of a winning set, normalized so the utilitarian winner(s) score 1 and a uniformly random candidate scores 0. Accepts a `UtilityProfile` or a precomputed `{candidate: social_utility}` mapping, and a winning set (mean over tied winners) or a `{candidate: probability}` mapping (expected utility).

## [1.18.0] - 2026-06-24

> Contains one or more **⚠ breaking** changes (see below) — existing code may need small updates.

### Changed
- **⚠ breaking** `Ranking.is_bullet_vote` now takes a required `num_cands` argument and reflects the correct definition: a vote for a single candidate alone — either the favorite ranked with everyone else unranked, or the favorite alone on top with all other candidates tied at the bottom. (Callers `ProfileWithTies.num_bullet_votes` and `PrefGradeProfile.num_bullet_votes` updated accordingly.)
- **⚠ breaking** `approval` and `dis_and_approval` now accept any grade set that is a subset of `{0, 1}` / `{-1, 0, 1}` (so "approvals-only" ballots are allowed), and treat a candidate left ungraded by a voter as `0`. A candidate graded by nobody now scores `0` and is included, so it can beat an all-negative candidate (dis&approval) or tie in an all-abstain election.
- `score_voting` gained an `ungraded_score` parameter controlling whether candidates graded by no voter are excluded (default) or given a fixed score.
- Build and publish now use **uv** (`uv build` / `uv publish`); CI (`tests.yml`) runs on uv instead of Poetry. The build backend remains `poetry-core`.

### Fixed
- `io/readers.abif_to_profile`: look candidates up by the ABIF id **token**, not the display name, so profiles with custom candidate names round-trip correctly.
- `Ranking.to_weak_order`: copy the rank map instead of aliasing it, so the original ranking is no longer mutated.
- `Ranking.__hash__`: made order-independent within indifference classes to satisfy the  hash/`__eq__` contract; previously equal tied rankings could hash differently and break `set`/`dict` membership.
- `rankings.break_ties_alphabetically`: sort the candidates at each rank so ties are  actually broken alphabetically (affects Copeland / Plurality / Borda rankings with non-integer or unsorted candidates).
- `mappings.Utility.expectation`: use the valid accessor (`self.val`) — the method raised `AttributeError` on every call.
- `mappings.Utility.to_k_approval_ballot`: enforce the `k` cap before appending, so `k=1`   no longer approves more than one candidate. (3.5)
- `mappings.Utility.linear_transformation`: pass the utility value to the transform instead of re-looking-it-up, fixing an `AssertionError` that made the method unusable.
- `weighted_majority_graphs`: `cycles`/`has_cycle` with `curr_cands` now subgraph the actual graph instead of a fresh empty one (they previously always reported "no cycle").
- `weighted_majority_graphs.SupportGraph.display`: draw on its own fresh 2D axes, fixing a crash when a 3D axes was left current (e.g. after a spatial-profile `view()`).
- `helper.get_weak_mg`: copy the input graph before adding tie edges, so a `MajorityGraph`/`MarginGraph` passed in is no longer mutated (corrupting `top_cycle`/`getcha`/`smith_set`).
- `other_axioms.reversal_symmetry`: import `MarginGraph` (was a `NameError` on every call).
- `axiom.Axiom`: add the missing `self` parameter to `satisfies`, `violates`,
  `add_satisfying_vms`, `add_violating_vms`. (5.2)
- `create_methods`: add the missing `VotingMethod` import used by `compose`/`faceoff`.
- `generate_weighted_majority_graphs`: add missing `permutations`, `MajorityGraph`, and `tqdm` imports used by the enumeration functions.
- `invariance_axioms`: `downward_homogeneity` now detects violations (the branch body was a
  no-op `violation` statement instead of `violation = True`).
- `generate_utility_profiles.generate_spatial_utility_profile`: pass the utility-function parameter in the correct (last) position, fixing the `RM` model and any parametrized model.
- `analysis.find_profiles_with_different_winners`: use an order-independent distinctness test (`len(set(wss)) == len(wss)`), so profiles where methods disagree are no longer silently skipped.
- `utility_profiles.UtilityProfile.util_avg` and `util_grade_profile.UtilGradeProfile.util_avg`: return the voter-weighted average instead of an unweighted mean over groups.
- `utility_profiles.UtilityProfile.display(show_totals=True)`: index the candidate map as a dict instead of calling it.
- `profiles_with_ties.ProfileWithTies.display`: no longer crashes on profiles containing an empty (abstention) ranking.
- `profiles.Profile.randomly_truncate`: preserve the ranked order of kept candidates.
- `grade_methods.cumulative_voting`: validate that **each ballot** sums to
  `max_total_grades` (the previous check compared the grade-set sum and could never pass for the default).
- `grade_methods.score_voting`: guard against an all-abstain profile (previously raised `ValueError` from `max([])`).
- Removed invalid escape sequences in several docstrings that triggered `SyntaxWarning` (e.g. `\ldots`, `\sum`) by marking them raw strings.

### Added
- `tqdm` added as a runtime dependency (it was imported but undeclared).
- `pyflakes` added as a dev dependency, plus a `tests/test_no_undefined_names.py` guard that fails if any module references an undefined name (catches the missing-import class of bug statically).
- Substantially expanded the test suite, including new/extended tests for `io`, `mappings`, `helper`, `rankings`, `grade_methods`, `analysis`, `generate_utility_profiles`, `pairwise_profile`, `spatial_profile`, the weighted-majority graphs, and the `axiom`, `axiom_helpers`, and `invariance_axioms` modules.

---

_Changes prior to this changelog are not documented here; see the [commit history](https://github.com/voting-tools/pref_voting/commits/main) and the [PyPI release history](https://pypi.org/project/pref_voting/#history)._
