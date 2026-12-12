Performance benchmarks
======================

`Explore the benchmark results <_static/benchmarks/index.html>`_

Choose a category, number of candidates and number of voters. Click
**Median time** to sort from fastest to slowest. Click again to reverse
the order. A complete run covers 3 through 10 candidates and four pairs
of voter counts, 10/11, 100/101, 1,000/1,001 and 10,000/10,001.

Choose **All profile types** to see one row per method or operation.
For a fixed election size, the overall median uses one saved time
from each supported profile type. Expand the profile count under a
method to see which types it uses. If there is only one, its name
appears directly.

Choosing **All** for candidates or voters also combines sizes. With
both set to **All**, a method that supports four profile types has
up to 4 × 64 = 256 times. Each available combination of profile type
and size contributes its median once. The report uses only inputs
that the method supports.

Rows with timeouts appear in light red at the bottom in either sort
direction. Select **Timeouts only** to see these rows.

**All** excludes the entire combination of profile type and
size if even one call times out or the time budget runs out. For example,
if one of eight sizes hits a limit, the overall median uses the seven
remaining sizes. Expand **Excluded from the median** under the
method name to see the exact profile types, candidate counts and
voter counts. If every selected case times out, the table shows
**Timed out**.

What a row measures
-------------------

**Voting methods** return a set of winners, represented in Python by
a sorted list. Both Maximal Lotteries mixtures draw a single winner,
so a result such as ``[2]`` represents the winner set ``{2}``.
**Probabilistic methods** return a dictionary mapping each candidate
to a probability. **Multiwinner methods** fill several seats. The
report uses two seats for all nine STV rules.
**Grading methods** use the grade scale for the rule.
**UtilityProfile methods** group each utility rule with its ranking
variant. For example, **Nash (winners)** returns a set of winners and
**Nash (ranking)** returns a ranking. Each has its own timing.
**SWF methods** lists social welfare functions on ranked ballots.
The report uses each method’s default algorithm. It includes aliases
and methods outside the registry, excluding test variants.

The timer starts with prepared elections. After warm-up, it measures
one call per election. The default sample uses seeds 42 through 61.
The JSON retains a median of completed calls only. The ranked ballots start from
the same impartial-culture rankings. Truncated ballots use nonempty
prefixes. Tied and partial ballots omit the last candidate and tie
successive pairs. Utility profiles use uniform random utilities.

**Profile operations** include construction and queries on ``Profile``,
``ProfileWithTies``, ``GradeProfile`` and ``PairwiseProfile``. For the
pairwise operations each voter reports a single comparison between the
first two candidates on their ranking. The candidate set stays fixed.
**Generators** measure the cost of creating elections and converting
between representations.

For operations and generators the runner warms up the call, then
calibrates the batch size until a batch takes at least 20 ms. It divides
by the number of calls and takes the median over batches, normally five.

On an existing **ProfileWithTies**, requesting ``profile.margin_matrix``
again measures the cost of repeated access. The measured version saves
pairwise support counts and uses them to build a new array each time.
This operation is timed under **ProfileWithTies**.

Shortlisting
------------

Each method selects 10 of 100 candidates. Every candidate receives
five grades from 0 to 4. With 25 grades per reviewer there are 20
reviewers. With 5 or 100 grades per reviewer there are 100 or 5 reviewers.

The simulation generates the grades submitted by each reviewer, builds a
``GradeProfile`` and converts it to a ``ProfileWithTies``. The reviewer
contributes comparisons only between candidates they graded. A grade
of zero counts as a submitted grade. An omission contributes no
comparison in either direction.

The five timers start after the simulation generates the grades, builds
the profiles and draws random tie priorities. Each time includes scoring, ranking
and selection of ten candidates. All five methods use the same random
candidate order to resolve tied scores.

* **Minimax** finds all current winners by defeat margin, removes
  them together and repeats until it has ranked everyone. It then
  takes the first 10.
* **Borda** sums each candidate's pairwise margins.
* **Copeland** awards one point for each pairwise win and half a point
  for each tie.
* **Plurality** gives each reviewer one vote. A random draw selects
  one candidate when several share that reviewer's highest grade.
* **Approval** gives a point to every candidate who received that
  reviewer's highest grade. A reviewer whose highest grade is 3
  approves everyone they graded 3.

The benchmark uses the shortlisting project's individual reviewer
shifts, with standard deviation 15 and seed 20261206. The standard
run uses trials 0 through 19 for each workload. **20 / 20** means
that the method produced a shortlist for every panel.

Shortlisting simulation
-----------------------

Open the `Shortlisting simulation <_static/benchmarks/index.html#simulation>`_
and select **25 grades per reviewer**. **One full Shortlisting trial**
measures one iteration of the 4,000-trial experiment. It generates one
panel and applies four grading conditions. These use fixed grade cutoffs,
one shift shared by all reviewers, individual shifts or cutoffs at the
largest gaps in each reviewer's assessments. Under every condition, the
experiment computes eight shortlists. It counts how many of the true top
ten made each list and checks whether the best candidate was selected.

**Generate a panel** includes drawing assignments, qualities, errors,
individual reviewer shifts, tie priorities and grades. The two scoring
tasks **Mean, Borda and Copeland** and **All eight scores** start with
the submitted grades. Both include constructing the profiles and
getting the margins. The eight scores include the five top-ten rules
plus Mean, Median and a score that adjusts for reviewer severity.

The simulation measures each task separately. Several tasks include
the same operations, so their times overlap. After one warm-up, the
runner makes three passes over the same 20 panels. **60 / 60** means
all 60 calls completed. The median is the time for one call.

Polarized elections
-------------------

The `polarized experiment <_static/benchmarks/index.html#spatial>`_
generates 1,000 elections with five candidates and 101 voters in two
clusters. Each voter's utility is the negative squared distance to a
candidate. The experiment converts the resulting ``UtilityProfile`` to
a ``ProfileWithTies``. The same voters and candidates supply both ballot
versions. Choose **Complete rankings** or **Top 3**. In this experiment,
each ranked candidate beats both omitted candidates and the two omitted
candidates tie with each other.

The experiment finds a Condorcet winner separately for each version.
**Condorcet efficiency** is the fraction of elections with a Condorcet
winner in which the method elects that candidate alone. The fraction
below the percentage gives the numerator and denominator. The median
time covers the method call on all 1,000 elections, including elections
without a Condorcet winner. Expand **Full experiment** to see total
times for generation, conversions, finding winners and running all ten
methods across both versions.

Completed calls and timeouts
----------------------------

The **Completed** column shows how many calls finished out of those
planned. Expand the count for individual election seeds.
**Absolute Majority** counts as completed when nobody receives a
strict majority of first places.

The standard benchmark allows up to two seconds per attempt and five
seconds total for each method, input and size. For example, **0 / 20**,
**3 timed out**, **17 not run** means the first three attempts used up
the five seconds. The other 17 never started.

For the three passes of the Shortlisting simulation the total allowance
is 15 seconds per row. The polarized experiment applies the two-second
limit to each method call and has no overall time limit.

The timer uses Unix signals where available. A long native
call can delay interruption. Batched operations check the warm-up only.

About these results
-------------------

The report shows one saved run. The header gives the library version
and measurement date. Expand **How to read the results** below the table
for the machine, software versions, time limits and worker count.

The source repository includes the runner in ``benchmarks/snapshot.py``.
To evaluate a code change, measure both versions on the same machine
using the same settings.
