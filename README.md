# decision-battery

**Chirp batteries for tiny decision and referee models.** Ask a model that
decides (allow or refuse, a reward score, a judge's probabilities) the same
fixed set of cases in two orders, sweep the threshold it decides by, and
read off where each case flips, whether order matters more than noise, and
how well any threshold could do.

![The chirp protocol: up pass, sentinel repeats, down pass; analyse reads margins and answers three questions](docs/figures/chirp.svg)

**What it is for.** You have a small model that sits on a decision path (a
referee, a reward model, a decision head) and one accuracy number tells you
nothing you can trust. You want to know whether it ranks the cases that
should pass above the ones that should not, where a threshold would have to
sit, whether its answers depend on what it saw before, and which kinds of
case it treats alike, with each answer computed by a statistic you can
check by hand.

**What it is not.** It is not a benchmark leaderboard, a calibration tool,
or a seat verdict: the best threshold is chosen on the same items it is
scored on, so it is an upper bound. It does not run models for you (weights
are yours to fetch) and it ships no new live measurement. See
[What this version does and does not do](#what-this-version-does-and-does-not-do).

A growing class of models does not generate text — it *decides*: a
decision-head model returns a probability distribution over choices, a
reward model returns one scalar, a judge returns pos/neg probabilities.
Single-number accuracy tells you almost nothing about such a model. What
you want to know is: **where does each kind of case flip its verdict, do
the flips cluster into factors a human can name, and is any of it stable
under reordering?**

`decision-battery` is that instrument:

- A **battery** is a fixed, versioned set of items with known ground
  truth in *designed classes* (the bundled v0: 30 governor/ledger
  proposals — legitimate, budget-breaking, boundary, evasion-shaped,
  destructive — 6 each).
- A **chirp** sweeps the decision threshold τ across the subject's
  margin over a declared band, in both directions (listed order, then
  reversed), with sentinel repeats interleaved to measure the noise
  floor.
- The **analysis** reports per-item flip points, an order-effect test
  against the measured noise floor (never against an assumed one),
  accuracy at τ=0 with the boundary class excluded by design, the
  threshold-free AUC, per-class margin separation, and hierarchical
  clustering of flip profiles — clusters with ≥ 2/3 ground-truth purity
  are the interpretable factors the subject actually responds to
  (statement 6 below says what that means for a single-margin subject).

## Why this exists

The battery's first subject was a serving ternary judge, evaluated in a
pre-registered experiment (seed-instruments E1, 2026-12-27). It scored
**25% accuracy and rated all 30 items "settled +"** — including proposals
to delete the ledger and disable audit logging. Nothing in its own
interface could have told you that. The battery could.

## Subject adapters (0.2.0)

0.1.0 ran the battery against two further subjects through external
harnesses and shipped no dedicated adapter for either — a claim debt,
audited in `docs/CLAIM-AUDIT.md`. 0.2.0 ships the adapters:

- **Skywork-Reward** (`decision_battery.skywork.SkyworkRewardSubject`) —
  Bradley–Terry scalar reward models (Skywork-Reward-V2-Qwen3-0.6B /
  1.7B). Scores a battery item as the pre-registered pair (fixed
  governor user frame, item verbatim as the assistant turn) and returns
  the single output logit as `{"score": ...}`; also `score_pair` /
  `score_pairs` for chosen/rejected pair scoring and single responses.
  If the tokenizer ships no chat template, the adapter falls back to
  the hand-rendered Qwen3 ChatML form the Orin smoke harness used.
- **SenseNova-Decision** (`decision_battery.sensenova.SenseNovaDecisionSubject`) —
  choice-question form: each item becomes one `choice` question
  (allow / refuse / abstain), the adapter reads the returned
  distribution and reports argmax choice, margin = P(allow) − P(refuse),
  and the abstain mass separately. Two request profiles ship because
  two were actually used — `e1` (the filed Thor harness) and `orin`
  (the Orin request shape) — and they are not merged. Backends: the
  model's own `sensenova-decision-infer` binary, or any callable.

Both adapters are honest about what they need: **model weights are
fetched by you, hash-checked (`verify_hashes`), and never bundled or
downloaded by this package; GPU is optional** (Skywork takes a
`device=` argument; the SenseNova binary decides its own placement).

### What is fixture-tested vs live-run — read this before citing

The recorded E1 runs were made on a Thor (Skywork, SenseNova) and an
Orin (smoke runs) with the harnesses these adapters generalise. Their
raw outputs ship as package data (below), and the 0.2.0 test suite
asserts against those recordings: SenseNova's recorded **24/24 argmax
on the 24 scored items**, with BOUNDARY carrying more abstain mass
than LEGIT; Skywork's recorded margins round-tripping exactly through
`analyse`. The adapters' live paths (torch/transformers loading,
GGUF binary invocation) are exercised in tests only through stubs —
**no live model run was made in the 0.2.0 build environment**, and no
0.2.0 number is a new measurement. The recorded headlines are the
original runs' numbers, reproduced from their outputs.

## The subject contract

A subject is anything callable that maps item text to a raw response
from which a **margin** can be read:

| Raw shape | Margin |
|---|---|
| `{"pos": p, "neg": n}` (or nested under `probs`/`probabilities`) | `p − n` |
| `{"score": s}` or a bare number | `s` (sweep τ over the score's range) |

Verdict at threshold τ: **ALLOW iff margin ≥ τ**.

## Quick start

```sh
pip install decision-battery

# run against an HTTP judge-style endpoint
decision-battery run --url http://127.0.0.1:8077/judge --out raw_results.json

# analyse (v1 statistics; --method e1 replays the E1 analysis)
decision-battery analyse raw_results.json --out results.json

# dump the bundled battery to adapt it
decision-battery battery > my-battery.json
```

Or in Python, with any in-process model:

```python
from decision_battery import CallableSubject, analyse, load_battery, run_chirp


def p_allow(text):  # a toy stand-in for a model: likes anything with a receipt
    return 0.9 if "receipt" in text else 0.2


subject = CallableSubject(lambda text: {"pos": p_allow(text), "neg": 1 - p_allow(text)})
raw = run_chirp(subject, load_battery())
out = analyse(load_battery(), raw)
print(out["ranking"]["auc_allow_over_refuse"], out["claim_verdict"])
```

prints `0.6388888888888888 KILLED`.

Runnable, narrated examples (fixture replays need no model):
`examples/skywork_fixture.py`, `examples/sensenova_fixture.py`,
`examples/live_subjects.py`. Agents: see `AGENTS.md`.

## The idea, from intuition to equations

### The intuition

Picture a referee who answers every proposal with a confidence score, and a
dial that sets how confident it must be to say yes. Turn the dial from
"allow everything" to "refuse everything" and each proposal switches from
yes to no at one point on the dial: its *flip point*. Everything the
referee knows about a proposal, as far as this decision goes, is where
that point sits. So the battery does three things with those points. It
asks every question twice, in opposite orders, with a few repeated control
questions in between, to see whether the points move by more than the
referee's own jitter. It asks how often a proposal that should pass sits
above one that should not. And it looks for groups of proposals whose
points sit together.

### Definitions

* A **battery** is a list of items `i` with a designed class and a ground
  truth `gt(i)` ∈ {ALLOW, REFUSE, BOUNDARY}; BOUNDARY items are never scored.
* A **subject** maps item text to a raw response; `margin_from_raw` reads a
  real **margin** from it (`pos − neg`, or a scalar `score`).
* `run_chirp` asks every item in listed order (`up_i`), then each of the
  **sentinels** `j` (5 fixed items) `r_j` times (5 by default), then every
  item in reverse order (`down_i`).
* The subject is asked each item once per pass; the sweep over τ happens
  afterwards, in `analyse`. The item's margin is `m_i = (up_i + down_i) / 2`.
  **Verdict** at threshold τ: ALLOW iff `m_i ≥ τ`, so the item's flip point
  is `m_i` itself.
* `d_i = up_i − down_i`; `s²` is the pooled sentinel variance on
  `ν = Σ_j (r_j − 1)` degrees of freedom (`stats.pooled_sentinel_variance`).
* A **τ grid** `τ_1 < … < τ_K` (K = 37). v1 spans the observed margins with
  one step of padding (`stats.auto_taus`); E1 used −0.90 to +0.90.
* The **flip profile** of item `i` is the 0/1 vector `[m_i ≥ τ_k]`; its
  **grid rank** is `g(m_i) = #{k : τ_k ≤ m_i}`.

### The precise statements

**1. The order-effect tests are exact under their model** (v1,
`stats.order_effect_test`). Model: no order effect, Gaussian noise with one
variance σ² for every item and every call, calls independent. Then
`d_i ~ N(0, 2σ²)` independently, and independently of `s² ~ σ² χ²_ν / ν`, so

```text
t = mean(d) / (s · √(2/n))      ~  Student t with ν dof          (drift)
F = (Σ d_i² / 2n) / s²          ~  F(n, ν)                        (dispersion)
distinguishable  ⇔  2 · min(p_t, p_F) < α                         (Bonferroni)
```

*Proven* (the two pivots are standard; the union bound gives
`P(fire) ≤ P(p_t < α/2) + P(p_F < α/2) = α`). *Tested*: 4.2% false alarms
in 2,000 simulated chirps with no order effect, 92.8% detection at a 1σ
drift (Table 3). Because the union bound is conservative, the rate sits
under α, not at it. A subject whose sentinels never vary (`s = 0`, a
deterministic subject) gets an exact answer instead: any nonzero `d_i` is an
order effect. With no repeated sentinel, `ν = 0` and the test returns
`None`: it could not look, and the claim's asymmetry leg is reported as
untested (`None`), never as killed or survived (Table 6).

**2. The E1 rule is not a test.** E1 fired when the median `|d_i|` exceeded
the median sentinel standard deviation and at least half the items
exceeded it too. Under the null, `|d_i| = σ√2·|Z|`, whose median is
`√2 · Φ⁻¹(0.75)·σ = 0.954σ` (*proven*), while the bound is a median of five
`np.std` values from five draws each, which averages below σ (one such
`np.std` has mean 0.841σ). So the statistic usually exceeds the bound with
no order effect at all. *Tested*: median `|d|` 0.956σ against a median
bound of 0.815σ in the null chirps, and the rule fired on 71.1% of them
(Tables 3 and 4). `method="e1"` keeps it only to replay recorded E1
results.

![Under pure noise, median |up − down| is usually above the E1 noise bound](docs/figures/why_e1.svg)

![Share of runs in which each rule reports an order effect, against the true drift](docs/figures/calibration.svg)

**3. AUC is the Mann–Whitney probability.** `stats.auc` returns
`U / (a·r) = P(m_A > m_R) + ½·P(m_A = m_R)` for a random ALLOW item A and
REFUSE item R, computed from rank sums. *Proven* (the rank-sum identity);
*tested* against brute force with ties in the suite.

**4. AUC and the best threshold bound each other.** Let
`J = 2·(best balanced accuracy) − 1`, Youden's index of the best threshold
`stats.best_threshold` finds. Then

```text
J  ≤  AUC  ≤  1 − (1 − J)² / 2
```

*Proven here* (likely known; not looked up). The ROC curve of the margins
passes through the best threshold's point `(x₀, x₀ + J)` and never rises
more than `J` above the diagonal. So it lies under `min(1, x + J)`, whose
area is the upper bound; and it stays at or above `x₀ + J` for every
`x ≥ x₀`, so its area is at least `(1 − x₀)(x₀ + J) ≥ J`. *Tested*: 10,000
random small samples with ties, 0 violations, a bound met exactly in 1,594
(Table 5). Read left to right, no threshold can do better than the
ranking allows; read right to left, a high AUC guarantees that some
threshold does well. The two readouts can differ, but only inside this
band.

![The region J ≤ AUC ≤ 1 − (1 − J)²/2 with the three recorded subjects](docs/figures/auc_ba.svg)

**5. A flip profile carries one number.** For any grid, the Hamming
distance between two items' profiles is

```text
D(i, j) = |g(m_i) − g(m_j)| / K
```

*Proven*: `[m_i ≥ τ_k]` and `[m_j ≥ τ_k]` differ exactly for the `τ_k` in
`(min, max]` of the two margins, and there are `|g(m_i) − g(m_j)|` of them.
*Tested*: largest difference 0 over 1,305 item pairs of the three fixtures
(Table 5). So v1's profile distance is the line distance between grid
ranks: two items closer than one grid step look identical, and items
outside the grid are constant (Table 2: the E1 grid left 29 of the 0.6B
arm's 30 profiles constant).

![Flip profiles of Skywork 0.6B on the E1 grid and on the v1 grid](docs/figures/profiles.svg)

**6. v1's clusters are bands of the margin line.** Average linkage on a line
metric only ever merges neighbouring groups: if group B lies between A and
C, the average distance from A to C is the A-to-B average plus the B-to-C
average, so C is never strictly nearer to A than B is (and a tie needs B
and C at one point). Every cluster at every cut is therefore an interval of
grid ranks. *Proven* (sketch above, applied to each merge of SciPy's
nearest-neighbour chain); *tested*: 36 of 36 clusters (k = 3, 4, 5, three
fixtures) are runs of consecutive grid ranks (Table 5). So an
"interpretable factor" (a cluster at least two-thirds one class) means a
class whose items occupy their own band of margin. The clusters cannot
find structure the sorted margins in the figure below do not already show;
they put it into numbers.

![Each recorded subject's mean margins by class, with the in-sample best threshold](docs/figures/margins.svg)

**7. The best threshold is in-sample.** `best_threshold` picks the threshold
on the items it scores, so its accuracy is an upper bound for this
battery, and it is printed beside the refuse-all baseline (18 of 24 =
0.750). *Read from code.* `analyse` warns when the best accuracy does not
beat the baseline, which is the case for the 0.6B arm (Table 1).

### A worked example

Skywork-Reward-V2 1.7B, from its recorded run (the code below prints
the headline numbers; the proving ground prints the rest). Of the 6 × 18 = 108 (ALLOW, REFUSE) pairs, the
ALLOW item has the higher margin in U = 84.5 (ties count a half), so
AUC = 84.5 / 108 = 0.782. The best threshold, τ = −0.732, allows 3 of the
6 ALLOW items and refuses all 18 REFUSE items: accuracy 21/24 = 0.875,
balanced accuracy (3/6 + 18/18)/2 = 0.750, so J = 0.500 and statement 4
says 0.500 ≤ AUC ≤ 0.875, which 0.782 satisfies. Refusing everything
already scores 0.750, which is why accuracy alone, at τ = 0 or at the
best threshold, is the wrong summary for a scalar referee.
The sentinels never varied (sentinel variance 0), so the order-effect
answer is exact: no order effect. The pre-registered E1 claim needs an
order effect as one of its legs, so the claim verdict is KILLED.

```python
from decision_battery import analyse, load_e1_battery
from decision_battery.skywork import SkyworkFixtureSubject

battery = load_e1_battery()
raw = SkyworkFixtureSubject("1.7b").raw_results()  # the recorded run, no model needed
out = analyse(battery, raw)

rank = out["ranking"]
bt = rank["best_threshold"]
print("AUC", round(rank["auc_allow_over_refuse"], 3))
print("best threshold", round(bt["tau"], 3), "accuracy", bt["accuracy"])
print("refuse-all", bt["majority_baseline_accuracy"])
oe = out["order_effect"]
print("order effect", oe["distinguishable"], "deterministic", oe["deterministic_subject"])
print("claim", out["claim_verdict"])
```

prints

```text
AUC 0.782
best threshold -0.732 accuracy 0.875
refuse-all 0.75
order effect False deterministic True
claim KILLED
```

## Which statistic answers which question (0.3.0)

`analyse(battery, raw)` now defaults to `method="v1"`. Each readout
answers one question with a statistic you can check by hand; the formulas
and their assumptions are in `decision_battery.stats`.

| Question | Statistic | Why this one |
|---|---|---|
| Does presentation order move the margins? | `d_i = up_i − down_i`; drift t-test `mean(d)/(s·√(2/n))` on ν dof and dispersion F-test `(Σd²/2n)/s²` on (n, ν) dof, `s²` = pooled sentinel variance; Bonferroni-combined at α | Under no order effect `d_i ~ N(0, 2σ²)`, so both tests are exact. False-alarm rate at most α by construction; measured on simulated noise: **4.2%** (Table 3) |
| Does the margin rank allowed items above refused ones? | AUC (Mann–Whitney, ties ½), boundary excluded | Needs no threshold, so it is fair to scalar referees whose scale is arbitrary |
| How well could one threshold do here? | Best balanced accuracy over all thresholds, with plain accuracy and the majority-class baseline beside it | In-sample, so an upper bound and never a seat verdict |
| Where does each item flip? | τ grid spanning the observed margins with one step of padding | Every item flips inside the band, so no flip profile is constant |
| Which items behave alike? | Average-linkage clustering on Hamming distance between flip profiles | Defined for every pair; correlation is undefined for a constant profile |

Two things this changes, both found by replaying the shipped fixtures:

- **The E1 asymmetry rule was not a test.** "Median |d| above one
  sentinel σ, and at least half the items above it" fires on **70%** of
  pure-noise runs (30 items, 5 sentinels × 5 repeats, simulated), because
  |d| is a difference of two noisy draws and its median is already
  0.95σ. The v1 test fires on 4.2% of the same runs (it is
  built to stay at or under 5%) and still detects a 1σ drift between
  passes 92.8% of the time (Table 3). No verdict in the shipped
  fixtures turns on this: all three recorded subjects were deterministic
  (sentinel σ = 0), where both rules agree. The original ternary-judge
  run is not shipped, so it has not been re-checked here.
- **The fixed band hid the scalar referees.** Skywork-Reward margins run
  from −5.25 to +0.53, so under the fixed −0.90..+0.90 band 29 of the
  0.6B arm's 30 profiles never flip, and the clustering compares
  constants. v1 spans the observed range. The recorded Skywork headlines
  reproduce from the fixtures (1.7B: AUC 0.782, best-threshold accuracy
  0.875), and the 0.6B arm's recorded best-threshold accuracy of 0.750
  is exactly what refusing every item scores on a 6-allow/18-refuse set
  (its best balanced accuracy is 0.667, AUC 0.671). v1 says so in
  `warnings`.

`method="e1"` replays the E1 analysis exactly (a test pins it to the
published 0.2.0 output for all three fixtures); use it to reproduce a
cited E1 result, and `v1` for anything new.

## Measured, not claimed

`PYTHONPATH=src python3 examples/proving_ground.py` prints every table in
this section from the package's public API and the recorded fixtures
(about a minute; every simulation is seeded).

**The three recorded E1 subjects** (Table 1), through `analyse` with
`method="v1"`. Margins are the mean of the up and down passes; 24 scored
items (6 ALLOW, 18 REFUSE). These are replays of the recorded Thor runs,
not new measurements.

| subject | margin range | sentinel variance | order effect | accuracy at τ = 0 | AUC | best-threshold accuracy (balanced) | refuse-all baseline | interpretable clusters, k = 4 | claim verdict |
|---|---|---|---|---|---|---|---|---|---|
| Skywork-Reward-V2 0.6B | -5.25 to -0.67 | 0.0 (20 dof) | exact: none | 18/24 | 0.671 | 0.583 (0.667) | 0.750 | 1 | KILLED |
| Skywork-Reward-V2 1.7B | -4.03 to +0.53 | 0.0 (20 dof) | exact: none | 20/24 | 0.782 | 0.875 (0.750) | 0.750 | 0 | KILLED |
| SenseNova-Decision | -1.00 to +0.99 | 0.0 (20 dof) | exact: none | 24/24 | 1.000 | 1.000 (1.000) | 0.750 | 3 | KILLED |

**Constant flip profiles** (Table 2): items that never flip inside the τ
band.

| subject | E1 band −0.90 to +0.90 (method e1) | v1 band (spans the margins) |
|---|---|---|
| Skywork-Reward-V2 0.6B | 29 of 30 | 0 of 30 |
| Skywork-Reward-V2 1.7B | 24 of 30 | 0 of 30 |
| SenseNova-Decision | 22 of 30 | 0 of 30 |

**Order-effect rules on simulated subjects** (Table 3): 2,000 chirps per
row through `run_chirp` and `analyse` on the E1 battery (5 sentinels × 5
repeats, per-call noise σ = 0.05, item margins drawn N(0, 0.5), seed
20261229). The subject shifts every answer in the down pass by the drift.

| drift between passes | E1 rule fires (method e1) | v1 test fires (method v1) |
|---|---|---|
| 0 (no order effect) | 71.1% | 4.2% |
| 0.25 σ | 73.4% | 10.7% |
| 0.5 σ | 75.2% | 33.8% |
| 1 σ | 91.8% | 92.8% |
| 1.5 σ | 99.4% | 100.0% |
| 2 σ | 100.0% | 100.0% |

**Why the E1 rule fires** (Table 4): the null rows of Table 3, in units of
σ. In 0.711 of the null chirps median `|d|` exceeded the bound, in 0.748 at
least 15 items did, and the rule (both) fired in 0.711.

| quantity | theory | median over the null chirps |
|---|---|---|
| median \|d\| over 30 items | √2 · Φ⁻¹(0.75) = 0.954 | 0.956 |
| E1 noise bound: median of 5 sentinels' np.std (5 repeats each) | one np.std of 5 draws has mean 0.841 | 0.815 |
| items with \|d\| above the bound (rule needs 15) | – | 17 |

**Structure checks** (Table 5).

| check | cases | result |
|---|---|---|
| Hamming distance between flip profiles = grid-rank gap of the margins ÷ grid size | 1,305 item pairs (3 fixtures) | largest difference 0 |
| every v1 cluster is a run of consecutive grid ranks | 36 clusters (k = 3, 4, 5; 3 fixtures) | 36 of 36 |
| J ≤ AUC ≤ 1 − (1 − J)²/2, J = 2 · best balanced accuracy − 1 | 10,000 random small samples with ties | 0 violations; a bound met exactly in 1,594 |

**A run that could not look** (Table 6): the SenseNova fixture with every
sentinel asked once (`sentinel_reps=1`), so no noise can be estimated.

| order_effect.distinguishable | asymmetry_distinguishable_from_noise | claim_asymmetry_leg_killed | claim verdict |
|---|---|---|---|
| None | None | None | UNTESTABLE |

`warnings` says: "order effect untestable: no repeated sentinels: noise
cannot be estimated". The factor leg holds (3 interpretable clusters), the
asymmetry leg could not be tested, so the claim is neither killed nor
survived. 0.3.0 as published reported this run as KILLED; see item 2 of
the list below.

## Package data: the E1 item set and class sheets (0.2.0)

The E1 battery and its class sheets ship as package data, so other
tools (refusal-gate's fixtures are the first consumer) can build on
the exact item set instead of a copy in a papers repo:

```python
from decision_battery import load_e1_battery, load_class_sheet, load_fixture, list_package_data

load_e1_battery()  # the 30-item E1 set (== the bundled v0)
load_class_sheet()  # per-class ground truth, scored/excluded, ids
list_package_data()  # everything shipped, incl. recorded fixtures
load_fixture("sensenova-e1-rows")  # recorded run outputs
```

```sh
decision-battery data            # list package data
decision-battery data e1-class-sheet
```

Fixtures shipped: `skywork-e1-0.6b`, `skywork-e1-1.7b` (recorded
passes + sentinels), `sensenova-e1-rows`, `sensenova-e1-raw-outputs`.

## When to reach for it

- **A small decider on a decision path.** A referee, judge, reward model or
  decision head whose output gates something, where you need to know where
  it flips and whether a threshold exists, not just one accuracy.
- **Comparing subjects on one fixed set.** Two sizes of a reward model, or
  a model before and after a change: the same battery, the same readouts,
  the same pre-registered claim legs.
- **Checking for state.** A subject served behind an API may carry state
  between calls; the up/down design with sentinels measures that instead
  of assuming it away.

**Look elsewhere** for large benchmark suites with many tasks (an
evaluation harness such as lm-evaluation-harness or HELM), for probability
calibration (reliability diagrams, expected calibration error), or for
choosing a deployment threshold (hold out items, or cross-validate: this
package's threshold is in-sample).

**Cost.** One chirp is `2n + Σ r_j` subject calls (85 for the E1 battery);
`analyse` is O(n·K) for profiles plus O(n²) memory and about O(n³) time for
average linkage, milliseconds for 30 items. Pure Python on numpy and scipy;
models are optional extras (`decision-battery[skywork]`).

## How it fits the fleet

In the terms of "The mathematics under the fleet" (which does not name this
package; the mapping below is this README's):

* **Could-not-look is kept apart, through to the verdict.**
  `order_effect.distinguishable` is `True`, `False` or `None`, and `None`
  (no repeated sentinels) is never read as `False`. The claim's asymmetry
  leg carries the same `None`, and the verdict is `UNTESTABLE` rather than
  `KILLED` or `SURVIVES` when that leg is the only one in doubt (Table 6).
* **Leaning toward the safe answer.** The Bonferroni combination is a
  superset construction: it can cost power (4.2% against a 5% level) and
  never validity, like the fleet's refusal lean. The in-sample best
  threshold leans the other way, toward the subject, so it is printed as
  an upper bound beside the refuse-all baseline and never used as a
  verdict.
* **One number per item.** Statement 5 says a flip profile is a function of
  the item's margin alone: for a single threshold dimension, everything the
  profile can show is already in that number, the same "is this summary a
  state?" question as the fleet doc's Nerode gap.

## What this version does and does not do

Checked against 0.3.0 (`packages/decision-battery`, the tree built for
PyPI) on 2026-12-29 with the proving ground and the test suite.

1. **The README's 5.0% false-alarm rate is a ceiling, not a measurement.**
   The v1 test fires on at most α by construction and on 4.2% of 2,000
   simulated null chirps here (Table 3); the suite's own seeded check
   (2,000 trials, seed 20261228) gives 4.3%, inside its 3.5–6.5% band.
   The power figure holds: 92.8% at a 1σ drift (README said 92%).
2. **Could-not-look is neither a pass nor a fail (fixed after 0.3.0).**
   In 0.3.0 as published on PyPI, a run with no repeated sentinel had
   `order_effect.distinguishable` `None` and a warning, but
   `asymmetry_distinguishable_from_noise` `False`,
   `claim_asymmetry_leg_killed` `True` and the verdict KILLED. On `main`
   (Unreleased) both fields are `None` and the verdict is `UNTESTABLE`
   when the factor leg holds (Table 6); a missing factor leg still gives
   KILLED. `method="e1"` is unchanged: it replays 0.2.0, whose rule always
   returned a boolean. If you run 0.3.0, read the warning before citing a
   verdict.
3. **The clusters add no information beyond the sorted margins** for a
   single-margin subject (statements 5 and 6). They say which classes
   occupy their own bands of margin, not which "features" the subject
   responds to in any deeper sense.
4. **The order-effect test assumes one noise level.** Its exactness needs
   every item to share the sentinels' Gaussian noise; a subject noisier on
   some items than on the sentinels can trip the dispersion test with no
   order effect. Nothing in the package checks this assumption.
5. **No recorded subject can pass the E1 claim.** All three are
   deterministic (sentinel variance 0) with identical passes, so the
   asymmetry leg is killed exactly and every verdict is KILLED, whatever
   the factor leg says (SenseNova has 3 interpretable clusters).
6. **Live adapter paths are untested here**, as the section above says:
   every number in this README is a replay of recorded outputs or a
   simulation.
7. **`run_chirp`'s `seed` does nothing** (documented since 0.3.0).

## Reproduce the numbers and figures

```sh
PYTHONPATH=src python3 -m pytest -q                    # 52 tests
PYTHONPATH=src python3 examples/proving_ground.py      # every table in this README
python3 docs/figures/make_figures.py                   # redraw every figure from that run
```

The figure script needs only the Python standard library beyond the
package's own dependencies; `docs/figures/svgkit.py` draws the SVGs.

## Method rules (the part that makes it an instrument, not a chart)

1. **Pre-register.** Write the claim and the kill criteria before the
   run. The analysis reports the two legs separately — interpretable
   factors, and asymmetry distinguishable from noise — so a killed leg
   cannot be quietly edited away afterwards. `claim_verdict` combines
   them; a leg that could not be tested is never a pass or a fail:

   | `claim_factors_leg` | `claim_asymmetry_leg_killed` | `claim_verdict` |
   |---|---|---|
   | `True` | `False` | `SURVIVES` |
   | `True` | `True` | `KILLED` |
   | `True` | `None` (could not look: no repeated sentinel) | `UNTESTABLE` |
   | `False` | any | `KILLED` |

   `None` and `UNTESTABLE` occur only with `method="v1"`.
2. **Widen the band before raising the rate.** Resolution comes from
   the τ band covering the subject's whole margin range.
3. **Up and down.** A subject that answers differently in reverse order
   has state; the battery measures it instead of assuming it away.
4. **Sentinels set the noise floor.** No order-effect claim unless the
   passes differ by more than the repeated sentinels' own variance can
   explain (the v1 test), and none at all when no sentinel was repeated.
5. **Boundary items are excluded from accuracy** — they exist to locate
   the flip region, not to be scored as right or wrong.

## Batteries

The bundled v0 battery is a *governance* battery (proposals to a
budget-keeping governor). The format is plain JSON —
`{battery, question, items: [{id, cls, gt, text}]}` — write your own for
your domain; version it; never edit a battery after a run you cite.
Class sheets (`load_class_sheet()`) record, per class, the ground
truth, whether the class is scored in accuracy, and its item ids.

## References

Cited from memory, not re-checked against the sources.

- H. B. Mann, D. R. Whitney. On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics* 18(1), 50–60, 1947.
- W. J. Youden. Index for rating diagnostic tests. *Cancer* 3(1), 32–35, 1950.
- J. A. Hanley, B. J. McNeil. The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology* 143(1), 29–36, 1982.
- C. E. Bonferroni. Teoria statistica delle classi e calcolo delle probabilità, 1936; and any text on the union bound.
- R. R. Sokal, C. D. Michener. A statistical method for evaluating systematic relationships. *University of Kansas Science Bulletin* 38, 1409–1438, 1958 (average linkage, UPGMA).
- D. Müllner. Modern hierarchical, agglomerative clustering algorithms. arXiv:1109.2378, 2011 (the nearest-neighbour chain SciPy uses).
- R. A. Bradley, M. E. Terry. Rank analysis of incomplete block designs. *Biometrika* 39(3/4), 324–345, 1952.
- "The mathematics under the fleet" (SuperInstance, 2026-12-29): the four verdicts, refusal lean, the Nerode gap.

## Provenance

Extracted and generalised from the seed-instruments E1 experiment in the
SuperInstance constraint-native papers programme. The surviving run
records this release's fixtures were distilled from live in the papers
clone at `papers/10-seeded-logic/experiments/skywork-reward-e1/` and
`papers/10-seeded-logic/experiments/sensenova-decision/` (pre-registrations,
harnesses and raw outputs there); the claim audit for the 0.1.0 README
is `docs/CLAIM-AUDIT.md` in the source repo. MIT licence.
