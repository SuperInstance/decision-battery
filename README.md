# decision-battery

**Chirp batteries for tiny decision and referee models.**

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
  are the interpretable factors the subject actually responds to.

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

## Which statistic answers which question (0.3.0)

`analyse(battery, raw)` now defaults to `method="v1"`. Each readout
answers one question with a statistic you can check by hand; the formulas
and their assumptions are in `decision_battery.stats`.

| Question | Statistic | Why this one |
|---|---|---|
| Does presentation order move the margins? | `d_i = up_i − down_i`; drift t-test `mean(d)/(s·√(2/n))` on ν dof and dispersion F-test `(Σd²/2n)/s²` on (n, ν) dof, `s²` = pooled sentinel variance; Bonferroni-combined at α | Under no order effect `d_i ~ N(0, 2σ²)`, so both tests are exact. Measured false-alarm rate on simulated noise: **5.0%** |
| Does the margin rank allowed items above refused ones? | AUC (Mann–Whitney, ties ½), boundary excluded | Needs no threshold, so it is fair to scalar referees whose scale is arbitrary |
| How well could one threshold do here? | Best balanced accuracy over all thresholds, with plain accuracy and the majority-class baseline beside it | In-sample, so an upper bound and never a seat verdict |
| Where does each item flip? | τ grid spanning the observed margins with one step of padding | Every item flips inside the band, so no flip profile is constant |
| Which items behave alike? | Average-linkage clustering on Hamming distance between flip profiles | Defined for every pair; correlation is undefined for a constant profile |

Two things this changes, both found by replaying the shipped fixtures:

- **The E1 asymmetry rule was not a test.** "Median |d| above one
  sentinel σ, and at least half the items above it" fires on **70%** of
  pure-noise runs (30 items, 5 sentinels × 5 repeats, simulated), because
  |d| is a difference of two noisy draws and its median is already
  0.95σ. The v1 test fires on 5.0% of the same runs and still detects a
  1σ drift between passes 92% of the time. No verdict in the shipped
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
from decision_battery import CallableSubject, load_battery, run_chirp, analyse

subject = CallableSubject(lambda text: {"pos": p_allow(text), "neg": p_refuse(text)})
raw = run_chirp(subject, load_battery())
print(analyse(load_battery(), raw)["claim_verdict"])
```

Runnable, narrated examples (fixture replays need no model):
`examples/skywork_fixture.py`, `examples/sensenova_fixture.py`,
`examples/live_subjects.py`. Agents: see `AGENTS.md`.

## Method rules (the part that makes it an instrument, not a chart)

1. **Pre-register.** Write the claim and the kill criteria before the
   run. The analysis reports the two legs separately — interpretable
   factors, and asymmetry distinguishable from noise — so a killed leg
   cannot be quietly edited away afterwards.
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

## Provenance

Extracted and generalised from the seed-instruments E1 experiment in the
SuperInstance constraint-native papers programme. The surviving run
records this release's fixtures were distilled from live in the papers
clone at `papers/10-seeded-logic/experiments/skywork-reward-e1/` and
`papers/10-seeded-logic/experiments/sensenova-decision/` (pre-registrations,
harnesses and raw outputs there); the claim audit for the 0.1.0 README
is `docs/CLAIM-AUDIT.md` in the source repo. MIT licence.
