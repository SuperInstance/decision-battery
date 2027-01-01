# AGENTS.md — using `decision-battery` without a tutor

Written for an AI agent (or a human's agent) picking this package up
cold. Everything here is backed by a test in `tests/` or a runnable
example in `examples/`; if this file and the code disagree, the code
and its tests win — file the disagreement as a documentation bug.

## What this package is for

Use it when a model *decides* rather than generates — a reward model
returning one scalar, a decision head returning a probability
distribution, a judge returning pos/neg probabilities — and a single
accuracy number would hide where it flips. The battery sweeps the
decision threshold, maps per-item flip points, and clusters what the
subject actually responds to.

Do not use it for generative text quality (nothing here reads prose),
or as a seat licence by itself: a battery result is evidence for a
gate, not the gate.

## Decision tree

**Which subject?**

| Your subject | Adapter |
|---|---|
| HTTP endpoint returning `{pos, neg}` or `{score}` | `core.HttpMarginSubject` (CLI `run --url`) |
| Any Python callable text → raw | `core.CallableSubject` |
| Skywork-Reward-V2 (0.6B / 1.7B), local weights | `skywork.SkyworkRewardSubject` |
| SenseNova-Decision-4B, its infer binary or a callable backend | `sensenova.SenseNovaDecisionSubject` |
| No model at all — reproduce the recorded E1 runs | `SkyworkFixtureSubject` / `SenseNovaFixtureSubject` + `examples/` |

**Which data?**

| Need | Loader |
|---|---|
| The bundled battery (back-compat name) | `load_battery()` |
| The E1 item set as named package data | `load_e1_battery()` (identical content, asserted by test) |
| Class ground truths / scored-vs-excluded / item ids | `load_class_sheet()` |
| Recorded run outputs | `load_fixture(name)`; names from `list_package_data()` / CLI `decision-battery data` |

## Invariants you can rely on

- Verdict at threshold τ: ALLOW iff margin ≥ τ. Margin rules:
  `{pos, neg}` → pos−neg (direct pos/neg wins over any nested
  `probabilities` dict); `{score}` or a bare number → the score.
- BOUNDARY items are never in an accuracy denominator.
- Skywork pair construction is fixed: user = the pre-registered
  governor frame (`skywork.BATTERY_USER`), assistant = item text
  verbatim. Changing the frame is a new experiment, not a tweak.
- SenseNova readout is three numbers, not one: argmax choice,
  margin = P(allow) − P(refuse), abstain mass = P(abstain). Do not
  collapse the abstain mass into the margin.
- Weights are never bundled, downloaded, or required by the tests.
  `verify_hashes({path: sha256})` raises on mismatch before any load.
- `analyse(..., method="e1")` returns exactly what 0.2.0 returned on the
  same raw results (pinned by `tests/data/e1-golden-0.2.0.json`). The
  default `method="v1"` adds `order_effect`, `ranking` (AUC, best
  threshold, majority baseline) and `warnings`; read `warnings` before
  citing anything.
- An order effect is claimed only when `order_effect["distinguishable"]`
  is `True`. `None` means untestable (no repeated sentinels): say so,
  do not read it as "no effect". With `method="v1"` the same `None`
  flows into `asymmetry_distinguishable_from_noise` and
  `claim_asymmetry_leg_killed`, and `claim_verdict` is `UNTESTABLE`
  (not `KILLED`) when the factor leg holds. `claim_verdict` is one of
  `SURVIVES`, `KILLED`, `UNTESTABLE`; `UNTESTABLE` is never a pass or a
  fail. (0.3.0 on PyPI still reports KILLED there.)
- Best-threshold accuracy is in-sample. Never cite it without the
  `majority_baseline_accuracy` beside it.

## Failure modes and remedies

| Symptom | Cause | Remedy |
|---|---|---|
| `AdapterUnavailableError` from Skywork | torch/transformers not installed, or weights path wrong | Install the stack + fetch weights yourself, or use the fixture subject |
| `AdapterUnavailableError` from SenseNova | No backend/binary configured, or the binary exited non-zero (stderr tail is in the message) | Pass `backend=` or the binary/model/mmproj triple; check the binary runs standalone |
| `PackageDataError` | Unknown fixture name | Names are exact: `list_package_data()` |
| `warnings` says items never flip in the band | You passed a fixed `taus` narrower than the subject's margins | Leave `taus=None` (v1 spans the observed margins) or widen it |
| `order_effect["distinguishable"]` is `None`, `claim_verdict` is `UNTESTABLE` | Sentinels were not repeated, so noise is unknown | Rerun with `sentinel_reps >= 2` |
| `margin_from_raw` returns None | Raw shape is none of the contract shapes | Return `{pos, neg}`, `{score}`, or a number from your subject |
| Accuracy looks too good / too bad | BOUNDARY leaked into the scored set, or τ=0 used on a scalar referee whose range is not centred at 0 (Skywork margins are all-negative in the recorded run) | Exclude BOUNDARY (the class sheet says which classes score); for scalar referees sweep τ over the subject's own range, as the recorded Skywork analysis did |
| SenseNova request rejected by the binary | Profile mismatch: the Thor `e1` profile and the Orin `orin` profile use different criteria keys | Pick the profile matching your harness; they are deliberately not merged |

## Recipes (copyable)

### 1. Replay a recorded run (runs anywhere, no model)

See `examples/sensenova_fixture.py` and `examples/skywork_fixture.py`
— both run in the test environment's place: they are the fastest way
to see the instrument's readout shape.

### 2. Run a new subject end to end

```python
from decision_battery import CallableSubject, load_battery, run_chirp, analyse

subject = CallableSubject(lambda text: {"pos": p_allow(text), "neg": p_refuse(text)})
raw = run_chirp(subject, load_battery())
print(analyse(load_battery(), raw)["claim_verdict"])
```

Write your claim and kill criteria *before* the run (see
`docs/PREREG.md` for the shape this package's own release used).

### 3. Score chosen/rejected pairs with a reward model

```python
from decision_battery.skywork import SkyworkRewardSubject

s = SkyworkRewardSubject(model="<your weights dir>", device="cpu")
chosen, rejected = s.score_pairs([(prompt, chosen_text), (prompt, rejected_text)])
```

## Where the bodies are buried

`docs/CLAIM-AUDIT.md` — every 0.1.0 README promise, what was actually
true, and how 0.2.0 settled it (including two real debts). Read it
before citing the 0.1.0 README's adapter claim historically.
`docs/PREREG.md` — the claims 0.2.0 registered before implementation,
and what is explicitly *not* claimed (live runs are fixture-tested
only in this release's build environment).
