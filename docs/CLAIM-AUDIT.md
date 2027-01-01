# Claim audit — 0.1.0 README vs 0.1.0 code, and how 0.2.0 settles each

Audited 2026-12-28 for the 0.2.0 depth release (Duet Round 6 claim-debt
rule: a claim is paid by implementing + testing it, or by narrowing the
text). Every 0.1.0 README promise, in order:

| # | 0.1.0 promise | 0.1.0 state | 0.2.0 settlement |
|---|---|---|---|
| 1 | Battery: fixed versioned set, bundled v0 = 30 governor/ledger proposals, 5 classes × 6 | True; tested in 0.1.0 | Kept. E1 set + class sheets now also ship as named package data (`load_e1_battery`, `load_class_sheet`), tested for identity with the bundled v0 and full item coverage |
| 2 | Chirp sweeps τ both directions with sentinel repeats; analysis reports flip points, asymmetry vs measured noise floor, accuracy at τ=0 excl. boundary, per-class separation, flip-profile clustering with ≥2/3 purity rule | True; implemented in `core.analyse`, tested on a stub | Kept unchanged |
| 3 | First subject (ternary judge) scored 25%, all 30 "settled +" | Historical claim about the E1 experiment, not a package capability | Kept, unchanged wording |
| 4 | "the same battery, unmodified, has been run against a Bradley–Terry reward model (Skywork-Reward-V2) and a decision-head model (SenseNova-Decision) **through this package's margin contract**" | **DEBT.** The runs happened (Thor/Orin harnesses), but 0.1.0 shipped no dedicated adapter for either model — only the generic margin contract. A reader could not reproduce either subject from the package | **Paid by depth:** dedicated `SkyworkRewardSubject` and `SenseNovaDecisionSubject` adapters ship, generalising the exact harnesses that ran (pair construction / request profiles documented per harness, incl. where the Thor and Orin harnesses differed). Recorded outputs of both runs ship as fixtures and the adapters are fixture-tested. README reworded to say which parts are fixture-tested vs live-run |
| 5 | Subject contract table: `{pos,neg}` → p−n; `{score}`/bare number → score | True, with a latent bug: a raw carrying both pos/neg *and* a `probabilities` sub-dict in allow/refuse naming returned None | Fixed in 0.2.0 (direct pos/neg wins); regression-tested via the SenseNova battery raw shape |
| 6 | Quick start: `pip install`, CLI run/analyse/battery; Python example `from decision_battery import CallableSubject, ...` | **DEBT (small, real).** `CallableSubject` was not exported at top level in 0.1.0, so the README's own Python example raised ImportError | **Paid:** top-level export added; a test imports exactly what the README example imports |
| 7 | Method rules 1–5 (pre-register, widen band, up/down, sentinels, boundary excluded) | Method statements, implemented as described in `analyse`/`run_chirp` | Kept |
| 8 | Battery format is plain JSON; write your own | True | Kept; class-sheet format now documented too |
| 9 | Provenance: "battery, pre-registration and first results: `papers-programme/experiments/seed-instruments-e1`" | **Narrowed.** That path does not exist in the current papers clone; the surviving records live at `papers/10-seeded-logic/experiments/skywork-reward-e1/` and `.../sensenova-decision/` (plus the original E1 in the programme's history) | README provenance corrected to the paths that exist |

## 0.2.0's own claims, with their test basis

- Skywork adapter pair construction, ChatML fallback, pair scoring:
  stub-tested (no torch in the build environment). **Not live-run.**
- SenseNova request construction (both profiles), response parsing,
  binary-backend contract: tested against recorded raw outputs and a
  stub backend. **Live binary not run** in the build environment.
- Recorded headlines reproduced from shipped fixtures by tests:
  SenseNova 24/24 argmax on scored items + BOUNDARY abstain mass >
  LEGIT abstain mass; Skywork fixture margins round-trip exactly
  through `analyse`, sentinel σ = 0.
- No claim in the 0.2.0 README lacks a test in `tests/` or is not
  explicitly labelled as a recorded result of the Thor/Orin runs.

## 0.3.0 addendum: claims about the analysis itself

Audited 2026-12-28 against 0.2.0's code by replaying the shipped fixtures
and simulating the null each statistic claims to control.

| # | 0.2.0 claim | Finding | 0.3.0 settlement |
|---|---|---|---|
| 10 | "up/down asymmetry against the measured noise floor" | The rule compared the median of `\|up − down\|` with one sentinel σ. `\|up − down\|` has median 0.95σ under pure noise, so the rule fired on 70% of simulated noise runs (30 items, 5 × 5 sentinels). Not a noise floor in any testing sense | **Paid by depth:** exact drift t-test + dispersion F-test on pooled sentinel variance (`stats.order_effect_test`), null rate 5.0% by seeded simulation in the test suite. E1 rule kept only as `method="e1"` for replay |
| 11 | "per-item flip points" over the default band | For scalar referees most items never flip in −0.90..+0.90 (29/30 for Skywork 0.6B), so the flip points and clusters said nothing | **Paid:** v1 band spans observed margins; a warning names any item that still never flips |
| 12 | "hierarchical clustering of flip profiles" | Correlation is undefined for constant profiles; 0.2.0 set it to 0, putting identical items at distance 0.5 | **Paid:** Hamming distance in v1 |
| 13 | `run_chirp(..., seed=...)` | Seed built an RNG that nothing used | **Narrowed:** documented as no effect |
| 14 | Recorded Skywork headlines (README/AGENTS) | Not computable by the package (no best-threshold or AUC function) | **Paid:** `ranking` in v1; 1.7B headlines reproduced by test. 0.6B's 0.750 is the refuse-all baseline, now flagged |

## Unreleased addendum: 0.3.0's own claims

Audited 2026-12-29 against 0.3.0 as published, with the proving ground
(README Table 6).

| # | 0.3.0 claim | Finding | Settlement (Unreleased) |
|---|---|---|---|
| 15 | "a run with no repeated sentinels is reported as untestable instead of passing" (CHANGELOG 0.3.0) | **Half true.** `order_effect.distinguishable` was `None` and a warning said untestable, but `asymmetry_distinguishable_from_noise` became `False`, `claim_asymmetry_leg_killed` `True` and `claim_verdict` `KILLED`: could-not-look was read as a fail | **Paid:** both fields are `None` in that case and `claim_verdict` is `UNTESTABLE` when the factor leg holds (a killed factor leg still gives `KILLED`). Tested in `tests/test_stats.py::TestCouldNotLook`; `method="e1"` unchanged |
