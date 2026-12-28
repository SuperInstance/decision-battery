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
