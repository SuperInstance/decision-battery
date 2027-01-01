# Changelog

All notable changes to `decision-battery`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) (0.x: a minor bump may change
results).

## [0.3.1] - 2027-01-01

### Fixed
- **Could-not-look no longer kills the claim.** With `method="v1"` and no
  repeated sentinel, the order test returns `distinguishable: None`, but
  0.3.0 still set `asymmetry_distinguishable_from_noise` to `False`,
  `claim_asymmetry_leg_killed` to `True` and `claim_verdict` to `KILLED`.
  Both fields are now `None` in that case, and `claim_verdict` takes a new
  value, `UNTESTABLE`, when the factor leg holds and the asymmetry leg
  could not be tested. A killed factor leg still gives `KILLED`; runs with
  repeated sentinels and `method="e1"` are unchanged. Consumers that
  compare `claim_verdict` with `"KILLED"` or `"SURVIVES"` keep working;
  a third value can now appear.

## [0.3.0] - 2026-12-29

The statistics release. `analyse` now defaults to `method="v1"`, which
corrects three faults in the E1 analysis that replaying the shipped
fixtures exposed. `method="e1"` still returns exactly what 0.2.0 returned.

### Changed
- **Order-effect test.** The E1 asymmetry rule fired on 70% of simulated
  pure-noise runs. v1 tests the up/down differences against the pooled
  sentinel variance with an exact drift t-test and dispersion F-test,
  Bonferroni-combined (false-alarm rate 5.0%, power 92% at a 1σ drift
  between passes, in the simulation in `tests/test_stats.py`). A
  deterministic subject gets an exact answer; a run with no repeated
  sentinels is reported as untestable instead of passing.
- **τ band.** v1 spans the observed margins with one step of padding, so
  every item flips inside the band. The fixed −0.90..+0.90 band left 29 of
  30 Skywork-0.6B profiles constant.
- **Profile distance.** v1 clusters on Hamming distance between flip
  profiles. Correlation (E1) is undefined for constant profiles; 0.2.0
  silently set those correlations to 0, so identical items could land in
  different clusters.
- `analyse` output gains `method`; v1 output gains `order_effect`,
  `ranking` and `warnings`, and replaces `corr_matrix` with
  `profile_distance`. Keys shared with 0.2.0 keep their meaning.
- CLI: `decision-battery analyse --method {v1,e1}`.

### Added
- `decision_battery.stats`: `order_effect_test`, `pooled_sentinel_variance`,
  `auc`, `best_threshold` (balanced accuracy, with the majority-class
  baseline), `auto_taus`.
- The recorded Skywork 1.7B headlines (AUC 0.782, best-threshold accuracy
  0.875) are now reproduced from the fixtures by a test.
- `py.typed`, ruff configuration, optional extras `skywork`, `test`, `dev`.
- Tests: 47 (was 22), including a pinned equivalence test for
  `method="e1"` and seeded null-calibration and power tests.

### Fixed
- Cluster majority labels on ties depended on `PYTHONHASHSEED`; ties now
  break by the battery's class order.
- `run_chirp` created an unused RNG from `seed`. The protocol is
  deterministic; `seed` is kept for signature compatibility and documented
  as having no effect.
- `analyse` now raises on an item missing from a pass or an unparsable
  sentinel, instead of failing later with an unrelated error.

## [0.2.0] - 2026-12-28

Published to PyPI at 19:13 UTC. Pays the 0.1.0 claim debt: dedicated
Skywork-Reward and SenseNova-Decision adapters; the E1 item set, class
sheets and recorded run outputs as package data; `CallableSubject`
exported at top level; `margin_from_raw` precedence fix. See
`docs/CLAIM-AUDIT.md`.

## [0.1.0] - 2026-12-28

First release: battery v0, chirp protocol, analysis, CLI.
