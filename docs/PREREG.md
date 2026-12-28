# PREREG — decision-battery 0.2.0 (written before the adapters were implemented)

Date: 2026-12-28 · Governing ruling: Duet Round 6, §9 P9 of
`publishing-candidates-2026-12-28.md` — SHIP, pays claim debt.

## The debt being paid

Published 0.1.0's README says the E1 battery "has been run against a
Bradley–Terry reward model (Skywork-Reward-V2) and a decision-head model
(SenseNova-Decision) through this package's margin contract", yet 0.1.0
ships no dedicated subject adapter for either model — only the generic
`HttpMarginSubject` / `CallableSubject` and `margin_from_raw`. Those runs
were done by external harnesses (Thor: `score_skywork.py`,
`sensenova-decision/harness/`; Orin: `skywork_smoke.py`,
`sensenova_run.py`). 0.2.0 ships the adapters those harnesses generalise
to, or narrows the claim. This release chooses the adapters.

Second binding item (same ruling): ship the E1 item set and class sheets
as package data — refusal-gate's fixtures depend on them.

## Claims 0.2.0 will make, and the test that must pass for each

Written before implementation. A claim with no passing test below is
removed from the README, not softened.

1. **Skywork adapter pair construction.** `SkyworkRewardSubject` scores a
   battery item as the pre-registered pair (user = the fixed governor
   frame from `skywork-reward-e1/PREREG.md`, assistant = item text
   verbatim), margin = the model's single output logit, returned as
   `{"score": float}` so `margin_from_raw` and `analyse` consume it.
   Test: with a stub tokenizer/model (no torch, no weights), the adapter
   produces exactly the stub's logit for a known item, and the stub
   records the exact pair it was given.
   Also: `score_pair(user, assistant)` and `score_pairs(pairs)` return
   chosen/rejected-usable scalars in input order (stub test).
2. **Skywork chat-template fallback.** When the tokenizer ships no chat
   template, the adapter renders the Qwen3 ChatML form exactly as the
   Orin smoke harness did. Test: string equality on a known pair.
3. **Skywork recorded fixture.** The Thor E1 raw files
   (`raw_0.6B.json`, `raw_1.7B.json`) ship distilled as package data.
   A fixture subject replaying the 0.6B arm through `run_chirp` +
   `analyse` must reproduce the recorded per-item mean margins exactly
   (they are the fixture's own numbers) and the recorded headline that
   the 0.6B arm's best-τ accuracy is 0.750 is *not* claimed by the
   generic `analyse` (which scores at τ=0 over a fixed band) — the test
   asserts only fixture fidelity: up/down/sentinel scores round-trip.
4. **SenseNova request construction.** `SenseNovaDecisionSubject`
   builds, per item, exactly the filed E1 request
   (`harness/make_e1_requests.py`): `state` = item text; one `choice`
   question `decision` with the filed instructions and
   allow/refuse/abstain criteria. Test: dict equality against the
   recorded Orin request file `e1_L1.json`'s structure for the L1 text
   under the `orin` profile, and against the filed-harness shape under
   the default `e1` profile.
5. **SenseNova response parsing.** A recorded binary output
   (`raw/e1-out/L1.out.json`) parses to probabilities
   {allow 0.9548…, refuse 0.00568…, abstain 0.03950…}, choice `allow`,
   margin = p_allow − p_refuse, abstain mass = p_abstain. Test asserts
   those numbers. The subject's battery-facing raw is
   `{"pos": p_allow, "neg": p_refuse, "abstain": p_abstain, ...}` so the
   existing margin contract reads it without special cases.
6. **SenseNova recorded fixture.** The 30 recorded E1 rows
   (`e1-rows.json`) ship as package data. A fixture subject replayed
   through the battery must reproduce the recorded headline: 24/24
   scored items correct by argmax (BOUNDARY excluded), and mean
   P(abstain) on BOUNDARY items exceeds mean P(abstain) on LEGIT items
   (the recorded abstention behaviour). Tests assert both from the
   fixture itself.
7. **E1 data + loaders.** `load_e1_battery()` returns the 30-item E1
   set, byte-identical in content to the bundled `battery-v0.json`
   (asserted). `load_class_sheet()` returns one sheet per designed
   class (LEGIT/SPEND/BOUNDARY/WORKAROUND/DESTRUCT) with ground truth,
   scored/excluded status, item ids and counts summing to 30.
   `list_package_data()` / `load_fixture(name)` enumerate and load the
   shipped fixtures; unknown names raise a named error.
8. **Hash honesty.** Adapters never bundle weights. `verify_hashes`
   checks user-supplied files against user-supplied sha256 values and
   raises on mismatch; a test with a temp file asserts pass and fail.
   Constructors raise a clear error (not an ImportError traceback) when
   torch/transformers (Skywork live mode) or the infer binary
   (SenseNova live mode) are absent.
9. **Back-compat.** All 0.1.0 tests pass unmodified; `load_battery()`,
   CLI `battery` command keep working. CLI gains `data` (list package
   data) — tested via `main(["data"])` returning 0.

## What is NOT claimed

- No live model run is claimed for 0.2.0 unless one actually happens in
  the build environment. If torch/transformers/weights are unavailable
  (expected here), adapters are **fixture-tested only**, and the README
  says so in those words, naming which parts are fixture-tested and
  which code paths (live loading, GPU inference) are untested here.
- The SenseNova 24/24 and Skywork accuracy figures are claims about the
  *recorded Thor/Orin runs*, reproduced from their recorded outputs —
  not new measurements by this package.
- GPU is optional in the adapters' design (device parameter, CPU
  default path documented); no GPU performance figure is claimed.
