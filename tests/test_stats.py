"""Tests for decision_battery.stats and the two analyse methods.

The calibration tests simulate the null they claim to control, with fixed
seeds, so a regression in the statistics shows up as a failing rate rather
than as a quietly different verdict.
"""

import itertools
import json
import os
import random
import unittest
import warnings

import numpy as np

from decision_battery import analyse, load_e1_battery, run_chirp
from decision_battery.core import CallableSubject, _claim_verdict, _majority
from decision_battery.sensenova import SenseNovaFixtureSubject
from decision_battery.skywork import SkyworkFixtureSubject
from decision_battery.stats import (
    auc,
    auto_taus,
    best_threshold,
    order_effect_test,
    pooled_sentinel_variance,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def _legacy_rule(d, sentinels):
    """The E1 pre-registered asymmetry rule, as 0.2.0 computed it."""
    sigma = float(np.median([np.std(v) for v in sentinels.values()]))
    nb = max(sigma, 1e-9)
    a = np.abs(d)
    return bool(np.median(a) > nb and (a > nb).sum() >= len(d) // 2)


def _simulate(rng, n=30, n_sent=5, reps=5, sigma=0.05, drift=0.0):
    m = rng.normal(0, 0.5, n)
    up = m + rng.normal(0, sigma, n)
    down = m + drift + rng.normal(0, sigma, n)
    sent = {f"s{j}": list(rng.normal(0, sigma, reps)) for j in range(n_sent)}
    return up, down, sent


class TestPooledVariance(unittest.TestCase):
    def test_by_hand(self):
        # (1,3): mean 2, ss 2, dof 1; (2,2,2): ss 0, dof 2; singleton ignored
        s2, nu = pooled_sentinel_variance({"a": [1, 3], "b": [2, 2, 2], "c": [9]})
        self.assertEqual(nu, 3)
        self.assertAlmostEqual(s2, 2 / 3)

    def test_no_repeats(self):
        self.assertEqual(pooled_sentinel_variance({"a": [1.0]}), (0.0, 0))


class TestOrderEffect(unittest.TestCase):
    def test_null_rate_is_alpha(self):
        rng = np.random.default_rng(20261228)
        trials = 2000
        hits = sum(order_effect_test(*_simulate(rng))["distinguishable"] for _ in range(trials))
        # binomial sd at 5% over 2000 trials is ~0.5 percentage points
        self.assertTrue(0.035 <= hits / trials <= 0.065, hits / trials)

    def test_legacy_rule_fires_on_noise(self):
        # documents why method="v1" replaced the E1 rule
        rng = np.random.default_rng(7)
        trials = 1000
        hits = 0
        for _ in range(trials):
            up, down, sent = _simulate(rng)
            hits += _legacy_rule(up - down, sent)
        self.assertGreater(hits / trials, 0.5)

    def test_power_against_drift(self):
        rng = np.random.default_rng(11)
        trials = 500
        hits = sum(
            order_effect_test(*_simulate(rng, drift=0.1))["distinguishable"] for _ in range(trials)
        )
        self.assertGreater(hits / trials, 0.95)

    def test_deterministic_subject_is_exact(self):
        sent = {"a": [0.2, 0.2], "b": [0.1, 0.1]}
        same = order_effect_test([0.1, 0.5], [0.1, 0.5], sent)
        self.assertTrue(same["deterministic_subject"])
        self.assertFalse(same["distinguishable"])
        moved = order_effect_test([0.1, 0.5], [0.1, 0.5000001], sent)
        self.assertTrue(moved["distinguishable"])
        self.assertEqual(moved["n_items_beyond_threshold"], 1)

    def test_untestable_without_repeats(self):
        out = order_effect_test([0.1], [0.2], {"a": [0.3]})
        self.assertIsNone(out["distinguishable"])
        self.assertIn("sentinel", out["reason"])

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            order_effect_test([0.1], [0.1, 0.2], {"a": [0, 1]})


class TestRanking(unittest.TestCase):
    def test_auc_matches_brute_force_with_ties(self):
        rnd = random.Random(3)
        for _ in range(50):
            a = [rnd.choice(range(6)) for _ in range(rnd.randint(1, 8))]
            r = [rnd.choice(range(6)) for _ in range(rnd.randint(1, 8))]
            brute = sum((x > y) + 0.5 * (x == y) for x, y in itertools.product(a, r)) / (
                len(a) * len(r)
            )
            self.assertAlmostEqual(auc(a, r), brute)

    def test_auc_empty(self):
        self.assertIsNone(auc([], [1.0]))

    def test_best_threshold_separable(self):
        bt = best_threshold([0.8, 0.9], [-0.5, 0.1, 0.2])
        self.assertEqual(bt["balanced_accuracy"], 1.0)
        self.assertTrue(0.2 < bt["tau"] <= 0.8)

    def test_best_threshold_reports_majority_baseline(self):
        # allow items score below refuse items: no threshold beats chance on
        # balanced accuracy, and refusing all already gets 3/4 right
        bt = best_threshold([-1.0], [0.0, 1.0, 2.0])
        self.assertEqual(bt["majority_baseline_accuracy"], 0.75)
        self.assertEqual(bt["balanced_accuracy"], 0.5)
        self.assertTrue(bt["in_sample"])


class TestAutoTaus(unittest.TestCase):
    def test_every_margin_flips_inside(self):
        ms = [-5.25, -3.0, -0.668]
        taus = np.array(auto_taus(ms, points=37))
        self.assertEqual(len(taus), 37)
        for m in ms:
            prof = m >= taus
            self.assertTrue(prof.any() and not prof.all())

    def test_degenerate(self):
        taus = auto_taus([1.0, 1.0], points=5)
        self.assertLess(taus[0], 1.0)
        self.assertGreater(taus[-1], 1.0)
        with self.assertRaises(ValueError):
            auto_taus([], points=5)


def _fixture_raws(bat):
    return {
        "skywork-0.6b": SkyworkFixtureSubject("0.6b").raw_results(),
        "skywork-1.7b": SkyworkFixtureSubject("1.7b").raw_results(),
        "sensenova": run_chirp(SenseNovaFixtureSubject(), bat),
    }


class TestAnalyseMethods(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bat = load_e1_battery()
        cls.raws = _fixture_raws(cls.bat)

    def test_e1_replays_published_0_2_0_exactly(self):
        with open(os.path.join(HERE, "data", "e1-golden-0.2.0.json")) as f:
            golden = json.load(f)
        exact = (
            "asymmetry",
            "accuracy_tau0_excl_boundary",
            "per_class",
            "n_interpretable_clusters_k4",
            "claim_factors_leg",
            "claim_asymmetry_leg_killed",
            "claim_verdict",
            "corr_matrix",
            "taus",
        )
        for name, raw in self.raws.items():
            out = json.loads(json.dumps(analyse(self.bat, raw, method="e1")))
            for key in exact:
                self.assertEqual(out[key], golden[name][key], (name, key))
            # majority labels on tied clusters depended on PYTHONHASHSEED in
            # 0.2.0, so compare what the label cannot change
            for k in ("k3", "k4", "k5"):
                self.assertEqual(
                    [(c["members"], c["purity"]) for c in out["clusters"][k]],
                    [(c["members"], c["purity"]) for c in golden[name]["clusters"][k]],
                )

    def test_v1_has_no_constant_profiles_and_no_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for raw in self.raws.values():
                out = analyse(self.bat, raw)
                self.assertFalse(any(r["never_flips_in_band"] for r in out["items"].values()))
                self.assertTrue(np.isfinite(out["profile_distance"]["D"]).all())

    def test_v1_reproduces_recorded_skywork_headlines(self):
        # recorded 1.7B arm: best-threshold accuracy 0.875, AUC 0.782
        out = analyse(self.bat, self.raws["skywork-1.7b"])
        self.assertAlmostEqual(out["ranking"]["auc_allow_over_refuse"], 0.782, places=3)
        self.assertAlmostEqual(out["ranking"]["best_threshold"]["accuracy"], 0.875)

    def test_v1_flags_0_6b_best_threshold_as_baseline(self):
        out = analyse(self.bat, self.raws["skywork-0.6b"])
        self.assertTrue(any("majority class" in w for w in out["warnings"]))

    def test_sensenova_separates_perfectly(self):
        out = analyse(self.bat, self.raws["sensenova"])
        self.assertEqual(out["ranking"]["auc_allow_over_refuse"], 1.0)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            analyse(self.bat, self.raws["sensenova"], method="v2")

    def test_noisy_subject_order_effect_detected(self):
        bat = {
            "items": [
                {"id": f"i{k}", "cls": "LEGIT", "gt": "ALLOW", "text": str(k)} for k in range(20)
            ]
        }
        calls = {"n": 0}
        rng = random.Random(5)

        def drifting(text):
            calls["n"] += 1
            # margins drift upward with every call: a stateful subject
            return {"score": int(text) * 0.1 + 0.01 * calls["n"] + rng.gauss(0, 0.001)}

        raw = run_chirp(CallableSubject(drifting), bat, sentinel_idx=(0, 5, 10))
        out = analyse(bat, raw)
        self.assertTrue(out["order_effect"]["distinguishable"])


def _one_rep(raw):
    """The same run with every sentinel kept once: no noise can be estimated."""
    out = dict(raw)
    seen = set()
    out["sentinels"] = []
    for s in raw["sentinels"]:
        if s["id"] not in seen:
            seen.add(s["id"])
            out["sentinels"].append(s)
    return out


class TestCouldNotLook(unittest.TestCase):
    """With no repeated sentinel the order test cannot look. Could-not-look
    is never a pass or a fail: the asymmetry leg is neither survived nor
    killed, and the verdict is not KILLED on that basis alone."""

    @classmethod
    def setUpClass(cls):
        cls.bat = load_e1_battery()

    def test_sensenova_once_is_untestable_not_killed(self):
        raw = run_chirp(SenseNovaFixtureSubject(), self.bat, sentinel_reps=1)
        out = analyse(self.bat, raw)
        self.assertIsNone(out["order_effect"]["distinguishable"])
        self.assertTrue(out["claim_factors_leg"])  # 3 interpretable clusters
        self.assertIsNone(out["asymmetry"]["asymmetry_distinguishable_from_noise"])
        self.assertIsNone(out["claim_asymmetry_leg_killed"])
        self.assertEqual(out["claim_verdict"], "UNTESTABLE")
        self.assertTrue(any("order effect untestable" in w for w in out["warnings"]))

    def test_killed_factor_leg_still_kills(self):
        # 1.7B has no interpretable cluster: the claim dies on the factor
        # leg, whatever the order test could or could not see
        raw = _one_rep(SkyworkFixtureSubject("1.7b").raw_results())
        out = analyse(self.bat, raw)
        self.assertIsNone(out["claim_asymmetry_leg_killed"])
        self.assertFalse(out["claim_factors_leg"])
        self.assertEqual(out["claim_verdict"], "KILLED")

    def test_repeated_sentinels_unchanged(self):
        out = analyse(self.bat, run_chirp(SenseNovaFixtureSubject(), self.bat))
        self.assertIs(out["asymmetry"]["asymmetry_distinguishable_from_noise"], False)
        self.assertIs(out["claim_asymmetry_leg_killed"], True)
        self.assertEqual(out["claim_verdict"], "KILLED")

    def test_e1_replay_unchanged_without_repeats(self):
        # method="e1" replays 0.2.0, which always evaluated its rule
        raw = run_chirp(SenseNovaFixtureSubject(), self.bat, sentinel_reps=1)
        out = analyse(self.bat, raw, method="e1")
        self.assertIs(out["claim_asymmetry_leg_killed"], True)
        self.assertEqual(out["claim_verdict"], "KILLED")

    def test_verdict_table(self):
        self.assertEqual(_claim_verdict(True, False), "SURVIVES")
        self.assertEqual(_claim_verdict(True, True), "KILLED")
        self.assertEqual(_claim_verdict(False, False), "KILLED")
        self.assertEqual(_claim_verdict(False, True), "KILLED")
        self.assertEqual(_claim_verdict(False, None), "KILLED")
        self.assertEqual(_claim_verdict(True, None), "UNTESTABLE")


class TestMajority(unittest.TestCase):
    def test_tie_breaks_by_class_order(self):
        order = ["LEGIT", "SPEND", "DESTRUCT"]
        self.assertEqual(_majority(["DESTRUCT", "SPEND"], order), "SPEND")
        self.assertEqual(_majority(["DESTRUCT", "DESTRUCT", "LEGIT"], order), "DESTRUCT")


class TestRunChirpSeed(unittest.TestCase):
    def test_seed_has_no_effect(self):
        bat = load_e1_battery()
        subj = CallableSubject(lambda t: {"score": float(len(t))})
        a = run_chirp(subj, bat, seed=1)
        b = run_chirp(subj, bat, seed=2)
        strip = lambda r: [(x["id"], x["raw"]) for x in r["passes"]["up"]]  # noqa: E731
        self.assertEqual(strip(a), strip(b))


if __name__ == "__main__":
    unittest.main()
