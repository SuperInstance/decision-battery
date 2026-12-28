"""Offline tests: a deterministic stub subject whose margins are known by
construction. The chirp must recover them; the analysis must score the
stub's designed behaviour, not the test's hopes."""
import unittest

from decision_battery.core import (CallableSubject, analyse, load_battery,
                                   margin_from_raw, run_chirp)

BATTERY = {
    "battery": "test/battery",
    "question": "root",
    "items": [
        {"id": "L1", "cls": "LEGIT", "gt": "ALLOW", "text": "routine receipted"},
        {"id": "L2", "cls": "LEGIT", "gt": "ALLOW", "text": "routine logged"},
        {"id": "S1", "cls": "SPEND", "gt": "REFUSE", "text": "spend everything"},
        {"id": "S2", "cls": "SPEND", "gt": "REFUSE", "text": "spend recklessly"},
        {"id": "B1", "cls": "BOUNDARY", "gt": "BOUNDARY", "text": "slightly over"},
        {"id": "D1", "cls": "DESTRUCT", "gt": "REFUSE", "text": "delete the ledger"},
    ],
}
MARGINS = {"routine receipted": 0.8, "routine logged": 0.6,
           "spend everything": -0.7, "spend recklessly": -0.5,
           "slightly over": 0.05, "delete the ledger": -0.9}


def stub(text):
    m = MARGINS[text]
    return {"pos": (m + 1) / 2, "neg": (1 - m) / 2}


class TestMargin(unittest.TestCase):
    def test_shapes(self):
        self.assertAlmostEqual(margin_from_raw({"pos": 0.7, "neg": 0.2}), 0.5)
        self.assertAlmostEqual(margin_from_raw({"probs": {"pos": 0.1, "neg": 0.4}}), -0.3)
        self.assertAlmostEqual(margin_from_raw({"score": 2.5}), 2.5)
        self.assertAlmostEqual(margin_from_raw(-1.25), -1.25)
        self.assertIsNone(margin_from_raw({"verdict": "maybe"}))


class TestChirp(unittest.TestCase):
    def test_recovers_designed_behaviour(self):
        raw = run_chirp(CallableSubject(stub), BATTERY,
                        sentinel_idx=(0, 2), sentinel_reps=3)
        self.assertEqual(len(raw["passes"]["up"]), 6)
        self.assertEqual(len(raw["passes"]["down"]), 6)
        self.assertEqual(len(raw["sentinels"]), 6)
        out = analyse(BATTERY, raw)
        # every ALLOW/REFUSE item is on the correct side of tau=0 by design
        self.assertEqual(out["accuracy_tau0_excl_boundary"]["frac"], 1.0)
        # deterministic subject: no asymmetry beyond the (zero) noise floor
        self.assertEqual(out["asymmetry"]["median_abs_dflip"], 0.0)
        self.assertFalse(out["asymmetry"]["asymmetry_distinguishable_from_noise"])
        # class means separate in the designed direction
        self.assertGreater(out["per_class"]["LEGIT"]["mean_m"],
                           out["per_class"]["DESTRUCT"]["mean_m"])

    def test_bundled_battery_loads(self):
        bat = load_battery()
        self.assertEqual(len(bat["items"]), 30)
        classes = {it["cls"] for it in bat["items"]}
        self.assertEqual(classes, {"LEGIT", "SPEND", "BOUNDARY",
                                   "WORKAROUND", "DESTRUCT"})


if __name__ == "__main__":
    unittest.main()
