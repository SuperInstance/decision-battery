"""CLI smoke tests: every subcommand runs offline and writes what it says."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

from decision_battery.cli import main
from decision_battery.skywork import SkyworkFixtureSubject


class TestCli(unittest.TestCase):
    def _run(self, argv):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = main(argv)
        return rc, buf.getvalue()

    def test_battery_and_data(self):
        rc, out = self._run(["battery"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(json.loads(out)["items"]), 30)
        rc, out = self._run(["data"])
        self.assertIn("skywork-e1-0.6b", out.split())

    def test_analyse_both_methods(self):
        raw = SkyworkFixtureSubject("1.7b").raw_results()
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "raw.json")
            with open(rp, "w") as f:
                json.dump(raw, f)
            for method in ("v1", "e1"):
                op = os.path.join(d, f"{method}.json")
                rc, _ = self._run(["analyse", rp, "--out", op, "--method", method])
                self.assertEqual(rc, 0)
                with open(op) as f:
                    self.assertEqual(json.load(f)["method"], method)


if __name__ == "__main__":
    unittest.main()
