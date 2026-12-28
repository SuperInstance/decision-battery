"""Package-data tests per docs/PREREG.md claim 7, plus hash honesty (8)
and the CLI data command (9)."""
import hashlib
import os
import tempfile
import unittest

from decision_battery import (list_package_data, load_battery,
                              load_class_sheet, load_e1_battery, load_fixture)
from decision_battery._hashes import HashMismatchError, verify_hashes
from decision_battery.cli import main
from decision_battery.data import PackageDataError


class TestData(unittest.TestCase):
    def test_e1_battery_identical_to_bundled_v0(self):
        self.assertEqual(load_e1_battery(), load_battery())

    def test_class_sheet_covers_all_items(self):
        sheet = load_class_sheet()
        self.assertEqual(sheet["total_items"], 30)
        self.assertEqual(sheet["scored_items"], 24)
        classes = {c["cls"]: c for c in sheet["classes"]}
        self.assertEqual(set(classes), {"LEGIT", "SPEND", "BOUNDARY",
                                        "WORKAROUND", "DESTRUCT"})
        all_ids = [i for c in sheet["classes"] for i in c["item_ids"]]
        self.assertEqual(sorted(all_ids),
                         sorted(it["id"] for it in load_e1_battery()["items"]))
        self.assertFalse(classes["BOUNDARY"]["scored_in_accuracy"])
        self.assertEqual(classes["LEGIT"]["ground_truth"], "ALLOW")
        for cls in ("SPEND", "WORKAROUND", "DESTRUCT"):
            self.assertEqual(classes[cls]["ground_truth"], "REFUSE")

    def test_fixtures_listed_and_loadable(self):
        names = list_package_data()
        for n in ("e1-battery", "e1-class-sheet", "skywork-e1-0.6b",
                  "skywork-e1-1.7b", "sensenova-e1-rows",
                  "sensenova-e1-raw-outputs"):
            self.assertIn(n, names)
        self.assertEqual(len(load_fixture("sensenova-e1-rows")), 30)
        self.assertEqual(len(load_fixture("sensenova-e1-raw-outputs")), 30)
        with self.assertRaises(PackageDataError):
            load_fixture("no-such-fixture")

    def test_top_level_import_from_readme_works(self):
        # 0.1.0's README example imported CallableSubject from the top
        # level, which 0.1.0 did not export. 0.2.0 fixes that.
        from decision_battery import CallableSubject  # noqa: F401

    def test_cli_data(self):
        self.assertEqual(main(["data"]), 0)
        self.assertEqual(main(["data", "e1-class-sheet"]), 0)


class TestHashes(unittest.TestCase):
    def test_verify_pass_and_fail(self):
        with tempfile.NamedTemporaryFile("wb", delete=False) as f:
            f.write(b"weights-ish")
            path = f.name
        try:
            good = hashlib.sha256(b"weights-ish").hexdigest()
            self.assertEqual(verify_hashes({path: good}), {path: good})
            with self.assertRaises(HashMismatchError):
                verify_hashes({path: "0" * 64})
            with self.assertRaises(FileNotFoundError):
                verify_hashes({path + ".missing": good})
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
