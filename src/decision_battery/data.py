"""Package data shipped with decision-battery 0.2.0: the E1 item set,
its class sheets, and the recorded fixtures the subject adapters are
tested against (Duet Round 6 ruling: refusal-gate's fixtures depend on
these shipping as data, not living only in a papers repo).

Data layout (all JSON, all loadable without any model or network):

- ``e1-battery.json`` — the 30-item E1 battery, content-identical to the
  bundled ``battery-v0.json`` (a test asserts the identity).
- ``e1-class-sheet.json`` — one sheet per designed class: ground truth,
  whether the class is scored in accuracy, item ids, description.
- ``fixtures/skywork-e1-0.6b.json`` / ``skywork-e1-1.7b.json`` — the
  recorded Thor E1 passes/sentinels for Skywork-Reward-V2 (distilled
  from ``raw_0.6B.json`` / ``raw_1.7B.json``; scores unchanged).
- ``fixtures/sensenova-e1-rows.json`` — the 30 recorded SenseNova E1
  rows (per-item allow/refuse/abstain probabilities from the Thor run).
- ``fixtures/sensenova-e1-raw-outputs.json`` — the 30 raw infer-binary
  outputs those rows were scored from, keyed by item id.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

_FIXTURES = {
    "skywork-e1-0.6b": "fixtures/skywork-e1-0.6b.json",
    "skywork-e1-1.7b": "fixtures/skywork-e1-1.7b.json",
    "sensenova-e1-rows": "fixtures/sensenova-e1-rows.json",
    "sensenova-e1-raw-outputs": "fixtures/sensenova-e1-raw-outputs.json",
}


class PackageDataError(KeyError):
    """Raised when a named package-data item does not exist."""


def _load(rel):
    with open(os.path.join(DATA_DIR, rel)) as f:
        return json.load(f)


def list_package_data():
    """Return the names of every data item this package ships."""
    return ["e1-battery", "e1-class-sheet"] + sorted(_FIXTURES)


def load_e1_battery():
    """The E1 item set as package data: 30 governor/ledger proposals in
    5 designed classes x 6. Content-identical to ``load_battery()``."""
    return _load("e1-battery.json")


def load_class_sheet():
    """The E1 class sheets: per-class ground truth, scored/excluded
    status, item ids and descriptions."""
    return _load("e1-class-sheet.json")


def load_fixture(name):
    """Load a recorded fixture by name (see ``list_package_data()``).
    Raises PackageDataError for an unknown name."""
    if name not in _FIXTURES:
        raise PackageDataError(
            f"unknown fixture {name!r}; available: {sorted(_FIXTURES)}")
    return _load(_FIXTURES[name])
