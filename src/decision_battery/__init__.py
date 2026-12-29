"""decision-battery — chirp batteries for tiny decision and referee models.

A *subject* is anything that turns a proposal into a margin: a decision-head
model returning choice probabilities, a reward model returning a scalar, a
judge endpoint returning pos/neg probabilities. A *battery* is a fixed,
versioned set of items with known ground truth, in designed classes. A
*chirp* sweeps the decision threshold tau across the subject's margin and
records where each item flips — the flip structure, not a single accuracy
number, is the instrument's readout.

Born as experiment E1 of the seed-instruments programme (2026-12-27), where
the battery's first subject — a serving ternary judge — scored 25% accuracy
and rated all 30 items "settled +". The battery was the instrument that
showed it; this package is that instrument, generalised.
"""

__version__ = "0.3.0"

from . import stats
from .core import (
    CallableSubject,
    HttpMarginSubject,
    analyse,
    load_battery,
    margin_from_raw,
    run_chirp,
)
from .data import list_package_data, load_class_sheet, load_e1_battery, load_fixture

__all__ = [
    "CallableSubject",
    "HttpMarginSubject",
    "__version__",
    "analyse",
    "list_package_data",
    "load_battery",
    "load_class_sheet",
    "load_e1_battery",
    "load_fixture",
    "margin_from_raw",
    "run_chirp",
    "stats",
]
