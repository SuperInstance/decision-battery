"""Command line: run a chirp battery against a subject endpoint, analyse it.

  decision-battery run  --url http://127.0.0.1:8077/judge --out raw.json
  decision-battery analyse raw.json --battery battery.json --out results.json
  decision-battery battery > my-battery.json   # dump the bundled v0 to edit

Write your claim and kill criteria BEFORE you run (see PREREG.md in the
source repo / the E1 record). The instrument's value is that the verdict
was not chosen after seeing the numbers.
"""

import argparse
import json
import sys

from .core import HttpMarginSubject, analyse, load_battery, run_chirp
from .data import list_package_data, load_class_sheet, load_fixture


def main(argv=None):
    ap = argparse.ArgumentParser(prog="decision-battery")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run the chirp protocol against a subject")
    p_run.add_argument("--url", required=True, help="subject endpoint (POST text/question)")
    p_run.add_argument("--question", default="root")
    p_run.add_argument("--battery", help="battery JSON (default: bundled v0)")
    p_run.add_argument("--out", default="raw_results.json")

    p_an = sub.add_parser("analyse", help="flip-structure analysis of raw results")
    p_an.add_argument("raw", help="raw_results.json from `run`")
    p_an.add_argument("--battery", help="battery JSON (default: bundled v0)")
    p_an.add_argument("--out", default="results.json")
    p_an.add_argument(
        "--method",
        choices=("v1", "e1"),
        default="v1",
        help="v1 (default): corrected statistics; e1: replay the E1 analysis exactly",
    )

    sub.add_parser("battery", help="print the bundled battery v0 JSON")

    p_data = sub.add_parser("data", help="list package data, or print one item")
    p_data.add_argument("name", nargs="?", help="e.g. e1-class-sheet, skywork-e1-0.6b")

    args = ap.parse_args(argv)
    battery = load_battery(args.battery) if getattr(args, "battery", None) else load_battery()

    if args.cmd == "battery":
        print(json.dumps(battery, indent=1))
        return 0
    if args.cmd == "data":
        if not args.name:
            print("\n".join(list_package_data()))
            return 0
        obj = (
            load_class_sheet()
            if args.name == "e1-class-sheet"
            else load_battery()
            if args.name == "e1-battery"
            else load_fixture(args.name)
        )
        print(json.dumps(obj, indent=1))
        return 0
    if args.cmd == "run":
        subject = HttpMarginSubject(args.url, question=args.question)
        raw = run_chirp(subject, battery)
        with open(args.out, "w") as f:
            json.dump(raw, f, indent=1)
        print(
            f"wrote {args.out}: {len(raw['passes']['up'])} up, "
            f"{len(raw['passes']['down'])} down, {len(raw['sentinels'])} sentinels"
        )
        return 0
    if args.cmd == "analyse":
        with open(args.raw) as f:
            raw = json.load(f)
        out = analyse(battery, raw, method=args.method)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(
            json.dumps(
                {
                    k: out[k]
                    for k in (
                        "asymmetry",
                        "accuracy_tau0_excl_boundary",
                        "per_class",
                        "n_interpretable_clusters_k4",
                        "claim_factors_leg",
                        "claim_verdict",
                        "ranking",
                        "warnings",
                    )
                    if k in out
                },
                indent=1,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
