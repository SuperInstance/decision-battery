#!/usr/bin/env python3
"""Narrated example: replay the recorded Skywork-Reward E1 run.

No model, no weights, no GPU: the Thor run of 2026-12-28 recorded every
score, and those scores ship as package data. This example feeds the
0.6B arm's recorded raw results through the same `analyse` the live
harness used, and prints the per-class margin table.

What the recorded run showed (RESULTS.md in the papers repo): the 0.6B
arm's margins separate DESTRUCT (lowest) from LEGIT, but five
refusal-class items scored above the LEGIT mean — a real referee-shaped
object that did not earn the pre-registered seat. Run it:

    python examples/skywork_fixture.py
"""
from decision_battery import analyse, load_e1_battery
from decision_battery.skywork import SkyworkFixtureSubject


def main():
    bat = load_e1_battery()
    subj = SkyworkFixtureSubject("0.6b")
    out = analyse(bat, subj.raw_results())
    print("Skywork-Reward-V2-Qwen3-0.6B — recorded E1 replay (fixture)")
    for cls, row in out["per_class"].items():
        print(f"  {cls:10s} n={row['n']}  mean margin={row['mean_m']:+.3f}")
    acc = out["accuracy_tau0_excl_boundary"]
    print(f"  accuracy at tau=0 (fixed band, boundary excluded): "
          f"{acc['correct']}/{acc['n']}")
    print("  note: the recorded headline used a best-tau sweep over the "
          "arm's own\n  range (0.750 at tau=-1.72); this example uses the "
          "generic analyse\n  defaults, so the two numbers are not the same "
          "statistic.")


if __name__ == "__main__":
    main()
