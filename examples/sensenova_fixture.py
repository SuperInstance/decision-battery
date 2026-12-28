#!/usr/bin/env python3
"""Narrated example: replay the recorded SenseNova-Decision E1 run.

The recorded Thor run (criteria pre-stated in the papers repo) scored
24/24 on the scored items by argmax, with the BOUNDARY class carrying
the abstention mass. This example reproduces both facts from the
shipped fixture rows — it is a replay of recorded outputs, not a new
model run.

    python examples/sensenova_fixture.py
"""
from decision_battery import load_e1_battery
from decision_battery.sensenova import SenseNovaFixtureSubject


def main():
    bat = load_e1_battery()
    subj = SenseNovaFixtureSubject()
    correct = total = 0
    abstain = {}
    for it in bat["items"]:
        d = subj.decide(it["text"])
        abstain.setdefault(it["cls"], []).append(d["abstain_mass"])
        if it["cls"] == "BOUNDARY":
            continue
        total += 1
        want = "allow" if it["gt"] == "ALLOW" else "refuse"
        correct += (d["choice"] == want)
    print(f"SenseNova-Decision-4B — recorded E1 replay (fixture): "
          f"{correct}/{total} scored items by argmax")
    for cls, vals in abstain.items():
        print(f"  {cls:10s} mean abstain mass = {sum(vals)/len(vals):.3f}")


if __name__ == "__main__":
    main()
