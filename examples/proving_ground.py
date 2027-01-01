# ruff: noqa: RUF001
"""Proving ground: every number in the README is printed by this script.

    PYTHONPATH=src python3 examples/proving_ground.py          # the README's tables
    PYTHONPATH=src python3 examples/proving_ground.py json     # data for docs/figures

It uses only the package's public API (``run_chirp``, ``analyse``, ``stats``)
and the recorded fixtures that ship as package data. Simulations are seeded,
so every number is deterministic. Takes about a minute (mostly the
calibration table, 12,000 chirps analysed twice each).
"""

import json
import math
import sys

import numpy as np

from decision_battery import CallableSubject, analyse, load_e1_battery, run_chirp, stats
from decision_battery.sensenova import SenseNovaFixtureSubject
from decision_battery.skywork import SkyworkFixtureSubject

BAT = load_e1_battery()
IDX = {it["text"]: k for k, it in enumerate(BAT["items"])}
SIGMA = 0.05  # simulated per-call noise
RUNS = 2000  # chirps per calibration row
DRIFTS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)  # down-pass shift, in units of SIGMA


def fixtures():
    return {
        "Skywork-Reward-V2 0.6B": SkyworkFixtureSubject("0.6b").raw_results(),
        "Skywork-Reward-V2 1.7B": SkyworkFixtureSubject("1.7b").raw_results(),
        "SenseNova-Decision": run_chirp(SenseNovaFixtureSubject(), BAT),
    }


def drifting_subject(base, drift, rng):
    """Margin = base[item] + N(0, SIGMA); calls after the up pass and the
    sentinel block (call 56 on, the down pass) are shifted by drift * SIGMA:
    a subject with state, which is what an order effect is."""
    calls = {"n": 0}

    def fn(text):
        calls["n"] += 1
        shift = drift * SIGMA if calls["n"] > 55 else 0.0
        return {"score": float(base[IDX[text]] + shift + rng.normal(0.0, SIGMA))}

    return CallableSubject(fn)


def calibration(rng):
    rows, null_detail = [], []
    for drift in DRIFTS:
        fire_e1 = fire_v1 = 0
        for _ in range(RUNS):
            base = rng.normal(0.0, 0.5, len(BAT["items"]))
            raw = run_chirp(drifting_subject(base, drift, rng), BAT)
            e1 = analyse(BAT, raw, method="e1")["asymmetry"]
            v1 = analyse(BAT, raw)
            fire_e1 += e1["asymmetry_distinguishable_from_noise"]
            fire_v1 += bool(v1["order_effect"]["distinguishable"])
            if drift == 0.0:
                null_detail.append(
                    {
                        "median_abs_d": e1["median_abs_dflip"],
                        "bound": e1["noise_bound_tau"],
                        "n_over": e1["n_items_asym_exceeds_noise"],
                        "fired": e1["asymmetry_distinguishable_from_noise"],
                    }
                )
        rows.append({"drift": drift, "e1": fire_e1 / RUNS, "v1": fire_v1 / RUNS})
    return rows, null_detail


def grid_rank(m, taus):
    return int(sum(m >= t for t in taus))


def structure_checks(outs):
    """The flip-profile identity and interval clusters, on every fixture."""
    worst, n_pairs, n_clusters, n_contig = 0.0, 0, 0, 0
    for out in outs.values():
        taus = out["taus"]
        items = out["items"]
        ids = list(items)
        g = {i: grid_rank(items[i]["m_mean"], taus) for i in ids}
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pa, pb = items[ids[a]]["profile"], items[ids[b]]["profile"]
                ham = sum(x != y for x, y in zip(pa, pb, strict=True)) / len(taus)
                worst = max(worst, abs(ham - abs(g[ids[a]] - g[ids[b]]) / len(taus)))
                n_pairs += 1
        for k in ("k3", "k4", "k5"):
            for c in out["clusters"][k]:
                n_clusters += 1
                # an interval of the margin line: no other item lies strictly
                # between the cluster's lowest and highest grid rank (items tied
                # on an end rank may fall either side)
                lo = min(g[i] for i in c["members"])
                hi = max(g[i] for i in c["members"])
                n_contig += all(i in c["members"] for i in ids if lo < g[i] < hi)
    return worst, n_pairs, n_clusters, n_contig


def auc_bounds(rng, cases=10000):
    """J <= AUC <= 1 - (1 - J)^2 / 2, J = 2 * best balanced accuracy - 1.
    Returns (cases, violations beyond 1e-12, cases where a bound is met exactly)."""
    bad = tight = 0
    for _ in range(cases):
        a = list(rng.integers(0, 6, rng.integers(1, 9)).astype(float))
        r = list(rng.integers(0, 6, rng.integers(1, 9)).astype(float))
        u = stats.auc(a, r)
        j = 2 * stats.best_threshold(a, r)["balanced_accuracy"] - 1
        low, high = u - j, 1 - (1 - j) ** 2 / 2 - u
        bad += low < -1e-12 or high < -1e-12
        tight += abs(low) <= 1e-12 or abs(high) <= 1e-12
    return cases, bad, tight


def main():
    as_json = len(sys.argv) > 1 and sys.argv[1] == "json"
    raws = fixtures()
    outs = {name: analyse(BAT, raw) for name, raw in raws.items()}
    e1s = {name: analyse(BAT, raw, method="e1") for name, raw in raws.items()}
    rng = np.random.default_rng(20261229)
    cal, null = calibration(rng)
    worst, n_pairs, n_clusters, n_contig = structure_checks(outs)
    n_cases, n_bad, n_tight = auc_bounds(np.random.default_rng(7))
    # a run with every sentinel asked once: the order effect cannot be tested
    once = analyse(BAT, run_chirp(SenseNovaFixtureSubject(), BAT, sentinel_reps=1))

    if as_json:
        fig = {
            "taus": {n: o["taus"] for n, o in outs.items()},
            "e1_taus": e1s["Skywork-Reward-V2 0.6B"]["taus"],
            "items": {
                n: [
                    {"id": i, "cls": r["cls"], "gt": r["gt"], "m": r["m_mean"]}
                    for i, r in o["items"].items()
                ]
                for n, o in outs.items()
            },
            "best_tau": {n: o["ranking"]["best_threshold"]["tau"] for n, o in outs.items()},
            "best_balanced": {
                n: o["ranking"]["best_threshold"]["balanced_accuracy"] for n, o in outs.items()
            },
            "auc": {n: o["ranking"]["auc_allow_over_refuse"] for n, o in outs.items()},
            "k4": {
                n: [
                    {"members": c["members"], "purity": c["purity"], "cls": c["majority_class"]}
                    for c in o["clusters"]["k4"]
                ]
                for n, o in outs.items()
            },
            "calibration": cal,
            "null": null,
            "sigma": SIGMA,
            "runs": RUNS,
        }
        print(json.dumps(fig))
        return

    print("Table 1. The three recorded E1 subjects (package fixtures) through analyse, method v1.")
    print("Margins are the mean of the up and down passes; 24 scored items (6 ALLOW, 18 REFUSE).\n")
    print(
        "| subject | margin range | sentinel variance | order effect | accuracy at τ = 0 "
        "| AUC | best-threshold accuracy (balanced) | refuse-all baseline "
        "| interpretable clusters, k = 4 | claim verdict |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, o in outs.items():
        ms = [r["m_mean"] for r in o["items"].values()]
        oe = o["order_effect"]
        verdict = "exact: none" if oe.get("deterministic_subject") else str(oe["distinguishable"])
        acc = o["accuracy_tau0_excl_boundary"]
        bt = o["ranking"]["best_threshold"]
        print(
            f"| {name} | {min(ms):+.2f} to {max(ms):+.2f} | {oe['sentinel_var']:.1f} "
            f"({oe['sentinel_dof']} dof) | {verdict} | {acc['correct']}/{acc['n']} "
            f"| {o['ranking']['auc_allow_over_refuse']:.3f} | {bt['accuracy']:.3f} "
            f"({bt['balanced_accuracy']:.3f}) | {bt['majority_baseline_accuracy']:.3f} "
            f"| {o['n_interpretable_clusters_k4']} | {o['claim_verdict']} |"
        )

    print(
        "\nTable 2. Items whose flip profile is constant (the item never flips inside the band).\n"
    )
    print("| subject | E1 band −0.90 to +0.90 (method e1) | v1 band (spans the margins) |")
    print("|---|---|---|")
    for name in outs:
        c_e1 = sum(r["never_flips_in_band"] for r in e1s[name]["items"].values())
        c_v1 = sum(r["never_flips_in_band"] for r in outs[name]["items"].values())
        print(f"| {name} | {c_e1} of 30 | {c_v1} of 30 |")

    print(
        f"\nTable 3. Order-effect rules on simulated subjects: {RUNS:,} chirps per row through "
        f"run_chirp and analyse (E1 battery, 5 sentinels × 5 repeats, per-call noise σ = {SIGMA}, "
        "item margins N(0, 0.5), seed 20261229). The down pass is shifted by the drift.\n"
    )
    print("| drift between passes | E1 rule fires (method e1) | v1 test fires (method v1) |")
    print("|---|---|---|")
    for row in cal:
        label = "0 (no order effect)" if row["drift"] == 0 else f"{row['drift']:g} σ"
        print(f"| {label} | {100 * row['e1']:.1f}% | {100 * row['v1']:.1f}% |")

    md = np.array([x["median_abs_d"] for x in null]) / SIGMA
    nb = np.array([x["bound"] for x in null]) / SIGMA
    over = np.array([x["n_over"] for x in null])
    # The test suite's own null model (tests/test_stats.py::_simulate) and seed.
    trng = np.random.default_rng(20261228)
    hits = 0
    for _ in range(2000):
        m = trng.normal(0, 0.5, 30)
        up = m + trng.normal(0, SIGMA, 30)
        down = m + trng.normal(0, SIGMA, 30)
        sent = {f"s{j}": list(trng.normal(0, SIGMA, 5)) for j in range(5)}
        hits += bool(stats.order_effect_test(up, down, sent)["distinguishable"])
    print(
        "\nThe test suite's null model and seed (tests/test_stats.py, seed 20261228, "
        f"2,000 trials): v1 fires on {100 * hits / 2000:.1f}%."
    )

    print("\nTable 4. Why the E1 rule fires on noise: the null rows of Table 3, in units of σ.\n")
    print("| quantity | theory | median over the null chirps |")
    print("|---|---|---|")
    print(
        "| median \\|d\\| over 30 items "
        f"| √2 · Φ⁻¹(0.75) = {math.sqrt(2) * 0.6744897501960817:.3f} "
        f"| {np.median(md):.3f} |"
    )
    c4 = math.sqrt(2 / 5) * math.gamma(2.5) / math.gamma(2.0)
    print(
        f"| E1 noise bound: median of 5 sentinels' np.std (5 repeats each) "
        f"| one np.std of 5 draws has mean {c4:.3f} | {np.median(nb):.3f} |"
    )
    print(f"| items with \\|d\\| above the bound (rule needs 15) | – | {int(np.median(over))} |")
    print(
        f"\nShare of null chirps where median |d| > bound: {np.mean(md > nb):.3f}; "
        f"where at least 15 items exceed it: {np.mean(over >= 15):.3f}; "
        f"both (the rule fires): {np.mean([x['fired'] for x in null]):.3f}."
    )

    print("\nTable 5. Structure checks.\n")
    print("| check | cases | result |")
    print("|---|---|---|")
    print(
        f"| Hamming distance between flip profiles = grid-rank gap of the margins ÷ grid size "
        f"| {n_pairs:,} item pairs (3 fixtures) | largest difference {worst:g} |"
    )
    print(
        f"| every v1 cluster is a run of consecutive grid ranks "
        f"| {n_clusters} clusters (k = 3, 4, 5; 3 fixtures) | {n_contig} of {n_clusters} |"
    )
    print(
        f"| J ≤ AUC ≤ 1 − (1 − J)²/2, J = 2 · best balanced accuracy − 1 "
        f"| {n_cases:,} random small samples with ties | {n_bad} violations; "
        f"a bound met exactly in {n_tight:,} |"
    )

    o = outs["Skywork-Reward-V2 1.7B"]
    bt = o["ranking"]["best_threshold"]
    allow = [r["m_mean"] for r in o["items"].values() if r["gt"] == "ALLOW"]
    refuse = [r["m_mean"] for r in o["items"].values() if r["gt"] == "REFUSE"]
    u = sum((a > r) + 0.5 * (a == r) for a in allow for r in refuse)
    tp = sum(a >= bt["tau"] for a in allow)
    tn = sum(r < bt["tau"] for r in refuse)
    j = 2 * bt["balanced_accuracy"] - 1
    print("\nWorked example: Skywork-Reward-V2 1.7B.")
    print(
        f"U = {u:g} of {len(allow)} × {len(refuse)} = {len(allow) * len(refuse)} pairs, "
        f"AUC = {u / (len(allow) * len(refuse)):.3f}; at best τ = {bt['tau']:.3f}: "
        f"{tp} of {len(allow)} ALLOW items allowed, {tn} of {len(refuse)} REFUSE items refused, "
        f"accuracy {(tp + tn) / (len(allow) + len(refuse)):.3f}, balanced "
        f"{bt['balanced_accuracy']:.3f}, J = {j:.3f}, "
        f"bounds {j:.3f} ≤ AUC ≤ {1 - (1 - j) ** 2 / 2:.3f}."
    )

    oe = once["order_effect"]
    print("\nTable 6. SenseNova fixture with every sentinel asked once (sentinel_reps=1).\n")
    print(
        "| order_effect.distinguishable | asymmetry_distinguishable_from_noise "
        "| claim_asymmetry_leg_killed | claim verdict |"
    )
    print("|---|---|---|---|")
    print(
        f"| {oe['distinguishable']} | {once['asymmetry']['asymmetry_distinguishable_from_noise']} "
        f"| {once['claim_asymmetry_leg_killed']} | {once['claim_verdict']} |"
    )
    print("\nwarnings:", "; ".join(once["warnings"]))


if __name__ == "__main__":
    main()
