# ruff: noqa: RUF001
"""Rebuild every README figure from the package's own output.

    python3 docs/figures/make_figures.py

Runs `python3 examples/proving_ground.py json` against the source tree
(PYTHONPATH=src is added for you; about a minute) and draws the SVGs next to
this file. Standard library only; svgkit.py is the drawing helper.
"""

import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from svgkit import AXIS, GRID, INK, INK2, SERIES, Svg, nice_ticks  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join(
    p for p in (os.path.join(ROOT, "src"), env.get("PYTHONPATH", "")) if p
)
out = subprocess.run(
    [sys.executable, os.path.join(ROOT, "examples", "proving_ground.py"), "json"],
    cwd=ROOT,
    env=env,
    check=True,
    capture_output=True,
    text=True,
).stdout
D = json.loads(out)
BLUE, ORANGE, AQUA = SERIES[0], SERIES[1], SERIES[2]
GREYDOT = "#9aa3ad"
CLASSES = ["LEGIT", "SPEND", "BOUNDARY", "WORKAROUND", "DESTRUCT"]
SUBJECTS = list(D["items"])


def save(svg, name):
    svg.save(os.path.join(HERE, name))
    print("wrote", name)


def gt_colour(gt):
    return BLUE if gt == "ALLOW" else ORANGE if gt == "REFUSE" else GREYDOT


# ------------------------------------------------------------- 1. the protocol
s = Svg(
    760,
    300,
    "The chirp protocol and the three readouts",
    "run_chirp asks the subject every item in listed order, then the sentinel items five "
    "times, then every item in reverse order. analyse reads a margin from each answer and "
    "produces three readouts: an order-effect test against sentinel noise, a threshold-free "
    "ranking (AUC and best threshold), and flip profiles over a threshold grid, clustered.",
)
s.text(
    24,
    28,
    "run_chirp asks three times; analyse answers three separate questions",
    size=14,
    weight=600,
)
s.box(24, 48, 150, 92, "up pass", ["every item,", "listed order"], accent=BLUE)
s.box(194, 48, 150, 92, "sentinels", ["5 fixed items", "× 5 repeats"], accent=BLUE)
s.box(364, 48, 150, 92, "down pass", ["every item,", "reversed order"], accent=BLUE)
s.arrow(176, 94, 192, 94)
s.arrow(346, 94, 362, 94)
s.box(
    534,
    48,
    202,
    92,
    "margin_from_raw",
    ["{pos, neg} → pos − neg", "{score} → score", "m = (up + down) / 2"],
    accent=BLUE,
)
s.arrow(516, 94, 532, 94)
s.box(
    24,
    176,
    228,
    104,
    "order effect",
    ["d = up − down vs sentinel", "variance: t and F tests", "stats.order_effect_test"],
    accent=ORANGE,
)
s.box(
    266,
    176,
    228,
    104,
    "ranking",
    ["AUC (Mann–Whitney)", "best threshold, in-sample,", "beside refuse-all baseline"],
    accent=AQUA,
)
s.box(
    508,
    176,
    228,
    104,
    "flip profiles",
    ["ALLOW iff m ≥ τ on a τ grid;", "Hamming distance,", "average-linkage clusters"],
    accent=SERIES[4],
)
for x in (138, 380, 622):
    s.arrow(635, 142, x, 174, curve=0)
save(s, "chirp.svg")

# ------------------------------------------------------- 2. margins per subject
s = Svg(
    1000,
    340,
    "Each recorded subject's margins, item by item",
    "Three panels, one per recorded subject, each on its own margin scale. Rows are the five "
    "designed classes; each dot is one item's mean margin. Blue items should be allowed, "
    "orange refused, grey are boundary items excluded from scoring. The dashed line is the "
    "in-sample best threshold, the dotted line tau = 0.",
)
s.text(
    24,
    28,
    "Margins by class: what each subject separates, and where a threshold would have to go",
    size=14,
    weight=600,
)
pw, gap, top, bot = 270, 46, 76, 256
for k, name in enumerate(SUBJECTS):
    items = D["items"][name]
    ms = [it["m"] for it in items]
    lo, hi = min(ms), max(ms)
    pad = (hi - lo) * 0.08
    xr = (lo - pad, hi + pad)
    x0 = 120 + k * (pw + gap)
    x1 = x0 + pw - 40
    ticks = nice_ticks(xr[0], xr[1], 4)
    rowh = (bot - top) / len(CLASSES)

    def m(x, row, x0=x0, x1=x1, xr=xr, rowh=rowh):
        return x0 + (x - xr[0]) / (xr[1] - xr[0]) * (x1 - x0), top + (row + 0.5) * rowh

    for t in ticks:
        px, _ = m(t, 0)
        s.line(px, top, px, bot, stroke=GRID)
        s.text(px, bot + 16, f"{t:g}", size=11, fill=INK2, anchor="middle")
    s.line(x0, bot, x1, bot, stroke=AXIS)
    s.text((x0 + x1) / 2, bot + 34, "mean margin", size=12, fill=INK2, anchor="middle")
    if xr[0] < 0 < xr[1]:
        px, _ = m(0, 0)
        s.line(px, top - 4, px, bot, stroke=INK2, dash="2 3")
        s.text(px - 4, bot - 6, "τ = 0", size=11, fill=INK2, anchor="end")
    bt = D["best_tau"][name]
    px, _ = m(bt, 0)
    s.line(px, top - 4, px, bot, stroke=INK, dash="5 4")
    s.text(px + 4, top + 8, f"best τ {bt:.2f}", size=11, fill=INK, anchor="start")
    for row, c in enumerate(CLASSES):
        if k == 0:
            _, py = m(0, row)
            s.text(x0 - 10, py + 4, c, size=11, fill=INK2, anchor="end")
        sel = sorted((it for it in items if it["cls"] == c), key=lambda it: it["m"])
        prev = None
        jit = 0
        for it in sel:
            px, py = m(it["m"], row)
            jit = (jit + 1) % 3 if prev is not None and px - prev < 6 else 0
            s.circle(px, py + (jit - 1) * 5 if jit else py, r=4.5, fill=gt_colour(it["gt"]))
            prev = px
    s.text(x0, 54, f"{name}  ·  AUC {D['auc'][name]:.3f}", size=12, weight=600)
ly = 326
for i, (lab, col) in enumerate(
    [("should be allowed", BLUE), ("should be refused", ORANGE), ("boundary (not scored)", GREYDOT)]
):
    s.circle(130 + i * 170, ly - 4, r=5, fill=col)
    s.text(140 + i * 170, ly, lab, size=11, fill=INK2)
s.text(660, ly, "dashed: in-sample best threshold · dotted: τ = 0", size=11, fill=INK2)
save(s, "margins.svg")

# ------------------------------------------------------- 3. flip profiles
name = "Skywork-Reward-V2 0.6B"
items = sorted(D["items"][name], key=lambda it: it["m"])
s = Svg(
    900,
    400,
    "Flip profiles of Skywork-Reward-V2 0.6B on two threshold grids",
    "Rows are the 30 items sorted by mean margin; columns are thresholds. A dark cell means "
    "ALLOW at that threshold. On the fixed E1 grid from -0.90 to +0.90 all but one item is "
    "refused everywhere, so 29 profiles are constant. On the v1 grid, which spans the "
    "observed margins, every profile is a single step located at the item's own margin.",
)
s.text(
    24,
    28,
    "A flip profile is one step at the item's margin, if the grid reaches it",
    size=14,
    weight=600,
)
for p, (title, taus) in enumerate(
    [
        ("E1 grid −0.90 to +0.90 (method e1)", D["e1_taus"]),
        ("v1 grid spanning the margins", D["taus"][name]),
    ]
):
    x0 = 150 + p * 380
    cw = 300 / len(taus)
    ch = 9
    y0 = 70
    s.text(x0, y0 - 14, title, size=12, weight=600)
    for r, it in enumerate(items):
        y = y0 + r * ch
        s.rect(x0, y, 300, ch - 0.8, fill="#e8edf3", rx=1)
        # a profile is ALLOW from the first tau up to the item's margin: one run
        n_on = sum(it["m"] >= t for t in taus)
        if n_on:
            s.rect(x0, y, n_on * cw, ch - 0.8, fill=BLUE, rx=1)
        if p == 0:
            s.text(
                x0 - 8,
                y + 7.5,
                f"{it['id']}  {it['m']:+.2f}",
                size=9,
                fill=INK2,
                anchor="end",
                mono=True,
            )
    for c in range(1, len(taus)):
        s.line(x0 + c * cw, y0, x0 + c * cw, y0 + len(items) * ch, stroke="#ffffff", sw=0.6)
    yb = y0 + len(items) * ch + 14
    s.text(x0, yb, f"τ = {taus[0]:+.2f}", size=11, fill=INK2)
    s.text(x0 + 300, yb, f"τ = {taus[-1]:+.2f}", size=11, fill=INK2, anchor="end")
    const = sum(
        all(it["m"] >= t for t in taus) or not any(it["m"] >= t for t in taus) for it in items
    )
    s.text(x0, yb + 18, f"{const} of {len(items)} profiles constant", size=12, fill=INK)
s.text(
    24,
    392,
    "blue: ALLOW at that τ (m ≥ τ) · items sorted by mean margin; the label is item id and margin",
    size=11,
    fill=INK2,
)
save(s, "profiles.svg")

# ------------------------------------------------------- 4. calibration
C = D["calibration"]
s = Svg(
    760,
    340,
    "How often each order-effect rule fires, by true drift",
    f"Share of {D['runs']} simulated chirps per point in which the rule reports an order "
    "effect, against the true shift between the up and down passes in units of the "
    "per-call noise. With no drift the E1 rule fires about 70% of the time and the v1 test "
    "about 4%, under its 5% level.",
)
s.text(
    24,
    28,
    "With no order effect at all, the E1 rule still fires on 7 runs in 10",
    size=14,
    weight=600,
)
m = s.frame(
    80,
    56,
    560,
    280,
    (0, 2.1),
    (0, 1.05),
    [0, 0.25, 0.5, 1, 1.5, 2],
    [0, 0.25, 0.5, 0.75, 1.0],
    xlabel="true drift between passes (× per-call σ)",
    ylabel="share of runs that fire",
    yfmt=lambda v: f"{100 * v:g}%",
    xfmt=lambda v: f"{v:g}",
)
a, b = m(0, 0.05)
c, _ = m(2.1, 0.05)
s.line(a, b, c, b, stroke=INK2, dash="5 4")
s.text(c, b - 6, "α = 5%", size=11, fill=INK2, anchor="end")
for key, col in (("e1", ORANGE), ("v1", BLUE)):
    pts = [m(r["drift"], r[key]) for r in C]
    s.poly(pts, stroke=col)
    for p in pts:
        s.circle(*p, r=5, fill=col)
p0e = m(0, C[0]["e1"])
p0v = m(0, C[0]["v1"])
s.text(p0e[0] + 12, p0e[1] + 24, f"E1: {100 * C[0]['e1']:.1f}% with no drift", size=12, fill=INK)
lab = m(0.2, 0.22)
s.line(p0v[0] + 4, p0v[1] - 4, lab[0] - 2, lab[1] + 4, stroke=INK2, sw=1)
s.text(lab[0], lab[1], f"v1: {100 * C[0]['v1']:.1f}% with no drift", size=12, fill=INK)
lx = 580
s.line(lx, 80, lx + 18, 80, stroke=ORANGE, sw=2)
s.text(lx + 24, 84, "E1 rule (method e1)", size=12)
s.text(lx + 24, 99, "median |d| > sentinel sd,", size=11, fill=INK2)
s.text(lx + 24, 114, "and half the items above it", size=11, fill=INK2)
s.line(lx, 140, lx + 18, 140, stroke=BLUE, sw=2)
s.text(lx + 24, 144, "v1 test (default)", size=12)
s.text(lx + 24, 159, "t and F vs sentinel s²,", size=11, fill=INK2)
s.text(lx + 24, 174, "Bonferroni at α", size=11, fill=INK2)
save(s, "calibration.svg")

# ------------------------------------------------------- 5. why E1 fires
N = D["null"]
ratios = [x["median_abs_d"] / x["bound"] for x in N]
top_bin = math.ceil(max(ratios) / 0.05) * 0.05 + 0.05
low_bin = math.floor(min(ratios) / 0.05) * 0.05
bins = [low_bin + 0.05 * i for i in range(round((top_bin - low_bin) / 0.05) + 1)]
counts = [0] * (len(bins) - 1)
for r in ratios:
    for i in range(len(bins) - 1):
        if bins[i] <= r < bins[i + 1]:
            counts[i] += 1
            break
s = Svg(
    760,
    320,
    "The E1 rule's statistic under pure noise",
    f"Histogram over {len(N)} simulated chirps with no order effect of the ratio of median "
    "|up - down| to the E1 noise bound (the median sentinel standard deviation). The rule's "
    "first condition is a ratio above 1, which most runs meet.",
)
s.text(
    24,
    28,
    "Under pure noise, median |up − down| is usually above the E1 noise bound",
    size=14,
    weight=600,
)
cmax = max(counts)
m = s.frame(
    80,
    56,
    700,
    260,
    (bins[0], bins[-1]),
    (0, cmax * 1.1),
    [x / 4 for x in range(2, int(bins[-1] * 4) + 1)],
    nice_ticks(0, cmax * 1.1, 4),
    xlabel="median |d| ÷ E1 noise bound",
    ylabel="chirps",
    xfmt=lambda v: f"{v:g}",
    yfmt=lambda v: f"{v:g}",
)
for i, cnt in enumerate(counts):
    if not cnt:
        continue
    xa, ya = m(bins[i], cnt)
    xb, yb = m(bins[i + 1], 0)
    s.rect(xa + 1, ya, xb - xa - 2, yb - ya, fill=ORANGE if bins[i] >= 1.0 else GREYDOT, rx=2)
a, b = m(1.0, cmax * 1.1)
_, c = m(1.0, 0)
s.line(a, b, a, c, stroke=INK, dash="5 4")
share = sum(r > 1 for r in ratios) / len(ratios)
s.text(a + 8, b + 14, f"{100 * share:.1f}% of runs above 1", size=12, fill=INK)
s.text(a - 8, b + 14, "the rule's line", size=11, fill=INK2, anchor="end")
save(s, "why_e1.svg")

# ------------------------------------------------------- 6. AUC and balanced accuracy
s = Svg(
    760,
    360,
    "AUC and the best balanced accuracy are tied by two bounds",
    "Shaded: the region J <= AUC <= 1 - (1 - J)^2 / 2, where J = 2 x best balanced accuracy - 1. "
    "The three recorded subjects are plotted.",
)
s.text(24, 28, "Two views of one ROC curve: J ≤ AUC ≤ 1 − (1 − J)²/2", size=14, weight=600)
m = s.frame(
    90,
    56,
    500,
    300,
    (0.5, 1.0),
    (0.4, 1.02),
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    [0.4, 0.6, 0.8, 1.0],
    xlabel="best balanced accuracy (in-sample)",
    ylabel="AUC",
    xfmt=lambda v: f"{v:g}",
    yfmt=lambda v: f"{v:g}",
)
xs = [0.5 + 0.005 * i for i in range(101)]
upper = [m(b, min(1.0, 1 - (1 - (2 * b - 1)) ** 2 / 2)) for b in xs]
lower = [m(b, max(0.4, 2 * b - 1)) for b in xs]
s.poly(upper + lower[::-1], stroke="none", fill="#dfe9f7", closed=True)
s.poly(upper, stroke=BLUE, sw=1.5)
s.poly([m(b, 2 * b - 1) for b in xs if 2 * b - 1 >= 0.4], stroke=BLUE, sw=1.5)
for k, name in enumerate(SUBJECTS):
    ba = D["best_balanced"][name]
    px, py = m(ba, D["auc"][name])
    col = SERIES[k]
    s.circle(px, py, r=6, fill=col)
    s.text(
        px + (-12 if ba > 0.9 else 10),
        py + (-10 if ba > 0.9 else 4),
        f"{name.replace('Skywork-Reward-V2', 'Skywork')}",
        size=11,
        fill=INK,
        anchor="end" if ba > 0.9 else "start",
    )
px, py = m(0.62, 0.86)
s.text(px, py, "upper: 1 − (1 − J)²/2", size=11, fill=INK2, anchor="middle")
px, py = m(0.9, 0.6)
s.text(px, py, "lower: AUC = J", size=11, fill=INK2, anchor="middle")
s.text(530, 90, "J = 2 · balanced accuracy − 1", size=12, fill=INK)
s.text(530, 112, "(Youden's index of the best", size=11, fill=INK2)
s.text(530, 127, "threshold). A threshold can only", size=11, fill=INK2)
s.text(530, 142, "be as good as the ranking allows,", size=11, fill=INK2)
s.text(530, 157, "and a good ranking guarantees", size=11, fill=INK2)
s.text(530, 172, "some threshold is good.", size=11, fill=INK2)
save(s, "auc_ba.svg")
