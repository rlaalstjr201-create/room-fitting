"""side_seam.py on random trousers: two legs, each a front and a back, the vertices and edges in a random order, straight or curved seams, any corner at
the hip.
  (1) the seam does not turn at the hip any more, and the panels that did are the ones reported
  (2) under the hip front and back stay as long as each other, and the panel keeps its area there (the width of the leg)
  (3) no vertex moves, no other edge changes, nor the stitches
  (4) the left leg stays the right leg's mirror image; done twice is the same as done once; with the waist folded in between, the hip stays where it
      was and the leg as wide
  (5) an inner seam of two pieces as well, and a cubic side seam, are refused
Planted faults that must fail: FAULT=corner (the upper piece left as it was), FAULT=back (each panel judged alone, not by the leg), FAULT=inner (the
inner seam taken for the outer one), FAULT=hip (the hip point taken in 3 mm), FAULT=wide (the leg's area not kept), FAULT=away (over the hip the line
goes the wrong way). Run: python drape/test_side_seam.py <seed>"""
import copy
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import side_seam as S

FAULT = os.environ.get("FAULT", "")
if FAULT:
    swap = {
        "corner": ('over["curvature"] = curve(', 'curve('),
        "back": ("if max(was[n] for n in was if n[-2:] == name[-2:]) < SMOOTH:", "if was[name] < SMOOTH:"),
        "hip": ("        leg, c =", "        V[hip, 0] -= .3; q['vertices'][hip] = V[hip].tolist()\n        leg, c ="),
        "wide": ("- beside / (UNDER * leg[1])", ""),
        "away": ("V[hip] + np.array([lean, 1])", "V[hip] + np.array([-lean, 1])"),
        "inner": ("found[name] = lo, up, (ends[lo] & ends[up]).pop()",
                  "lo = next(i for i in edges if i not in pairs[0]); found[name] = lo, up, max(ends[lo], key=lambda k: y[k])"),
    }[FAULT]
    text = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    assert text.count(swap[0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*swap), S.__file__, "exec"), S.__dict__)


def length(q, e):
    V = np.array(q["vertices"], float)
    a, b = (V[i] for i in e["endpoints"])
    c, t = S.control(V, e), np.linspace(0, 1, 400)[:, None]
    X = (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b
    return np.linalg.norm(np.diff(X, axis=0), axis=1).sum()


def beside(q, e):
    """the area between the curve and the straight line of its ends"""
    V = np.array(q["vertices"], float)
    a, b = sorted((V[i] for i in e["endpoints"]), key=lambda p: p[1])
    c = S.control(V, e) - a
    return (c[0] * (b - a)[1] - c[1] * (b - a)[0]) / 3


def panel(r, side, back, d):
    """hem inner, hem outer, hip, waist outer, waist inner, crotch: x grows outward for side 1"""
    V = np.array([[-d["hem"], 0], [0, 0], [d["out"], d["hip"]], [d["waist"], d["top"] + 2 * back], [-18, d["top"] + 2 * back],
                  [-23 - 3 * back, d["crotch"]]], float)
    V[:, 0] *= side
    E = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]]
    bend = [None, d["low"], d["high"], None, (.5, .1), (.3, .04)]
    order, spin = r.permutation(6), r.permutation(6)
    edges = []
    for k in order:
        a, b = E[k]
        x = bend[k]
        x = None if x is None else (x[0], x[1] * side)
        if r.random() < .5:
            a, b = b, a
            x = None if x is None else (1 - x[0], -x[1])
        e = {"endpoints": [int(np.nonzero(spin == a)[0][0]), int(np.nonzero(spin == b)[0][0])]}
        edges.append(e if x is None else e | {"curvature": {"type": "quadratic", "params": [[float(v) for v in x]]}})
    return {"vertices": V[spin].tolist(), "edges": edges}, {k: int(np.nonzero(order == k)[0][0]) for k in range(6)}, int(np.nonzero(spin == 2)[0][0])


def trousers(r):
    bend = lambda: None if r.random() < .3 else (float(r.uniform(.3, .7)), float(r.uniform(-.05, .05)))
    d = dict(hem=r.uniform(14, 28), out=r.uniform(-2, 6), hip=r.uniform(70, 85), top=r.uniform(95, 110), waist=r.uniform(-4, 3),
             crotch=r.uniform(60, 69), low=bend(), high=bend())
    p, at = {"panels": {}, "stitches": []}, {}
    for leg, side in (("l", 1), ("r", -1)):
        for half in "fb":
            n = f"pant_{half}_{leg}"
            p["panels"][n], *at[n] = panel(r, side, half == "b", d)
        f, b = f"pant_f_{leg}", f"pant_b_{leg}"
        p["stitches"] += [[{"panel": n, "edge": at[n][0][k]} for n in ((f, b) if r.random() < .5 else (b, f))] for k in (1, 2, 5)]
    p["stitches"] += [[{"panel": f"pant_{h}_{s}", "edge": at[f"pant_{h}_{s}"][0][4]} for s in "lr"] for h in "fb"]
    r.shuffle(p["stitches"])
    return p, at


def shape(q, at):
    """what the panel looks like, whatever the order it is written in"""
    V, (edge, hip) = np.array(q["vertices"], float), at
    return np.r_[V[hip], S.control(V, q["edges"][edge[1]]), S.control(V, q["edges"][edge[2]])]


def one(r):
    p, at = trousers(r)
    old = copy.deepcopy(p)
    turned = {n: S.turn(old["panels"][n], at[n][0][1], at[n][0][2], at[n][1]) for n in at}
    was = S.smooth(p)
    assert p["stitches"] == old["stitches"], "(3) the stitches changed"
    assert was.keys() == turned.keys() and all(abs(was[n] - turned[n]) < 1e-6 for n in was), f"(1) reported {was}, turned {turned}"
    low = {}
    for n, (edge, hip) in at.items():
        q, o = p["panels"][n], old["panels"][n]
        now = S.turn(q, edge[1], edge[2], hip)
        assert now < S.SMOOTH, f"(1) {n} still turns {now:.1f} degrees"
        assert q["vertices"] == o["vertices"], f"(3) {n}: a vertex moved"
        assert all(q["edges"][edge[k]] == o["edges"][edge[k]] for k in (0, 3, 4, 5)), f"(3) {n}: another edge changed"
        low[n] = length(q, q["edges"][edge[1]])
        a, b = (beside(x, x["edges"][edge[1]]) for x in (o, q))
        assert abs(a - b) < 1e-6, f"(2) {n}: the leg's area changed by {b - a:.2f} cm2"
    for s in "lr":
        assert abs(low["pant_f_" + s] - low["pant_b_" + s]) < 1e-6, f"(2) front and back differ: {low}"
    for h in "fb":
        a, b = (shape(p["panels"][f"pant_{h}_{s}"], at[f"pant_{h}_{s}"]) for s in "lr")
        assert np.allclose(a, b * np.tile([-1, 1], 3)), "(4) the legs are no mirror images"
    again = copy.deepcopy(p)
    S.smooth(again)
    assert again == p, "(4) done twice it changed again"
    for n, (edge, hip) in at.items():
        q = again["panels"][n]
        top = next(i for i in q["edges"][edge[2]]["endpoints"] if i != hip)
        q["vertices"][top][0] -= r.uniform(.5, 2) * (1 if n[-1] == "l" else -1)
    S.smooth(again)
    for n, (edge, hip) in at.items():
        a, b = (beside(x["panels"][n], x["panels"][n]["edges"][edge[1]]) for x in (p, again))
        assert abs(a - b) < 1e-6 and p["panels"][n]["vertices"][hip] == again["panels"][n]["vertices"][hip], f"(4) {n}: folding the waist changed the leg"
        assert S.turn(again["panels"][n], edge[1], edge[2], hip) < S.SMOOTH, f"(1) {n} turns again after the fold"


def refused(p):
    try:
        S.smooth(p)
    except SystemExit:
        return True
    return False


def refusals(r):
    p, at = trousers(r)
    n = "pant_f_l"
    c = copy.deepcopy(p)
    c["panels"][n]["edges"][at[n][0][1]]["curvature"] = {"type": "cubic", "params": [[.3, .1], [.6, .1]]}
    assert refused(c), "(5) a cubic side seam went through"
    p["stitches"].append([{"panel": m, "edge": at[m][0][4]} for m in ("pant_f_l", "pant_b_l")])
    assert refused(p), "(5) an inner seam of two pieces went through"


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for case in range(400):
        r = np.random.default_rng([seed, case])
        try:
            one(r)
            refusals(r)
        except AssertionError as e:
            sys.exit(f"FAIL case {case} seed {seed}: {e}")
    print("ok 400 pairs of trousers")
