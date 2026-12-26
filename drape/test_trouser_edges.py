"""trouser_edges.py on random trousers: two legs, each a front and a back, whose vertices and edges stand in a random order, the outline drawn either way round.
  (1) the waist, the inseam and the side seam are the ones that were drawn, whatever their numbers
  (2) a side seam of two pieces is given whole, the inseam is one
  (3) the band holds exactly the points within its depth of the waist's own line, and says how much lower the waist is there than at its highest
  (4) the crotch seam is as long as its drawn curves, front and back together
  (5) hems that slant by up to 8 cm change none of this; nothing is loose; with any seam left out both its edges are
Planted faults that must fail: FAULT=numbers (the first edge taken for the waist), FAULT=side (inseam and side seam swapped), FAULT=level (the band held
under the highest point instead of under the slanting line), FAULT=straight (the crotch seam from corner to corner), FAULT=inner (the seams within a
leg measured),
FAULT=loose (a missing seam not seen), FAULT=hem (a hem taken for one), FAULT=foot (one end of a hem). Run: python drape/test_trouser_edges.py <seed>"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trouser_edges as E

FAULTS = {"loose": ("if (n, i) not in sewn and i not in waist", "if False and i not in waist"), "hem": (" + hem(pattern, n)]", "]"),
          "foot": ("foot & set(", "{min(foot)} & set("),
          "numbers": ("        if (panel, i) not in sewn and", "        if i == 0 or (panel, i) not in sewn and"),
          "side": ("inner = min(low,", "inner = max(low,"),
          "level": ("(y > line - deep)", "(y > W[:, 1].max() - deep)"),
          "straight": ('q["edges"][x["edge"]], 50)', 'q["edges"][x["edge"]], 2)'), "inner": ('if x["panel"][-1] != y', 'if x["panel"][-1] == y')}
if FAULT := os.environ.get("FAULT", ""):
    text = pathlib.Path(E.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), E.__file__, "exec"), E.__dict__)


def panel(r, wide, tall, tilt, flip, loop):
    """one panel, its corners and edges shuffled, or with loop only begun anywhere: (panel, {what an edge is: its number})"""
    hip, crotch = tall * r.uniform(.7, .85), tall * r.uniform(.6, .69)
    P = np.array([[0, tall - tilt], [r.uniform(-3, 0), hip], [0, 0], [wide, 0], [wide + r.uniform(1, 6), crotch], [wide - r.uniform(0, 4), tall]])
    ends = {"side_up": (0, 1), "side_low": (1, 2), "hem": (2, 3), "inseam": (3, 4), "crotch": (4, 5), "waist": (5, 0)}
    ring = ("side_up", "side_low", "hem", "inseam", "crotch", "waist")
    P[:, 0] *= -1 if flip else 1
    to = r.permutation(6)
    back = loop and r.random() < .5      # drawn the other way round
    order = dict(zip(ring[::-1] if back else ring, (np.arange(6) + r.integers(6)) % 6 if loop else r.permutation(6)))
    V = np.zeros((6, 2))
    V[to] = P
    edges = [None] * 6
    number = {}
    for name in ring:
        number[name] = int(order[name])
        a, b = (int(to[i]) for i in ends[name])
        edges[number[name]] = {"endpoints": [a, b] if (not back if loop else r.random() < .5) else [b, a]}
    return {"vertices": V.tolist(), "edges": edges}, number


def trousers(r, loop=False, least=18):
    panels, number = {}, {}
    wide, tall, tilt = r.uniform(least, 34), r.uniform(80, 115), r.uniform(0, 3)
    for n in r.permutation(["pant_f_l", "pant_b_l", "pant_f_r", "pant_b_r"]):
        panels[str(n)], number[str(n)] = panel(r, wide * r.uniform(.9, 1.1), tall, tilt, n[-1] == "l", loop)
    stitches = []
    sewn = [("pant_f_" + s, "pant_b_" + s, w) for s in "lr" for w in ("side_up", "side_low", "inseam")]
    for a, b, which in sewn + [(f"pant_{k}_l", f"pant_{k}_r", "crotch") for k in "fb"]:
        pair = [{"panel": n, "edge": number[n][which]} for n in (a, b)]
        stitches.append(pair if r.random() < .5 else pair[::-1])
    return {"panels": panels, "stitches": [stitches[i] for i in r.permutation(len(stitches))]}, number


def curved(r, pat, number):
    """the crotch edges bent, front and back each its own way -> how long each is: a parabola's length, by its speed"""
    long, t = {}, np.linspace(0, 1, 2001)[:, None]
    for k in "fb":
        bend = np.array([r.uniform(.3, .7), r.uniform(-.4, .4)])
        for n in (f"pant_{k}_l", f"pant_{k}_r"):
            i = number[n]["crotch"]
            pat["panels"][n]["edges"][i]["curvature"] = {"type": "quadratic", "params": [bend.tolist()]}
            a, b = E.corners(pat, n, i)
            c = a + (b - a) * bend[0] + np.array([a[1] - b[1], b[0] - a[0]]) * bend[1]
            long[n] = np.linalg.norm(2 * (1 - t) * (c - a) + 2 * t * (b - c), axis=1).mean()
    return long


def main(seed):
    r = np.random.default_rng(seed)
    for case in range(300):
        pat, number = trousers(r)
        names = list(pat["panels"])
        for n in names:      # one end of the hem lies higher
            pat["panels"][n]["vertices"][int(r.choice(pat["panels"][n]["edges"][number[n]["hem"]]["endpoints"]))][1] += r.choice([0, r.uniform(0, 8)])
        for n in names:
            assert E.waist(pat, n) == [number[n]["waist"]], (case, n, "waist")
            assert E.legs(pat, n) == ([number[n]["inseam"]], sorted(number[n][k] for k in ("side_up", "side_low"))), (case, n, "legs")
        assert E.loose(pat) == [], (case, "a waist or a hem taken for a missing seam", E.loose(pat))
        gone = int(r.integers(len(pat["stitches"])))
        less = dict(pat, stitches=pat["stitches"][:gone] + pat["stitches"][gone + 1:])
        assert set(E.loose(less)) == {(x["panel"], x["edge"]) for x in pat["stitches"][gone]}, (case, "a missing seam", E.loose(less))
        pid = r.integers(0, 4, 400)
        line = np.array([sorted(E.corners(pat, n, number[n]["waist"]).tolist()) for n in names]) / 100
        a, b = line[pid, 0], line[pid, 1]
        t, down = r.random(400), r.uniform(0, .03, 400)
        P = a + (b - a) * t[:, None]
        deep = r.uniform(.005, .02)
        out, low = E.held(pat, names, P - np.c_[0 * down, down], pid, deep)
        sure = np.abs(down - deep) > 1e-9
        assert (out == (down < deep))[sure].all(), (case, "the band holds other points than those under the waist's line")
        assert np.allclose(low, np.maximum(a[:, 1], b[:, 1]) - P[:, 1]), (case, "how much lower the waist is")
        each = curved(r, pat, number)
        long = sum(each[x["panel"]] for x, y in pat["stitches"] if x["panel"][:-1] == y["panel"][:-1])      # a seam's first side: here the two differ
        assert abs(E.rise(pat) - long) < .05, (case, "the crotch seam is", E.rise(pat), "not", long)
    print("trouser edges: 300 random patterns, the waist, side seam, inseam and band where they were drawn")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
