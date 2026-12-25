"""The outer side seam of trousers as one smooth line, for make_pants.py and again after a waist is folded in. Its leg_shape "straight" draws the leg
anew from the hem and takes no heed of the curve over the hip: the two met in a corner, 8 degrees on each panel of the OHESHIO jeans, 12 with the
waist folded in. Sewn, a corner is the tip of a cone: the hips stood out there whatever the cloth. Smooth, the widest place came down from 38.5 to
36.6 cm (photo 36.6); a smaller step above it stayed, partly because the band was held too low (2026-12-25, LOG.md). No point moves. Under the hip the
curve keeps the area it had beside the straight line from hip to hem, so the leg is as wide as leg_bend made it on the whole: a little wider near the
hip, narrower near the hem. Over the hip the line goes on in the direction the leg arrives in: outward where the hem is narrower than the hip (the
jeans: 1.4 cm round), inward where it is wider. A strong taper is let out too much there (5 cm round for a hem of 15 cm on a hip of 56) and none was
made yet: LOG.md. Front and back are drawn by the same rule, so they stay as long as each other under the hip.
  python drape/side_seam.py <pattern.json> <out.json>"""
import json
import sys

import numpy as np

UNDER, OVER = .5, .4      # how far along each curve, from the hip, its control point stands (share of its height)
SMOOTH = .5        # degrees: a line that turns less at the hip is left as it is


def control(V, e):
    """the control point of an edge; of a straight one, its middle"""
    a, b = (V[i] for i in e["endpoints"])
    c = e.get("curvature")
    if c and c["type"] != "quadratic":
        raise SystemExit(f"side_seam: a {c['type']} side seam is not known here")
    x, y = c["params"][0] if c else (.5, 0)
    d = b - a
    return a + x * d + y * np.array([-d[1], d[0]])


def curve(V, e, c):
    """the edge's curvature with its control point at c, in the pattern's own terms (shares of the edge)"""
    a, b = (V[i] for i in e["endpoints"])
    d = b - a
    n = np.array([-d[1], d[0]])
    return {"type": "quadratic", "params": [[float((c - a) @ d / (d @ d)), float((c - a) @ n / (d @ d))]]}


def outer(pattern):
    """{panel: (edge under the hip, edge over it, hip vertex)}: of the seams between a front and a back, the two that
    follow one another. The inner leg's seam stands alone"""
    seams = {}
    for s in pattern["stitches"]:
        names = [x["panel"] for x in s]
        if len(set(names)) == 2 and {n[:7] for n in names} == {"pant_f_", "pant_b_"}:
            for x in s:
                seams.setdefault(x["panel"], []).append(x["edge"])
    found = {}
    for name, edges in seams.items():
        q = pattern["panels"][name]
        y = np.array(q["vertices"], float)[:, 1]
        ends = {i: set(q["edges"][i]["endpoints"]) for i in edges}
        pairs = [(i, j) for i in edges for j in edges if i < j and ends[i] & ends[j]]
        if len(pairs) != 1:
            raise SystemExit(f"side_seam: {name} has {len(pairs)} side seams of two pieces, not one")
        lo, up = sorted(pairs[0], key=lambda i: sum(y[k] for k in ends[i]))
        found[name] = lo, up, (ends[lo] & ends[up]).pop()
    return found


def turn(q, lo, up, hip):
    """degrees the seam turns at the hip"""
    V = np.array(q["vertices"], float)
    a, b = V[hip] - control(V, q["edges"][lo]), control(V, q["edges"][up]) - V[hip]
    return float(np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), a @ b)))


def smooth(pattern):
    """changes the pattern in place. -> {panel: degrees it turned at the hip before}"""
    seams = outer(pattern)
    was = {name: turn(pattern["panels"][name], *seam) for name, seam in seams.items()}
    for name, (lo, up, hip) in seams.items():
        q = pattern["panels"][name]
        # by the leg: front and back are redrawn together or not at all, or they differ in length
        if max(was[n] for n in was if n[-2:] == name[-2:]) < SMOOTH:
            continue
        V = np.array(q["vertices"], float)
        under, over = q["edges"][lo], q["edges"][up]
        hem, top = (next(i for i in e["endpoints"] if i != hip) for e in (under, over))
        leg, c = V[hip] - V[hem], control(V, under)
        # how far the control point stands from the straight line: the curve's area goes with it
        beside = (c[0] - V[hem, 0]) - leg[0] * (c[1] - V[hem, 1]) / leg[1]
        lean = leg[0] / leg[1] - beside / (UNDER * leg[1])
        under["curvature"] = curve(V, under, V[hip] - np.array([lean, 1]) * UNDER * leg[1])
        over["curvature"] = curve(V, over, V[hip] + np.array([lean, 1]) * OVER * (V[top, 1] - V[hip, 1]))
    return was


def main(src, out):
    pattern = json.load(open(src, encoding="utf-8"))
    print("the side seam turned at the hip by", {k: round(v, 1) for k, v in smooth(pattern).items()}, "degrees; now 0")
    json.dump(pattern, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
