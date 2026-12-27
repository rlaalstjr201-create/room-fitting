"""A waist too large for its wearer, taken in behind, where a shop pins it and a belt gathers it, between make_pants.py and the sewing. Folded in at the
side seams, as it was before, the hip's outline was drawn in under the pockets and stood out below them: 32.8 cm wide at 82 cm up, 36.7 at 75. The
same 6 cm taken in behind left 34.8 to 35.7 between them (photo 34.8 and 36.1; jeans28 and jeans29, 2026-12-25, LOG.md).
Half goes into the middle seam, half into the darts, counted along the seam line. The back's waist then slants down to the side until the side seam
over the hip is as long behind as in front: they are sewn together, and GarmentCode draws the back's 2.5 cm longer. The middle of the back keeps its
height, and the middle seam stays one smooth line. For that the waist's line dips where it crosses a seam: on the jeans 8 degrees more than drafted
at the side and 8 at the middle; at the middle of a back without darts about 30, to be mended before such a one is taken in (LOG.md).
The side seams' curves are drawn again by side_seam.py, front and back; one that was smooth already changes by less than .1 cm.
  python drape/back_waist.py <pattern.json> <cm to take in, all round> <out.json>"""
import json
import sys

import numpy as np

import side_seam

SAME = .02      # cm: two sides of a seam as long as each other
EASE = .1      # cm: a back's side that much shorter is sewn to the front's all the same: a thread's width over the hip
DEEP = 35       # cm: a dart's tip lies within this of the waist (a front rise of 37 cm has darts 25 deep)
LEAST = 2       # cm: of the waist, left between two darts or a dart and a seam


def length(q, e):
    V = np.array(q["vertices"], float)
    a, b = (V[i] for i in e["endpoints"])
    c, t = side_seam.control(V, e), np.linspace(0, 1, 800)[:, None]
    X = (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b
    return float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())


def waist(q, side):
    """the corners of a back's waist from the side to the middle, and its darts as (corner, tip, corner)"""
    V = np.array(q["vertices"], float)
    at = max(q["edges"][side]["endpoints"], key=lambda k: V[k, 1])
    beside = {i: [] for i in range(len(V))}
    for e in q["edges"]:
        a, b = e["endpoints"]
        beside[a].append(b)
        beside[b].append(a)
    before, here = at, next(k for k in beside[at] if k not in q["edges"][side]["endpoints"])
    line, darts = [at, here], []
    while True:      # away from the side, until the middle seam goes down
        ahead = next(k for k in beside[here] if k != before)
        after = next(k for k in beside[ahead] if k != here)
        down, up = V[here, 1] - V[ahead, 1], V[after, 1] - V[ahead, 1]
        if .5 < down < DEEP and up > .5:
            darts.append((here, ahead, after))
            line.append(after)
            before, here = ahead, after
        elif down > 1:
            return line, darts
        else:
            line.append(ahead)
            before, here = here, ahead


def pieces(q, side):
    """the waist's pieces from the side to the middle, as vectors, the darts closed"""
    line, darts = waist(q, side)
    V = np.array(q["vertices"], float)
    shut = {(a, b) for a, _, b in darts}
    return np.array([V[b] - V[a] for a, b in zip(line, line[1:]) if (a, b) not in shut])


def round_(pattern):
    """cm: the backs' part of the waist along its seam line"""
    return sum(np.linalg.norm(pieces(pattern["panels"][n], side), axis=1).sum() for n, (side, _, _) in backs(pattern).items())


def backs(pattern):
    """{back panel: (its side edge over the hip, the front panel, that one's)}"""
    seams = side_seam.outer(pattern)
    return {n: (seams[n][1], n.replace("_b_", "_f_"), seams[n.replace("_b_", "_f_")][1]) for n in seams if "_b_" in n}


def take_in(pattern, cm):
    """in place: the waist cm smaller all round, a quarter of it at the middle seam of each back and a quarter in its darts"""
    for name, (side, _, _) in backs(pattern).items():
        q = pattern["panels"][name]
        line, darts = waist(q, side)
        V = np.array(q["vertices"], float)
        toward = np.sign(V[line[0], 0] - V[line[-1], 0])
        each = cm / 4 / len(darts) if darts else 0
        V[line[-1], 0] += toward * (cm / 2 - each * len(darts))
        for a, _, b in darts:
            V[a, 0] += toward * each / 2      # a is the corner nearer the side
            V[b, 0] -= toward * each / 2
        q["vertices"] = V.tolist()
        if (pieces(q, side)[:, 0] * -toward).min() < LEAST:
            raise SystemExit(f"back_waist: {name} has no room for that much: less than {LEAST} cm of waist left beside a dart")
        middle(pattern, name, line)


def middle(pattern, name, line):
    """where the middle seam is in two pieces, the upper leaves the lower without a corner; no vertex moves"""
    q = pattern["panels"][name]
    seam = [x["edge"] for s in pattern["stitches"] if {y["panel"][:7] for y in s} == {"pant_b_"} and len({y["panel"] for y in s}) == 2
            for x in s if x["panel"] == name]
    V, mid = np.array(q["vertices"], float), line[-1]
    up = next(i for i in seam if mid in q["edges"][i]["endpoints"])
    joint = next(k for k in q["edges"][up]["endpoints"] if k != mid)
    low = [i for i in seam if i != up and joint in q["edges"][i]["endpoints"]]
    if low and side_seam.turn(q, low[0], up, joint) >= side_seam.SMOOTH:
        a = V[joint] - side_seam.control(V, q["edges"][low[0]])
        q["edges"][up]["curvature"] = side_seam.curve(V, q["edges"][up], V[joint] + a / a[1] * side_seam.OVER * (V[mid, 1] - V[joint, 1]))


def let_down(pattern):
    """in place: each back's waist slanted until its side seam is as long as the front's. -> {panel: cm it came down at the side}"""
    out = {}
    for name, (side, front, fside) in backs(pattern).items():
        q, f = pattern["panels"][name], pattern["panels"][front]
        want = length(f, f["edges"][fside])
        if length(q, q["edges"][side]) < want - EASE:
            raise SystemExit(f"back_waist: {name}'s side seam is shorter than the front's: {length(q, q['edges'][side]):.2f} against {want:.2f} cm")
        line, darts = waist(q, side)
        at, mid = line[0], line[-1]
        V = np.array(q["vertices"], float)
        share = {k: (V[k, 0] - V[mid, 0]) / (V[at, 0] - V[mid, 0]) for k in line}
        for d in darts:      # both corners and the tip alike, or the dart's two sides would differ
            share |= dict.fromkeys(d, (V[d[1], 0] - V[mid, 0]) / (V[at, 0] - V[mid, 0]))
        lo, hi = 0., 8.
        for _ in range(40):
            cm = (lo + hi) / 2
            q["vertices"] = [[x, y - cm * share.get(i, 0)] for i, (x, y) in enumerate(V.tolist())]
            lo, hi = (cm, hi) if length(q, q["edges"][side]) > want else (lo, cm)
        if length(q, q["edges"][side]) - want > SAME:
            raise SystemExit(f"back_waist: {name}'s side seam is more than 8 cm too long")
        out[name] = cm
    return out


def fit(pattern, cm):
    """in place: taken in, slanted, and the side seams one smooth line again. -> {back panel: cm its side came down}"""
    if not 0 <= cm < float("inf"):
        raise SystemExit(f"back_waist: {cm} cm cannot be taken in")
    down, want = dict.fromkeys(backs(pattern), 0.), round_(pattern) - cm
    for _ in range(12):      # each of the three moves the others a little: slanted, the waist is longer again
        take_in(pattern, round_(pattern) - want)
        side_seam.smooth(pattern)
        for name, d in let_down(pattern).items():
            down[name] += d
        turns = [side_seam.turn(pattern["panels"][n], *s) for n, s in side_seam.outer(pattern).items()]
        if max(turns) < side_seam.SMOOTH and abs(round_(pattern) - want) < SAME:
            return down
    raise SystemExit("back_waist: the waist and the side seams do not come out as asked")


def main(src, cm, out):
    pattern = json.load(open(src, encoding="utf-8"))
    print("waist", cm, "cm smaller, behind; the back's side let down by", {k: round(v, 2) for k, v in fit(pattern, float(cm)).items()}, "cm")
    json.dump(pattern, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
