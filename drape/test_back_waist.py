"""back_waist.py on random trousers: test_side_seam.py's, with none to two darts in the back's waist, the back's side longer than the front's and
in some the back's middle seam in two pieces that meet without a corner.
  (1) along the seam line, darts closed, the waist is that much smaller all round; across, the darts take in as much as the middle seam; the fronts
      keep theirs
  (2) sewn together: the side seams are as long as each other over the hip, and so are a dart's two sides, the two halves of the middle seam
      and the seam under the hip
  (3) the side seam does not turn at the hip, nor the middle seam where its two pieces meet
  (4) the hip, the leg and the middle of the back keep their place and height, no edge but the side and middle seams changes its shape; the back's
      waist only comes down, and steadily, from the middle to the side
  (5) the left stays the right's mirror image; the stitches stay
  (6) refused: a back whose side is shorter than the front's or more than 8 cm longer, and an amount that is negative, no number or leaves no waist
Planted faults that must fail: FAULT=side (taken in at the side, as before), half (only half of it), across (not counted along the seam), level (the
back not slanted), dart (a dart's corners slanted each by its own place), shallow (darts under 4 cm deep not seen), corner (not smoothed), middle (a
corner left in the middle seam), all (nothing into the darts), low (the whole waist let down, the middle too), short (a short back let through), room
(any amount let through). Run: python drape/test_back_waist.py <seed>"""
import copy
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")      # not test_side_seam.py's to read
import back_waist as B
import side_seam as S
import test_side_seam as T

if FAULT:
    swap = {
        "side": ("        V[line[-1], 0] += toward", "        V[line[0], 0] -= toward"),
        "half": ("round_(pattern) - cm\n", "round_(pattern) - cm / 2\n"),
        "across": ("for _ in range(12):", "want = round_(pattern); take_in(pattern, cm); SAME = 99\n    for _ in range(1):"),
        "level": ("y - cm * share.get(i, 0)", "y"),
        "dart": ("share |= dict.fromkeys(d, (V[d[1], 0] - V[mid, 0]) / (V[at, 0] - V[mid, 0]))", "share[d[1]] = 0"),
        "shallow": ("if .5 < down < DEEP and up > .5:", "if 4 < down < DEEP and up > 4:"),
        "corner": ("        side_seam.smooth(pattern)\n", ""),
        "middle": ("        middle(pattern, name, line)\n", ""),
        "all": ("each = cm / 4 / len(darts) if darts else 0", "each = 0"),
        "low": ("- V[mid, 0]) for k in line}", "- V[mid, 0]) * .5 + .5 for k in line}"),
        "short": ("            raise SystemExit(f\"back_waist: {name}'s side seam is shorter", "            print(f\"{name}'s side seam is shorter"),
        "room": ("            raise SystemExit(f\"back_waist: {name} has no room", "            print(f\"{name} has no room"),
    }[FAULT]
    text = pathlib.Path(B.__file__).read_text(encoding="utf-8")
    assert text.count(swap[0]) == 1, "the fault has no place in the code any more"
    text = text.replace(*swap)
    if FAULT == "level":
        text = text.replace("if abs(length(q", "if 0 * abs(length(q")
    if FAULT == "shallow":
        text = text.replace("elif down > 1:", "elif down > 14:")
    exec(compile(text, B.__file__, "exec"), B.__dict__)


def trousers(r):
    """T.trousers with darts sewn into the backs, and the back's waist .3 to 3.5 cm longer at the side. -> pattern, {panel: named vertices}"""
    p, at = T.trousers(r)
    n = int(r.integers(0, 3))
    more, wide, deep = r.uniform(.3, 3.5), r.uniform(.6, 1.2, n), r.uniform(1.5, 14, n)
    know = {}
    for name, (edge, hip) in at.items():
        q = p["panels"][name]
        k, e = q["edges"][edge[3]], q["edges"][edge[2]]
        side = next(i for i in e["endpoints"] if i != hip)
        mid = next(i for i in k["endpoints"] if i != side)
        crotch = next(i for i in q["edges"][edge[4]]["endpoints"] if i != mid)
        know[name] = dict(side=side, mid=mid, hip=hip, crotch=crotch, darts=[], seam=edge[2], low=edge[1], middle=edge[4], waist=[edge[3]])
        if "_f_" in name:
            continue
        V = q["vertices"]
        curved = {i: S.control(np.array(V, float), q["edges"][i]) for i in (edge[2], edge[4])}
        V[side][1] = V[mid][1] = V[side][1] - 2 + more      # T's back stands 2 cm over its front
        for i, c in curved.items():
            q["edges"][i]["curvature"] = S.curve(np.array(V, float), q["edges"][i], c)
        a, b = np.array(V[side], float), np.array(V[mid], float)
        chain = [side]
        for j in range(n):
            x = a[0] + (b[0] - a[0]) * (j + 1) / (n + 1)
            s = np.sign(b[0] - a[0])
            chain += range(len(V), len(V) + 3)
            V += [[float(x - s * wide[j] / 2), float(a[1])], [float(x), float(a[1] - deep[j])], [float(x + s * wide[j] / 2), float(a[1])]]
            know[name]["darts"].append(tuple(chain[-3:]))
        chain.append(mid)
        if n:
            k["endpoints"] = chain[:2]
            know[name]["waist"] += range(len(q["edges"]), len(q["edges"]) + len(chain) - 2)
            q["edges"] += [{"endpoints": [c, d]} for c, d in zip(chain[1:-1], chain[2:])]
    if r.random() < .5:
        two_pieces(p, know, float(r.uniform(.3, .6)), float(r.uniform(-2, 2)))
    return p, know


def two_pieces(p, know, share, lean):
    """the backs' middle seam cut in two where the lower, curved piece goes over into a straight one"""
    for n, s in (("pant_b_l", 1), ("pant_b_r", -1)):
        q, k = p["panels"][n], know[n]
        V, e = q["vertices"], q["edges"][k["middle"]]
        m, c = np.array(V[k["mid"]]), np.array(V[k["crotch"]])
        j = m - np.array([s * lean, share * (m - c)[1]])
        bend = j - (m - j) / (m - j)[1] * .5 * (j - c)[1]
        k["joint"], k["upper"] = len(V), len(q["edges"])
        V.append(j.tolist())
        e["endpoints"] = [k["crotch"], k["joint"]]
        e["curvature"] = S.curve(np.array(V), e, bend)
        q["edges"].append({"endpoints": [k["joint"], k["mid"]]})
    p["stitches"].append([{"panel": n, "edge": know[n]["upper"]} for n in ("pant_b_l", "pant_b_r")])


def along(q, k):
    """the waist's length along its seam line, its darts closed: the test's own count"""
    V, line = np.array(q["vertices"], float), [k["side"], *(i for d in k["darts"] for i in (d[0], d[2])), k["mid"]]
    return sum(np.linalg.norm(V[a] - V[b]) for a, b in zip(line[::2], line[1::2]))


def closed(q, k):
    """the waist's length across, its darts closed"""
    V = np.array(q["vertices"], float)[:, 0]
    return abs(V[k["side"]] - V[k["mid"]]) - sum(abs(V[a] - V[b]) for a, _, b in k["darts"])


def apart(q, i, j):
    V = np.array(q["vertices"], float)
    return np.linalg.norm(V[i] - V[j])


def one(r):
    p, know = trousers(r)
    old, cm = copy.deepcopy(p), float(r.uniform(0, 4))
    B.fit(p, cm)
    assert p["stitches"] == old["stitches"], "(5) the stitches changed"
    less = {n: along(old["panels"][n], k) - along(p["panels"][n], k) for n, k in know.items()}
    assert abs(sum(less.values()) - cm) < .03, f"(1) {sum(less.values()):.2f} cm taken in, not {cm:.2f}"
    assert max(abs(v) for n, v in less.items() if "_f_" in n) < 1e-9, "(1) taken in at the front"
    for n, k in know.items():
        panel(n, k, p["panels"][n], old["panels"][n])
    q, w = p["panels"], know
    for s in "lr":
        for part in ("seam", "low"):
            f, b = (B.length(q[n], q[n]["edges"][w[n][part]]) for n in (f"pant_f_{s}", f"pant_b_{s}"))
            assert abs(f - b) < .05, f"(2) leg {s}: front and back differ by {f - b:.2f} cm ({part})"
    for h in "fb":
        l, m = f"pant_{h}_l", f"pant_{h}_r"
        for part in ("middle", "upper") if "upper" in w[l] else ("middle",):
            assert abs(B.length(q[l], q[l]["edges"][w[l][part]]) - B.length(q[m], q[m]["edges"][w[m][part]])) < 1e-6, "(2) the middle seam's halves differ"
        for k in ("side", "mid", "hip"):
            assert np.allclose(q[l]["vertices"][w[l][k]], np.array(q[m]["vertices"][w[m][k]]) * [-1, 1]), f"(5) no mirror image at the {k}"


def panel(n, k, q, o):
    """one panel, q, against what it was, o"""
    V, W = np.array(q["vertices"], float), np.array(o["vertices"], float)
    assert S.turn(q, k["low"], k["seam"], k["hip"]) < S.SMOOTH, f"(3) {n} turns at the hip"
    if "joint" in k:
        assert S.turn(q, k["middle"], k["upper"], k["joint"]) < S.SMOOTH, f"(3) {n}: a corner in the middle seam"
    assert abs(V[k["side"], 0] - W[k["side"], 0]) < 1e-9, f"(1) {n}: taken in at the side seam"
    waist = {k["side"], k["mid"], *(i for d in k["darts"] for i in d)}
    assert all((V[i] == W[i]).all() for i in range(len(V)) if i not in waist), f"(4) {n}: the leg or the hip moved"
    assert abs(V[k["mid"], 1] - W[k["mid"], 1]) < 1e-9, f"(4) {n}: the middle came down"
    drawn = {k["low"], k["seam"], k.get("upper")}
    assert all(q["edges"][i] == o["edges"][i] for i in range(len(q["edges"])) if i not in drawn), f"(4) {n}: another edge changed"
    line = [k["side"], *(i for d in k["darts"] for i in (d[0], d[2])), k["mid"]]
    assert (np.diff(V[line, 1]) >= -1e-9).all(), f"(4) {n}: the waist goes up and down: {V[line, 1].round(2)}"
    for a, tip, b in k["darts"]:
        assert abs(apart(q, a, tip) - apart(q, tip, b)) < 1e-6, f"(2) {n}: a dart's two sides differ"
    if k["darts"]:
        wider = sum(apart(q, a, b) - apart(o, a, b) for a, _, b in k["darts"])
        assert abs(wider - (closed(o, k) - closed(q, k)) / 2) < 1e-6, f"(1) {n}: the darts do not take their half"


def refused(r, word, cm=2., up=0.):
    """the same trousers with the fronts' side higher by up, cm taken in (None: all but 3 cm of the backs' waist): stopped, and for that reason"""
    p, know = trousers(r)
    for n in ("pant_f_l", "pant_f_r"):
        p["panels"][n]["vertices"][know[n]["side"]][1] += up
    try:
        B.fit(p, sum(along(p["panels"][n], know[n]) for n in ("pant_b_l", "pant_b_r")) - 3 if cm is None else cm)
    except SystemExit as e:
        return word in str(e)
    return False


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for case in range(200):
        r = np.random.default_rng([seed, case])
        try:
            one(r)
            for word, cm, up in (("shorter", 2., 6), ("8 cm too long", 2., -9.5), ("room", None, 0), ("cannot", -1., 0), ("cannot", float("nan"), 0)):
                assert refused(r, word, cm, up), f"(6) not refused: {cm} cm, the front's side {up} cm higher"
        except (AssertionError, SystemExit) as e:
            sys.exit(f"FAIL case {case} seed {seed}: {e}")
    print("ok 200 pairs of trousers")
