"""nedo_energy.py, the part that needs no GPU: what is handed to NeDO for our cloth.
  (1) a sheet of random triangles forced round a cylinder holds 4/3 of a plate's energy, B/2 per area over the radius squared, within 8 %: free to give
      way across the bend, as a strip that droops is, it is a plate (Peirce, where the .75 was found: ppf_cloth.py); `stiff` times it
  (2) the cloth weighs its area times rho, sewn layers counted; a stretched pattern triangle comes back as the stretch
  (3) a body with openings is closed, its own points and triangles as they were; between two moves it stands still
  (4) NeDO's source gets our stretching and the hinges' rest angles once, the rest of it untouched; a source with other words is refused
  (5) K, G and B are ppf_cloth.py's
  (6) a seam pressed by some angle holds no energy when it is folded outward by just that, whichever way its edge is counted; no other hinge rests folded.
      From wherever it stands, up to 14 degrees short of folded shut inward, it is driven outward to that angle, never through shut
  (7) threads that grip: a sheet round a cylinder holds what the law says for that curve, 1 to 4/3 times as (1); bent little it is 1 + firmer times as
      stiff, bent far the pull is weight times (angle + firmer times grip); the slope is the energy's; a fabric without "grip" bends as before
Planted faults that must fail: FAULT=hinge (without the .75), edge (one side's length only), thin (layers not weighed), gap (moves run together), twice
(swapped at every start), shear (G is K), seddi (SEDDI's numbers not turned into B), floor (a bias pull as stiff as the threads makes G endless), late (no
batch ends half a second before the end), away (the caps' middles at the origin), inward (pressed seams folded into the cloth), wide (the cloth beside a seam
pressed with it), other (another NeDO taken for ours), slack (the grip not told to NeDO), slope (the pull not the energy's), reach (a grip that does not know
the triangles' size), short (a seam bent inward goes the shorter way, through shut), half (a source cut short taken for a whole one).
The energy itself runs on the GPU and is held against the textbook there. python drape/gpu/test_nedo_energy.py <seed>"""
import os
import pathlib
import re
import sys
import tempfile
import textwrap
import types

import numpy as np
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import nedo_energy as E
import trouser_motion

if FAULT:
    a, b = {"hinge": ("HINGE = .75", "HINGE = 1"), "edge": ("L += .5 *", "L += side *"), "thin": ("area * np.asarray(layers, float)[F].mean(1)", "area"),
            "gap": ("a > times[-1] + 1e-9", "False"), "twice": ("if source[a:b] == STRETCHING and", "if False and"),
            "seddi": ("4.5 *", "1 *"), "floor": (", 1 / K)", ", 1e-9)"),
            "late": ("max(0, steps - last), ", ""), "away": ("poses[:, loop].mean(1, keepdims=True)", "0 * poses[:, :1]"),
            "shear": ("return K, G, B", "return K, K, B"), "inward": ("np.where(along, 1, -1)", "-1"),
            "wide": ("(ends > 0).all(1)", "(ends > 0).any(1)"),
            "half": ("if not 0 <= a < b:", "if False:"), "other": ("source.count(theirs) != times", "False"),
            "slack": ("float(f[\"firmer\"]))]", "0.)]"), "slope": ("firmer * grip * wp.tanh", "firmer * wp.tanh"),
            "reach": ("* span, np.full", "* (0 * span + .002), np.full"), "short": ("over = {SHUT} * wp.sign(rest)", "over = rest")}[FAULT]
    text = pathlib.Path(E.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), E.__file__, "exec"), E.__dict__)


def sheet(r, a, b, h):
    """a flat sheet of uneven triangles: points, faces, hinges as (two triangles, two points)"""
    X = np.stack(np.meshgrid(np.arange(0, a + h / 2, h), np.arange(0, b + h / 2, h), indexing="ij"), -1).reshape(-1, 2)
    inside = (X > h / 2).all(1) & (X < [a - h / 2, b - h / 2]).all(1)
    X[inside] += r.uniform(-.25, .25, (inside.sum(), 2)) * h
    F = Delaunay(X).simplices
    D = X[F[:, 1:]] - X[F[:, :1]]
    F = F[np.abs(np.linalg.det(D)) > 1e-3 * h * h]
    turn = np.linalg.det(X[F[:, 1:]] - X[F[:, :1]]) < 0
    F[turn] = F[turn][:, ::-1]
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    t = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    k = np.nonzero((e[o][1:] == e[o][:-1]).all(1))[0]
    return X, F, np.c_[t[o][k], t[o][k + 1]], e[o][k]


def angles(X, F, pairs):
    N = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    N /= np.linalg.norm(N, axis=1)[:, None]
    return np.arccos(np.clip((N[pairs[:, 0]] * N[pairs[:, 1]]).sum(1), -1, 1))


def bent(seed, r):
    B, radius, times = 10 ** r.uniform(-6, -4), r.uniform(.08, .2), r.uniform(1, 9)
    X, F, pairs, shared = sheet(r, .3, .2, .006)
    uv = X[F].copy()
    _, area, _ = E.rest(uv, F)
    round_ = np.c_[radius * np.sin(X[:, 0] / radius), X[:, 1], radius * np.cos(X[:, 0] / radius)]
    turn = angles(round_, F, pairs)
    per = (.5 * E.hinges(uv, F, pairs, shared, area, B) * turn ** 2).sum() / area.sum()
    want = B / 2 / radius ** 2
    assert abs(per / want * 3 / 4 - 1) < .08, (seed, "bent, it holds", per / want, "times a plate's energy")
    more = E.hinges(uv, F, pairs, shared, area, B, np.full(len(X), times))
    assert np.allclose(more, times * E.hinges(uv, F, pairs, shared, area, B)), (seed, "not so many times as stiff")
    other = uv.copy()      # one side of each hinge cut twice as long in the pattern: the edge counts as half as long again
    other[pairs[0, 0]] *= 2
    _, a2, _ = E.rest(other, F)
    one = E.hinges(other, F, pairs, shared, a2, B)[0] / E.hinges(uv, F, pairs, shared, area, B)[0]
    s, t = area[pairs[0]]
    assert abs(one - 2.25 * (s + t) / (4 * s + t)) < 1e-6, (seed, "an edge of two lengths", one)


def weighed(seed, r):
    X, F, _, _ = sheet(r, .2, .2, .02)
    rho, layers = r.uniform(.1, .5), np.where(X[:, 1] < .05, 2., 1.)
    pull = np.eye(2) + r.uniform(-.2, .2, (2, 2))
    inverse, area, thick = E.rest(X[F], F, layers)
    m = E.masses(F, thick, rho, len(X))
    assert abs(m.sum() - rho * (.04 + layers[F].mean(1) @ area - area.sum())) < 1e-9 and m.min() > 0, (seed, "it weighs", m.sum())
    assert m.sum() > rho * .04 * 1.1, (seed, "the hem's second layer weighs nothing")
    one = np.array([rho / 3 * sum(t for t, f in zip(thick, F) if k in f) for k in range(0, len(X), 17)])
    assert np.allclose(m[::17], one), (seed, "a point weighs a third of each triangle around it")
    Y = X @ pull.T
    D = np.stack([Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]]], 2)
    assert np.allclose(D @ inverse, pull), (seed, "the pull does not come back")


def nedo_angle(X, F, pairs, shared):
    """each hinge's angle in NeDO's own words (kernels.py bending)"""
    i, j = F[pairs[:, 0]].sum(1) - shared.sum(1), F[pairs[:, 1]].sum(1) - shared.sum(1)
    x0, x1, x2, x3 = X[i], X[j], X[shared[:, 0]], X[shared[:, 1]]
    n1, n2, t = np.cross(x2 - x0, x3 - x0), np.cross(x3 - x1, x2 - x1), x3 - x2
    n1, n2, t = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (n1, n2, t))
    return np.arctan2((t * np.cross(n1, n2)).sum(1), (n1 * n2).sum(1))


def pressed(seed, r):
    X, F, pairs, shared = sheet(r, .2, .1, .01)
    line, fold = .1, r.uniform(.3, 3)
    on = np.abs(X[:, 0] - line) < .004
    X[on, 0] = line
    F = F[r.permutation(len(F))]
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    o = np.lexsort((e[:, 1], e[:, 0]))
    k = np.nonzero((e[o][1:] == e[o][:-1]).all(1))[0]
    t = np.sort(np.c_[o[k], o[k + 1]] % len(F), 1)
    name = r.permutation(len(X))      # NeDO counts an edge from its lower number: both ways must come up
    Y, G, shared = np.empty((len(X), 3)), name[F], np.sort(name[e[o[k]]], 1)
    over = np.maximum(X[:, 0] - line, 0)      # the sheet faces up: folded down over the line it is folded outward
    Y[name] = np.c_[np.minimum(X[:, 0], line) + over * np.cos(fold), X[:, 1], -over * np.sin(fold)]
    seam = np.zeros(len(X))
    seam[name[on]] = fold
    rest = E.rests(G, t, shared, seam)
    off = nedo_angle(Y, G, t, shared) - rest
    assert np.abs((off + np.pi) % (2 * np.pi) - np.pi).max() < 1e-6, (seed, "folded as pressed, and it still pulls")
    assert (rest > 0).any() and (rest < 0).any() and (rest != 0).sum() == on.sum() - 1, (seed, "hinges pressed", (rest != 0).sum())
    assert (E.rests(G, t, shared) == 0).all()


def opens(seed, r):
    """the line put into NeDO's bending(), worked out here: how far a hinge is off its rest"""
    wp = types.SimpleNamespace(atan2=np.arctan2, sin=np.sin, cos=np.cos, sign=np.sign)
    line = compile(textwrap.dedent(E.TURNED), "TURNED", "exec")

    def off(at, rest):
        names = dict(wp=wp, sine=np.sin(at), cosine=np.cos(at), rest=rest)
        exec(line, names)
        return names["angle"]
    fold, side = r.uniform(.1, 3.1), r.choice([-1, 1])
    for at in np.linspace(-np.pi + .26, np.pi + .2, 40):      # + outward
        assert abs(side * off(side * at, side * fold) - (at - fold)) < 1e-9, (seed, "pressed by", fold, "standing at", at)
    assert off(at - 6, 0) == np.arctan2(np.sin(at - 6), np.cos(at - 6)), (seed, "a hinge that was not pressed")


def gripped(seed, r):
    B, radius, size = 10 ** r.uniform(-5, -4), 10 ** r.uniform(-2, -.8), r.uniform(.003, .009)
    uneven = r.uniform(.6, 1.4)
    f = dict(Ew=1, Ef=1, Eb=1, Bw=B * uneven, Bf=B * (2 - uneven), rho=1, grip=r.uniform(.001, .006), firmer=r.uniform(1, 5))
    radius = max(radius, 2 * size)
    X, F, pairs, shared = sheet(r, .15, .12, size)
    uv = X[F]
    _, area, _ = E.rest(uv, F)
    round_ = np.c_[radius * np.sin(X[:, 0] / radius), X[:, 1], radius * np.cos(X[:, 0] / radius)]
    wp = types.SimpleNamespace(abs=np.abs, log=np.log, exp=np.exp, tanh=np.tanh)
    names = dict(wp=wp, weight=1., angle=angles(round_, F, pairs), sine=0., cosine=1.)
    names["grip"], names["firmer"] = E.grips(uv, F, pairs, shared, area, f).T
    exec(compile(textwrap.dedent(E.VALUE), "VALUE", "exec"), names)
    held = (E.hinges(uv, F, pairs, shared, area, B) * names["value"]).sum() / area.sum()
    bend, slides = 1 / radius, f["grip"] / f["firmer"] / B      # 1/m: the curve at which its threads begin to slide
    want = B / 2 * bend ** 2 + f["grip"] * slides * (np.logaddexp(bend / slides, -bend / slides) - np.log(2))
    assert 1 < held / want < (1.24 if bend > 2 * slides else 1.34), (seed, "round", radius, "it holds", held / want, "times the law's")

    def at(angle, what, name):
        names.update(angle=np.array(angle), grip=.1, firmer=3., weight=2. * 1.25, sine=.5, cosine=1.)
        exec(compile(textwrap.dedent(what), name, "exec"), names)
        return names[{"VALUE": "value", "SLOPE": "scale"}[name]]
    for a in r.uniform(-3, 3, 5):
        slope = (at(a + 1e-5, E.VALUE, "VALUE") - at(a - 1e-5, E.VALUE, "VALUE")) / 2e-5 / 1.25      # the sine and the cosine are not of length 1
        assert abs(slope - at(a, E.SLOPE, "SLOPE")) < 1e-5, (seed, "at", a, "it pulls otherwise than its energy falls")
    assert abs(at(1e-4, E.SLOPE, "SLOPE") / 1e-4 - 8) < 1e-3 and abs(at(2., E.SLOPE, "SLOPE") - 2 * 2.3) < 1e-6, (seed, "how firm it is")
    names.update(angle=1.2, weight=2., sine=0., **dict(zip(("grip", "firmer"), E.grips(uv, F, pairs, shared, area, dict(f, grip=0))[0])))
    exec(compile(textwrap.dedent(E.VALUE), "VALUE", "exec"), names)
    assert abs(names["value"] - 1.44) < 1e-9, (seed, "cloth without a grip", names["value"])
    for wrong in (dict(f, firmer=0), dict(f, firmer=None), dict(f, grip=-.001), {k: f[k] for k in f if k != "firmer"}):
        try:
            E.grips(uv, F, pairs, shared, area, wrong)
        except ValueError:
            continue
        raise AssertionError((seed, "taken", wrong))


def body(seed, r):
    F = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])      # a square tube, open at both ends
    X = r.normal(size=(8, 3))
    G, P = E.closed(F, np.stack([X, X + 1]))
    assert len(trouser_motion.loops(G)) == 0 and (G[:len(F)] == F).all() and np.allclose(P[:, :8], [X, X + 1]) and P.shape[1] == 10, (seed, "closed")
    middles = np.sort(P[0, 8:, 0])
    assert np.allclose(middles, np.sort([X[:4, 0].mean(), X[4:, 0].mean()])), (seed, "the caps are not in the middle of their openings")
    Y, Z = r.normal(size=(2, 8, 3))
    times, poses = E.keys(X, [(Y, 1, 2), (Z, 3, 4)], 9)
    at = np.array([np.interp([0, .99, 2, 2.9, 4, 9], times, poses[:, 0, 0])]).ravel()
    assert np.allclose(at, [X[0, 0], X[0, 0], Y[0, 0], Y[0, 0], Z[0, 0], Z[0, 0]]), (seed, "it does not stand still between two moves", at)
    assert times[-1] > 9 and all(b > a for a, b in zip(times, times[1:])), (seed, times)


def source():
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d, "nedo", "energy", "kernels.py")
        path.parent.mkdir(parents=True)
        head, tail = "import warp as wp\n\n\n", "@wp.func\ndef normal_derivative(x):\n    return x\n"
        theirs, ours = ("".join(rest[k] * rest[2] for rest in E.RESTS) for k in (0, 1))
        path.write_text(head + "@wp.func\ndef stretching(a):\n    return a\n\n\n" + tail + theirs, encoding="utf-8")
        E.swap(d)
        once = path.read_text(encoding="utf-8")
        assert once == head + E.STRETCHING + tail + ours, "NeDO's source came out otherwise"
        for ours in (rest[1] for rest in E.RESTS if "0]" in rest[1]):      # everywhere the weight, the rest, the grip, how many times firmer
            assert re.findall(r"\[\w+, (\d)\]", ours) == ["0", "1", "2", "3"], (ours, "the columns are exchanged")
        assert re.search(r"weight: float, rest: float, grip: float, firmer: float,\n", once), "bending() takes them in another order"
        os.utime(path, (1, 1))
        E.swap(d)
        assert path.read_text(encoding="utf-8") == once and path.stat().st_mtime == 1, "written again"
        path.write_text(head + E.STRETCHING + tail + theirs, encoding="utf-8")      # as an older version of ours left it
        E.swap(d)
        assert path.read_text(encoding="utf-8") == once, "the older swap was not completed"
        another = head + "@wp.func\ndef stretching(a):\n    return a\n\n\n" + tail + theirs[1:]
        for part in (another, once[:len(head + E.STRETCHING)], once[:len(head) + 200], "",
                     head + tail + theirs, head + theirs + E.STRETCHING):
            path.write_text(part, encoding="utf-8")
            try:
                E.swap(d)
            except SystemExit:
                continue
            raise AssertionError(("half a source was taken for a whole one", len(part)))


def measured(seed, r):
    """against ppf_cloth.params' own words: the bias pull of a sheet of such threads is Eb"""
    K = r.uniform(500, 5000)
    f = dict(Ew=K, Ef=K, Eb=r.uniform(.05, .8) * K, Bw=1e-5, Bf=3e-5, rho=.3)
    k, G, B, rho = E.fabric(f)
    uneven = E.fabric(dict(f, Ew=K * 1.5))[0]
    assert abs(uneven - 1.25 * K) < 1e-9, (seed, "the mean of the two threads", uneven)
    assert E.fabric(dict(f, Eb=2 * K))[1] <= K * (1 + 1e-9), (seed, "stiffer in shear than along the threads")
    seddi = E.fabric(dict(f, Bb=2e-5))[2]
    assert abs(seddi - 9e-5) < 1e-12, (seed, "SEDDI's hinges", seddi)
    assert abs(4 / (1 / G + 2 / k) / f["Eb"] - 1) < 1e-9 and k == K and abs(B - 2e-5) < 1e-12 and rho == .3, (seed, k, G, B)


def parts(seed, r):
    n, last = int(r.integers(1, 2500)), 150
    got = E.batches(n, last)
    steps = [k for a, b in got for k in range(a, b)]
    assert steps == list(range(n)) and max(b - a for a, b in got) <= 10, (seed, "steps", n)
    assert n <= last or n - last in {b for _, b in got}, (seed, "no batch ends half a second before the end")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    source()
    for k in range(12):
        for part in (bent, gripped, weighed, pressed, opens, body, measured, parts):
            part((seed, k), np.random.default_rng((seed, k)))
    print("ok 12 sheets and bodies")
