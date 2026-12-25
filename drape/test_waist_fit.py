"""waist_fit.py on random trousers (test_back_waist.py's) and random bodies whose girths are known: oval trunks on two round legs, with arms
and a head; thighs apart, touching or 1 cm into each other; standing up to 3 cm to one side.
  (1) trousers too large come out as long round the waist as the body is at its widest within the band; the amount told is what went
  (2) trousers too small are not changed, and it tells how much is missing
  (3) a height that is no number or not in centimetres is refused; the command line writes and tells the same
  (4) the crotch is found where the legs part, and the same trousers on the same body standing higher or with other arms come out the same
Planted faults that must fail: FAULT=top (the band measured at its upper edge only), arms, arm (both arms counted, or one), band (5 cm wide), middle
(the legs told apart by the middle, as at first), sign (the missing amount told wrong), any (any height taken), back (only the back's waist counted),
out (too small ones let out), sole (the crotch 2 cm too high), hull (the skin's own length, into the hollows), ends (only the band's two edges
measured), told (the amount 2 % off), fingers (the tape
round the fingertips too), loose (a body whose triangles share no corners taken). Run: python drape/test_waist_fit.py <seed>"""
import contextlib
import copy
import io
import json
import os
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")      # not the other tests' to read
import test_back_waist as T
import waist_fit as W

if FAULT:
    swap = {
        "top": ("np.arange(top - BAND,", "np.arange(top,"),
        "arms": ("keep = ~np.isin(lab, ARMS)", "keep = lab > -1"),
        "arm": ("ARMS = 1, 2, 3", "ARMS = 1, 2"),
        "band": ("BAND = 3 ", "BAND = 5 "),
        "middle": ("    return len(wide) < 2",
                   "    return any((a[:, :, 0].min(1) * a[:, :, 0].max(1) < 0).any() for a in outlines(body, z))\n    return len(wide) < 2"),
        "hull": ("float(ConvexHull(widest.reshape(-1, 3)[:, :2]).area)", "float(np.linalg.norm(np.diff(widest, axis=1), axis=2).sum())"),
        "fingers": ("widest = max(outlines(body, z), key=lambda a: np.ptp(a[:, :, 0]))", "widest = np.concatenate(outlines(body, z))"),
        "ends": ("np.arange(top - BAND, top + STEP / 2, STEP)", "(top - BAND, top)"),
        "told": ("    return spare\n", "    return spare * 1.02\n"),
        "loose": ("    if not joined(body, high):", "    if False:"),
        "sign": ("{-spare:.1f} too small", "{spare:.1f} too small"),
        "any": ("    if not WORN[0] <= above <= WORN[1]:", "    if False:"),
        "back": ("for n, side in ((name, back), (front, fside))", "for n, side in ((name, back), (name, back))"),
        "out": ("if spare > 0:\n        back_waist.fit(pattern, spare)", "if True:\n        back_waist.take_in(pattern, spare)"),
        "sole": ("    return high\n", "    return high + 2\n"),
    }[FAULT]
    text = pathlib.Path(W.__file__).read_text(encoding="utf-8")
    assert text.count(swap[0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*swap), W.__file__, "exec"), W.__dict__)

BAND = 3      # cm, not waist_fit.py's: a wrong one there must show
AROUND = np.linspace(0, 2 * np.pi, 96, endpoint=False)
ROUND = np.c_[np.cos(AROUND), np.sin(AROUND)]
HOLLOW = ROUND * [[1, .8 if 66 < k < 78 else 1] for k in range(96)]      # the small of the back


def tube(rings, round_=ROUND):
    """rings of (x, half width, half depth, z) -> points, triangles"""
    n = len(AROUND)
    V = np.concatenate([np.c_[x + a * round_[:, 0], b * round_[:, 1], np.full(n, z)] for x, a, b, z in rings])
    i = (np.arange(len(rings) - 1)[:, None] * n + np.arange(n)).ravel()
    j = i - i % n + (i + 1) % n
    return V, np.r_[np.c_[i, j, i + n], np.c_[j, j + n, i + n]]


def tape(X):
    """round X, over its hollows: corner to corner, always the next to the right of all others"""
    at = first = int(X[:, 0].argmin())
    long = 0.
    while True:
        to = X - X[at]
        go = (at + 1) % len(X)
        for k in range(len(X)):
            if to[go, 0] * to[k, 1] - to[go, 1] * to[k, 0] < 0:
                go = k
        long, at = long + float(np.hypot(*to[go])), go
        if at == first:
            return long


def body(r, band, above):
    """a body whose widest place within the band is `band` cm round. -> V in metres, F, labels, the crotch's height"""
    low = float(r.uniform(65, 85))
    top = low + above
    flat, slope = r.uniform(.6, .85), r.uniform(0, .03)
    widest = top - r.choice([0, BAND, r.uniform(1, 2)])      # over a belly, over the hip, or between
    slope /= 1 if widest in (top, top - BAND) else 3      # no body comes to a sharp edge there
    size = band / tape(HOLLOW * [1, flat])
    wide = lambda z: size * np.clip(1 - slope * (z - widest if widest == top - BAND else abs(z - widest)), .5, 1.5)      # a hip goes on widening below the band
    trunk = [(0, wide(z), wide(z) * flat, z) for z in np.sort(np.r_[widest, np.linspace(low, low * r.uniform(2, 2.2), 80)])]
    gap, aside = r.uniform(-.5, .5), r.uniform(-3, 3)
    thigh = wide(low) / 2 - gap
    legs = [[(s * (thigh + gap), thigh * k, thigh * k, z) for z, k in ((0, .5), (low / 2, .7), (low, 1))] for s in (1, -1)]
    arms = [[(s * (size * 1.6 + 5), 4, 4, z) for z in (low - 5, low * 1.6)] for s in (1, -1)]
    head = [(0, 8, 10, z) for z in (low * 2.2, low * 2.3)]
    tips = [[(s * (size * 1.6 + 12), 1, 1, z) for z in (top - 3 * BAND, top + BAND)] for s in (1, -1)]      # labelled as trunk, as on some bodies
    V, F, lab, at = [], [], [], 0
    for rings, mark in ((trunk, 0), (legs[0], 4), (legs[1], 5), (arms[0], 2), (arms[1], 3), (head, 1), (tips[0], 0), (tips[1], 0)):
        v, f = tube([(x + aside, a, b, z) for x, a, b, z in rings], ROUND if mark else HOLLOW)
        V, F, lab, at = V + [v], F + [f + at], lab + [np.full(len(v), mark)], at + len(v)
    return np.concatenate(V) / 100, np.concatenate(F), np.concatenate(lab), low


def command(seed, pattern, now, told, parts, above):
    """the command line on the same trousers and body"""
    with tempfile.TemporaryDirectory() as at:
        src, out = os.path.join(at, "a.json"), os.path.join(at, "b.json")
        with open(src, "w", encoding="utf-8") as f:
            json.dump(pattern, f)
        np.savez(os.path.join(at, "fitted.npz"), **dict(zip(("V", "F", "lab"), parts)))
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            W.main(src, at, str(above), out)
        with open(out, encoding="utf-8") as f:
            wrote = json.load(f)
    assert np.isclose(W.garment(wrote), W.garment(now)), (seed, "another waist written")
    word = "taken in" if told > 0 else "too small"
    assert f" {abs(told):.1f} {word}" in said.getvalue(), (seed, told, said.getvalue())


def check(seed, r):
    pattern, _ = T.trousers(r)
    has, spare, above = W.garment(pattern), float(r.uniform(-6, 4)), float(r.uniform(8, 24))
    V, F, lab, low = body(r, has - spare, above)
    now = copy.deepcopy(pattern)
    told = W.fit(now, W.trunk(V, F, lab), above)
    assert abs(W.crotch(W.trunk(V, F, lab)) - low) < .05, (seed, "the crotch is", W.crotch(W.trunk(V, F, lab)), "not", low)
    assert abs(told - spare) < .15, (seed, "told", told, "for", spare)
    if told > 0:
        assert abs(has - W.garment(now) - told) < .03, (seed, "told", told, "and took in", has - W.garment(now))
        assert abs(W.garment(now) - (has - spare)) < .2, (seed, "waist", W.garment(now), "on a body", has - spare)
    else:
        assert now == pattern, (seed, "too small, and changed")
    wrong = r.choice([.2, 60, -5, np.nan])
    try:
        W.fit(copy.deepcopy(pattern), W.trunk(V, F, lab), wrong)
    except SystemExit:
        wrong = None
    assert wrong is None, (seed, "taken for a height", wrong)
    try:
        W.crotch(W.trunk(V[F.ravel()], np.arange(F.size).reshape(-1, 3), lab[F.ravel()]))
        raise AssertionError((seed, "a body in loose triangles taken"))
    except SystemExit:
        pass
    if seed[1] < 12:
        command(seed, pattern, now, told, (V, F, lab), above)
    other = copy.deepcopy(pattern)
    arm = np.isin(lab, W.ARMS)
    W.fit(other, W.trunk(V + [0, 0, .4] + arm[:, None] * [.05, 0, 0], F, lab), above)
    assert abs(W.garment(other) - W.garment(now)) < .05, (seed, "another place, another waist")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for k in range(60):
        check((seed, k), np.random.default_rng((seed, k)))
    print("ok 60 pairs of trousers on 60 bodies")
