"""waist_place.py on random bodies whose slices are known: an oval trunk with its widest place at the hip, or at the crotch, or a dip over the hip and a
belly over the dip, or wider all the way from the hip to the belly, narrow above and wider again at the ribs, on two legs apart or touching, up to 8
cm to one side, with arms and a head (test_waist_fit.py's).
  (1) no higher than the crotch seam reaches, the band is worn at the lowest place no rounder than it that has a rounder one under it (none so small:
      at the narrowest of those and of 12 cm over the crotch). A place is as round as the body at the band's upper edge for an elastic, else at its
      widest within the band's 3 cm. Found here from the drawn slices alone
  (2) a seam that does not reach 12 cm over the crotch is refused, and so is a pattern that brings a height of its own
  (3) the same body standing higher, or with its arms elsewhere, wears it at the same place
  (4) trousers as sold, fitted: the waist comes out as long as the body is round within its 3 cm where it is worn, the amount told is what went, and
      fitted again they stay as they are; too small ones and elastic ones are not changed. The command writes the same pattern and says the same
  (5) the way through the legs is as long as drawn, in the middle between them though one thigh is thicker
Planted faults that must fail: FAULT=rise (the seam not heeded), long, less (heeded 1 cm wrong), high (the highest place that fits), rib (with no
place small enough, as high as it goes), under (a place under the hip taken), belly (only what is over the widest place of all: nothing in the dip
under a belly), half (the opening at the top counted as cloth), aside (the way through measured at 0, not between the legs), short (a seam too short
not refused), barrel (no place without one that holds the band), edge (a stiff band measured at its upper edge only), above (a height in the pattern
not refused), start (looked for from 4 cm higher up), lower (taken in for 3 cm lower than it is worn), gum (an elastic taken in too), untold (a
waist too small told as taken in). Run: python drape/test_waist_place.py <seed>, and <seed> fitted for
(4), which lower, gum, untold, sign and bare (a number
said wrong) and hair (the highest place refused for a rounding) are for"""
import contextlib
import copy
import io
import json
import os
import pathlib
import re
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")      # not the other tests' to read
import test_waist_fit as made
import trouser_edges
import waist_fit
import waist_place as W

if FAULT:
    swap = {
        "rise": ("z) <= rise for", "z) <= max(rise, 999) for"),
        "high": ("np.argmax(fits) if", "np.nonzero(fits)[0][-1] if"),
        "rib": ("np.where(held, girth, np.inf).argmin()", "np.nonzero(held)[0][-1]"),
        "under": ("girth + HELD\n", "0\n"),
        "belly": ("np.maximum.accumulate(girth) > girth + HELD", "np.arange(len(tops)) > girth.argmax()"),
        "half": (" - np.ptp(ends[1][:, 0])", ""),
        "edge": ("round(deep / STEP)", "0"),
        "above": ('"above_cm" in gum', "False"),
        "lower": ("waist_fit.fit(pattern, body, over)", "waist_fit.fit(pattern, body, over - 3)"),
        "gum": ('None if pattern.get("elastic") else waist', "waist"),
        "untold": ("if spare >= 0 else", "if True else"),
        "sign": ('{-spare:.1f} cm too', "{spare:.1f} cm too"),
        "hair": ("np.clip(z - waist_fit.crotch(body), *waist_fit.WORN)", "z - waist_fit.crotch(body)"),
        "bare": ("{over + waist_fit.crotch(body):.1f}", "{over:.1f}"),
        "start": ("np.arange(waist_fit.WORN[0],", "np.arange(waist_fit.WORN[0] + 4,"),
        "aside": ("    x = (left[:, :, 0].max() + right[:, :, 0].min()) / 2", "    x = 0"),
        "long": ("z) <= rise for", "z) <= rise + 1 for"),
        "less": ("z) <= rise for", "z) <= rise - 1 for"),
        "short": ("    if not len(tops) or tops[-1] < crotch + UNDER:", "    if False:"),
        "barrel": ("    held[np.argmax(tops >= crotch + UNDER)] = True", "    pass"),
    }[FAULT]
    text = pathlib.Path(W.__file__).read_text(encoding="utf-8")
    assert text.count(swap[0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*swap), W.__file__, "exec"), W.__dict__)

LOWEST, HIGHEST = 5, 40      # cm over the crotch, not the code's: a wrong one there must show
NEAR = .7      # cm: the code goes in steps of half a centimetre


def shape(r, barrel):
    """how wide the trunk is at so many cm over the crotch, 1 at its widest; the heights where it turns"""
    if barrel:      # wider all the way from the hip to the belly
        return [0, 6, r.uniform(20, 26), r.uniform(36, 40), 45, 90], [.8, r.uniform(.84, .9), 1, r.uniform(.8, .95), .96, .9]
    if r.random() < .5:      # a hip, a dip and a belly
        return [0, 6, r.uniform(10, 14), r.uniform(19, 24), r.uniform(31, 37), 45, 90], [.85, .9, r.uniform(.7, .84), 1, r.uniform(.72, .9), .95, .9]
    if r.random() < .3:      # narrower all the way up from the crotch
        return [0, 3, r.uniform(26, 34), 45, 90], [.98, 1, r.uniform(.68, .85), .95, .9]
    wide, narrow = r.uniform(8, 20), r.uniform(26, 34)
    knots = [0, wide, narrow, 45, 90]
    return knots, [r.uniform(.8, .92), 1, r.uniform(.68, .9), r.uniform(.92, .99), .9]


def body(r, barrel):
    """-> V in metres, F, labels, crotch, (half width, half depth) at a height over the crotch"""
    low, size, flat, aside = r.uniform(65, 85), r.uniform(14, 22), r.uniform(.6, .85), r.uniform(-8, 8)
    knots, k = shape(r, barrel)

    def half(z):
        a = size * np.interp(z, knots, k)
        return a, a * flat
    half.turns = np.array(knots)
    half.round_ = made.tape(made.ROUND * [1, flat])      # all its slices have one shape
    trunk = [(0, *half(z), low + z) for z in np.sort(np.r_[knots[1:-1], np.linspace(0, low * 1.1, 80)])]
    gap, wide = r.uniform(0, .5), half(0)[0]
    half.off = r.uniform(-.2, .2) * wide      # where the legs meet
    legs = []
    for s in (1, -1):
        thigh = (wide - s * half.off) / 2 - gap
        legs.append([(half.off + s * (thigh + gap), thigh * q, thigh * q, z) for z, q in ((0, .5), (low / 2, .7), (low, 1))])
    arms = [[(s * (size * 1.6 + 5), 4, 4, z) for z in (low - 5, low * 1.6)] for s in (1, -1)]
    V, F, lab, at = [], [], [], 0
    for rings, mark in ((trunk, 0), (legs[0], 4), (legs[1], 5), (arms[0], 2), (arms[1], 3), ([(0, 8, 10, z) for z in (low * 2.2, low * 2.3)], 1)):
        v, f = made.tube([(x + aside, a, b, z) for x, a, b, z in rings])
        V, F, lab, at = V + [v], F + [f + at], lab + [np.full(len(v), mark)], at + len(v)
    return np.concatenate(V) / 100, np.concatenate(F), np.concatenate(lab), low, half


def way(half, top):
    """cm through the legs, from the drawn slices: only where the outline turns, for points in one line lead the tape astray"""
    z = np.r_[half.turns[half.turns < top - 1e-6], top]
    y = half(z)[1] * np.sqrt(1 - (half.off / half(z)[0]) ** 2)      # the depth of an oval, off its middle
    return made.tape(np.r_[np.c_[y, z], np.c_[-y, z]]) - 2 * y[-1]


def wanted(half, band, deep, rise):
    """cm over the crotch"""
    zs = np.arange(LOWEST, HIGHEST + .01, .1)
    zs = zs[[way(half, z) <= rise for z in zs]]
    girth, widest, over = [half.round_ * max(half(z - d)[0] for d in np.arange(0, deep + .01, .1)) for z in zs], 0, []
    for i, g in enumerate(girth):
        widest = max(widest, g)
        if g < widest - 1:
            over.append(i)
    return zs[next((i for i in over if girth[i] <= band), min([*over, 70], key=girth.__getitem__))]      # 70: 12 cm


def limit(seed, r, trunk, half, low):
    """a band nothing is small enough for goes as high as its seam lets it where the body only gets narrower: to the last half centimetre, no further"""
    top = half.turns[-3] - r.uniform(.5, 2)
    if half(top)[0] < min(half(z)[0] for z in np.arange(LOWEST, top - .5, .5)):
        short = top - (W.place(trunk, 1, 0, way(half, top))[0] - low)
        assert -.02 < short < .52, (seed, "with a seam up to", top, "worn", short, "cm lower")


def check(seed, r):
    V, F, lab, low, half = body(r, seed[1] < 3)      # three of the 14 widen all the way up to the belly
    trunk = waist_fit.trunk(V, F, lab)
    round_ = [half.round_ * half(z)[0] for z in np.arange(LOWEST, HIGHEST, 1)]
    band, deep = r.uniform(min(round_) * .92, max(round_) * 1.05), r.choice([0, 3])
    rise = way(half, r.uniform(13, 44))
    parts = waist_fit.crotch(trunk)
    lines = W.middle(trunk, parts)
    for z in (8, 25):
        long = W.through(lines, parts, low + z)
        assert abs(long - way(half, z)) < .1, (seed, "the way through is", long, "not", way(half, z))
    want = [wanted(half, band + b, deep, rise + s) for b in (-.3, 0, .3) for s in (-1, 0, 1)]      # all one, but where a hair decides between two places
    z, there = W.place(trunk, band, deep, rise)
    got = z - low
    real = half.round_ * max(half(got - d)[0] for d in np.arange(0, deep + .01, .1))
    assert abs(there - real) < .3, (seed, "told", there, "round, and it is", real)
    assert min(abs(got - w) for w in want) < NEAR, (seed, "worn at", got, "not", want)
    try:
        W.place(trunk, band, deep, way(half, r.uniform(LOWEST - 1, 11.4)))
        raise AssertionError((seed, "a seam too short was not refused"))
    except SystemExit:
        pass
    limit(seed, r, trunk, half, low)
    arm = np.isin(lab, waist_fit.ARMS)
    again = W.place(waist_fit.trunk(V + [0, 0, .4] + arm[:, None] * [.05, 0, 0], F, lab), band, deep, rise)[0] - low
    assert abs(again - got) < .02, (seed, "another place to stand, another height")


def patterns(r):
    """what a pattern's band is: an elastic's own length, gripping to its edge; a waist without one, as one; no height of its own"""
    pattern, _ = made.T.trousers(r)
    assert W.waistband(pattern) == (waist_fit.garment(pattern), 3), "a waist without elastic"
    pattern["elastic"] = dict(round_cm=61, deep_cm=4)
    assert W.waistband(pattern) == (61, 0), "an elastic waist"
    pattern["elastic"]["above_cm"] = 12
    try:
        W.waistband(pattern)
    except SystemExit:
        return
    raise AssertionError("a pattern with a height of its own was not refused")


def command(pattern, V, F, lab):
    """the command line on the same trousers and body: (the pattern it wrote, the numbers it said, what it said)"""
    with tempfile.TemporaryDirectory() as d:
        np.savez(d + "/fitted.npz", V=V, F=F, lab=lab)
        with open(d + "/sold.json", "w", encoding="utf-8") as f:
            json.dump(pattern, f)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            W.main(d + "/sold.json", d, d + "/worn.json")
        with open(d + "/worn.json", encoding="utf-8") as f:
            return json.load(f), [float(x) for x in re.findall(r"-?[0-9]+\.[0-9]", said.getvalue())], said.getvalue()


def fitted(seed, r):
    """trousers of a waist up to 5 cm too large, or too small, on a body; -> "large", "small", or None: their seam does not reach"""
    V, F, lab, low, half = body(r, False)
    trunk = waist_fit.trunk(V, F, lab)
    pattern, _ = made.T.trousers(r)
    narrow = min(half.round_ * half(z)[0] for z in np.arange(12, 35))
    size = (narrow + r.uniform(-5, 9)) / waist_fit.garment(pattern)
    for q in pattern["panels"].values():
        q["vertices"] = (np.array(q["vertices"], float) * size).tolist()
    if trouser_edges.rise(pattern) < way(half, 14):
        return None
    sold, gum = copy.deepcopy(pattern), dict(copy.deepcopy(pattern), elastic=dict(round_cm=narrow, deep_cm=4))
    was = waist_fit.garment(pattern)
    over, there, spare = W.fit(pattern, trunk)
    now, real = waist_fit.garment(pattern), half.round_ * max(half(over - d)[0] for d in np.arange(0, 3.01, .1))
    assert abs(there - real) < .3 and abs(was - spare - real) < .4, (seed, "told", spare, "of", was, "on", real)
    small = was < real      # where it is worn: a short seam stops where the body is rounder
    if abs(was - real) < .5:
        return None
    if small:
        assert spare < 0 and pattern == sold, (seed, "too small, and changed")
    else:
        assert spare > 0 and abs(now - real) < .4, (seed, "the waist is", now, "on a body", real)
        assert abs(W.fit(copy.deepcopy(pattern), trunk)[0] - over) < NEAR, (seed, "fitted again, worn elsewhere")
    written, told, said = command(sold, V, F, lab)
    assert abs(waist_fit.garment(written) - now) < .01 and ("too small" in said) == small and ("taken in" in said) != small, (seed, said)
    assert np.allclose(told, [low + over, over, there, abs(spare)], atol=.12), (seed, said, "and it is", low + over, over, there, spare)
    before = copy.deepcopy(gum)
    assert W.fit(gum, trunk)[2] is None and gum == before, (seed, "an elastic was taken in")
    if seed[1] < 4:
        written, told, said = command(before, V, F, lab)
        assert written == before and "an elastic" in said and len(told) == 3, (seed, said)
    return "small" if small else "large"


def highest(r):
    """a band at the highest place there is, 40 cm over the crotch, over crotches of any height"""
    pattern, _ = made.T.trousers(r)
    real = W.place, waist_fit.crotch, waist_fit.around
    try:
        waist_fit.around = lambda body, top: 200
        for low in r.uniform(60, 95, 300):
            waist_fit.crotch, W.place = lambda body: low, lambda *a: (low + HIGHEST, 200)
            over, _, spare = W.fit(pattern, None)
            assert abs(over - HIGHEST) < 1e-6 and spare < 0, (low, over, spare)
    finally:
        W.place, waist_fit.crotch, waist_fit.around = real


def all_fitted(seed):
    """until three pairs too large and two too small have been worn"""
    highest(np.random.default_rng(seed))
    kinds = []
    for k in range(40):
        kinds.append(fitted((seed, k), np.random.default_rng((seed, 100 + k))))
        if kinds.count("large") >= 3 and kinds.count("small") >= 2:
            print("ok", len(kinds), "pairs of trousers tried on, 3 or more taken in, 2 or more too small")
            return
    raise AssertionError(("too few trousers to say anything", kinds))


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if "fitted" in sys.argv:
        all_fitted(seed)
        sys.exit()
    patterns(np.random.default_rng(seed))
    for k in range(14):
        check((seed, k), np.random.default_rng((seed, k)))
    print("ok 14 bodies, each band where the slices say")
