"""gathers.py, trims.py and trouser_trim.py on random bands, hems, cords and legs made here.
  (1) gathers: the cloth's length along them is the cut width, for any elastic (within 15 %: they wander); none without spare cloth, none far under the band
  (2) hem: one layer higher up to its stitches, nothing above them; the stitches are darker than the cloth between them
  (3) things: a cord drawn on a panel is found with its place, width and colour; a short one, a hair, a patch and one beside the cloth are not; a pocket's
      binding goes on into the side seam, a cord does not; nap: as much of the light as was said
  (4) tape: closed, its volume and width right, its outside out; worn: it stands on the cloth's outer side, touching it, on either leg, and over its folds
  (5) relief: each panel has its own band and hem, at its own top and bottom, whatever its place in the picture; tapes: all in one piece, on their panels
Planted faults that must fail: see FAULTS. python drape/test_trouser_trim.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from scipy import ndimage as nd

FAULT = os.environ.pop("FAULT", "")
import gathers as G
import trims as T
import trouser_trim as P
from check_cloth import FINE

FAULTS = {
    "deep": (G, "np.interp(1 / ratio,", "np.interp(2 - ratio,"),
    "flat": (G, "u * ratio / PITCH", "u / PITCH"),
    "run": (G, "np.exp(-np.clip(y - tall, 0, None) / RUN)", "1"),
    "above": (G, "np.clip((tall - up) / .1 + .5, 0, 1)", "1"),
    "solid": (G, "u % STITCH[0] < STITCH[1]", "u > -1e9"),
    "short": (T, "len(piece) < LONG * fine", "False"),
    "hair": (T, "np.median(wide) < THIN * fine", "False"),
    "patch": (T, "len(piece) < 3 * np.median(wide)", "False"),
    "beside": (T, "< BESIDE", "< 1e9"),
    "corner": (T, "(cols.start + middle[at])", "middle[at]"),
    "twice": (T, "half=np.median(wide) / 2 / fine", "half=np.median(wide) / fine"),
    "open": (T, "np.c_[0 * fan, fan, fan + 1], ", ""),
    "inside": (T, "> 0 else F[:, ::-1]", "< 0 else F[:, ::-1]"),
    "sunk": (T, " + thick)[:, None]", ")[:, None]"),
    "below": (T, "> BELOW", "> 1e9"),
    "folds": (T, "np.maximum(((at[:, :3] - P) * out).sum(1), 0)", "np.zeros(len(P))"),
    "apart": (T, "    if len(at) < 2:\n        return None\n", ""),
    "leg": (P, "np.sign((N[q] * (V[q] - V[J[\"pid\"] // 2 == k // 2].mean(0))).sum())", "1"),
    "columns": (P, "np.s_[:, int(from_):ends[k]]", "np.s_[:, :ends[k] - int(from_)]"),
    "top": (P, "gathers.band(x + over, top - y + down", "gathers.band(x + over, down"),
    "bottom": (P, "over, y - down - low", "over, y - down"),
    "metres": (P, 'float(J["hem"]) * 100', 'float(J["hem"])'),
    "always": (P, "        if tall:\n", "        if True:\n"),
    "count": (P, "F + n for (_, F)", "F for (_, F)"),
    "hang": (T, "(outward * (more[:, 0] - middle) > 0)", "True"),
    "bent": (T, "np.polyfit(path[:, 1], path[:, 0], 2)", "np.polyfit(path[:, 1], path[:, 0], 1)"),
    "bald": (G, "spots * much", "0 * spots"),
    "tops": (P, "V[q] + out * nd.map_coordinates(tops, at, order=1)[:, None] / 100", "V[q]"),
    "seam": (P, "UV[:, 0] - corner[k]", "UV[:, 0]"),
    "fronts": (P, "if not J[\"back\"][J[\"pid\"] == k].any()", ""),
    "inward": (P, "at[:2] - round_", "round_ - at[:2]"),
    "ground": (T, "    middle[:, 2] = np.maximum(middle[:, 2], .8 * fat)\n", ""),
    "square": (G, "np.where((side > 0) & (under > 0), ", "np.where(side > 1e9, "),
    "mouth": (G, " * np.clip((y - top) / .08, 0, 1) - PULL", " - PULL"),
    "unsewn": (G, "1) - PULL * stitch", "1)"),
}
if FAULT:
    module, a, b = FAULTS[FAULT]
    text = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), module.__file__, "exec"), module.__dict__)


def gathered(rng):
    tall, ratio = rng.uniform(2.5, 5), rng.uniform(.55, .95)
    y, u = np.mgrid[0:14 * FINE, 0:70 * FINE] / FINE
    high, shade = G.band(u, y, tall, ratio, FINE, rng)
    row = high[int(tall * .3 * FINE)]
    long = np.hypot(np.diff(row), ratio / FINE).sum() / (u.shape[1] / FINE)
    assert abs(long - 1) < .15, (ratio, "a gathered band is not as long as its cloth", long)
    peaks = ((row[1:-1] > row[:-2]) & (row[1:-1] > row[2:])).sum() / (70 * ratio)
    assert .7 < peaks * G.PITCH < 1.4, ("gathers a cm worn", peaks)
    assert np.abs(high[-FINE:]).max() < .02 and np.abs(shade[-FINE:] - 1).max() < .05, "gathers down the leg"
    assert 0 < shade.min() and shade.max() <= 1
    none = G.band(u, y, tall, 1, FINE, rng)[0]
    assert np.ptp(none[int(tall * .3 * FINE)]) < .001, "cloth without spare is gathered"


def hemmed(rng):
    tall = rng.uniform(1, 5)
    up, u = np.mgrid[0:9 * FINE, 0:20 * FINE] / FINE
    high, shade = G.hem(u, up, tall)
    assert np.allclose(high[int(.4 * tall * FINE)], G.LAYER) and np.abs(high[int((tall + .6) * FINE):]).max() < 1e-3, "a hem is one layer more"
    row = shade[int(round((tall - .15) * FINE))]
    assert row.max() - row.min() > .1 and .4 < (row < row.mean()).mean() < .8, "stitches and what is between them"


def drawn(rng):
    """a panel's picture with one cord, and what must not be found"""
    corner = rng.uniform(-9, 9, 2)
    on, shown = np.zeros((40 * FINE, 30 * FINE), bool), np.full((40 * FINE, 30 * FINE, 3), 180.)
    at, half, tall, down = rng.uniform(4, 8), rng.uniform(.25, .6), rng.uniform(9, 25), rng.uniform(2, 10)
    y, x = np.mgrid[0:on.shape[0], 0:on.shape[1]] / FINE
    middle = at + 1.5 * np.sin(y / 8)
    cord = (np.abs(x - middle) < half) & (y > down) & (y < down + tall)
    colour = rng.uniform(5, 90, 3)
    on |= cord
    shown[cord] = colour
    kind = rng.integers(5)
    wrong = [(np.abs(x - 14) < .4) & (y > 3) & (y < 3 + T.LONG - .5), (np.abs(x - 14) < .1) & (y > 3) & (y < 25), (np.abs(x - 15) < 3) & (y > 3) & (y < 14),
             (np.abs(x - 27) < .4) & (y > 3) & (y < 25), (np.abs(x - 14) < .4) & (y > T.BELOW + 1) & (y < 25)][kind]
    on |= wrong
    UV = np.stack(np.meshgrid(np.arange(0, 22, .8), np.arange(0, 40, .8)), 2).reshape(-1, 2) * [1, -1] + corner
    got = T.things(on, shown, FINE, corner, UV, 1)
    assert len(got) == 1, (["short", "hair", "patch", "beside the cloth", "far below the waist"][kind], "taken for a cord, or none found", len(got))
    path = got[0]["path"]
    true = corner[0] + at + 1.5 * np.sin((corner[1] - path[:, 1]) / 8)
    assert np.abs(path[:, 0] - true).max() < .2 and abs(np.ptp(path[:, 1]) - tall) < .3, "the cord lies elsewhere"
    assert abs(got[0]["half"] - half) < .1 and np.allclose(got[0]["colour"] * 255, colour, atol=1), "its width or its colour"


def caught_in_seam(rng):
    """a bowed binding beside the side seam goes on into it at both ends; one far from it, and one beside the other edge, end where they end"""
    side, bow = rng.choice([-1, 1]), rng.uniform(.04, .07)
    UV = np.stack(np.meshgrid(np.arange(0, 30.1, .8), np.arange(0, 60, .8)), 2).reshape(-1, 2) * [side, 1]
    y = np.arange(-6, 6, T.STEP)
    for far, reaches in ((3, True), (15, False), (27, False)):      # cm in from the side seam, where the bow is deepest
        path = np.c_[side * (30 - far + (bow if far < 20 else -bow) * y ** 2), 40 - y]
        got = T.into_seam(path, UV, side)
        deep = 30 - side * got[[0, -1], 0]
        assert (np.abs(deep) < 1).all() if reaches else len(got) == len(path), (far, "a binding and the side seam", deep)
        assert np.abs(np.diff(got, axis=0)).max() < .3 and all(np.abs(got - p).sum(1).min() < 1e-9 for p in path), "the path itself is changed"


def napped(rng):
    """as much of the light as was said at each size, none without"""
    sizes = [(.06, .12, rng.uniform(.03, .08)), (.3, .6, rng.uniform(.03, .08))]
    got = G.nap((40 * FINE, 40 * FINE), FINE, sizes)
    for low, high, much in sizes:
        band = nd.gaussian_filter(got, low * FINE) - nd.gaussian_filter(got, high * FINE)
        assert .25 < band.std() / much < 1.2, ("the nap", low, band.std(), much)
    assert abs(got.mean() - 1) < .01 and (G.nap((50, 50), FINE, []) == 1).all()


def closed(rng):
    t = np.linspace(0, 1, 80)[:, None]
    path = np.hstack([.03 * np.sin(3 * t), .02 * t ** 2, -.2 * t])
    half, thick = rng.uniform(.002, .006), rng.uniform(.0005, .0015)
    V, F = T.tape(path, np.tile([0, -1., 0], (80, 1)), half, thick)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all(), "a tape with a hole"
    a = V[F] - path.mean(0)
    volume = np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])).sum() / 6
    long = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    assert .8 < volume / (4 * half * thick * long) < 1.05, "its volume, or inside out"


def leg(rng):
    """a job of four panels: two tubes a side each, cut 20 cm wide at different heights; the picture's layout as check_laid.py makes it"""
    V, UV, pid, F, layout, n, col = [], [], [], [], [], 0, 0
    hem = rng.uniform(.01, .05)
    for k in range(4):
        low, tall, left = rng.uniform(-60, 60), 60, -30 + 7 * k
        u, v = np.meshgrid(np.linspace(0, 20, 26), np.linspace(0, tall, 70))
        a = np.pi * u.ravel() / 20 + np.pi * (k % 2)
        V.append(np.c_[.2 * (k // 2 * 2 - 1) + .045 * np.cos(a), .045 * np.sin(a), v.ravel() / 100])
        UV.append(np.c_[left + u.ravel(), low + v.ravel()])
        i = np.arange(26 * 70).reshape(70, 26)
        p, q, r, s = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        T_ = np.r_[np.c_[p, q, r], np.c_[p, r, s]]
        F.append((T_ if rng.random() < .5 else T_[:, ::-1]) + n)
        pid.append(np.full(len(a), k))
        above = rng.uniform(.5, 4)      # cm of the picture over this panel
        layout.append((col, left - 1, low + tall + above, left + 20 * (k % 2 == 0)))
        n, col = n + len(a), col + 22 * FINE
    J = dict(UV=np.concatenate(UV) / 100, pid=np.concatenate(pid), F=np.concatenate(F), hem=hem, back=np.concatenate(pid) % 2 == 1)
    return J, np.concatenate(V), np.array(layout, float), (66 * FINE, col)


def folded(rng):
    """on cloth in narrow folds a tape lies on their tops: its middle is in none, and off none"""
    deep, wide = rng.uniform(.1, .3), rng.uniform(1.5, 3)      # cm
    x, y = (g.ravel() for g in np.meshgrid(np.arange(0, 6, .25), np.arange(0, 30, .25)))
    V = np.c_[x, deep * np.sin(2 * np.pi * y / wide), y] / 100
    slope = -deep * 2 * np.pi / wide * np.cos(2 * np.pi * y / wide)
    N = np.c_[0 * x, np.ones(len(x)), slope]
    path = np.c_[np.full(250, 3.), np.arange(250) * T.STEP + 2]
    P_, _ = T.worn(dict(path=path, half=.4), np.c_[x, y], V, N / np.linalg.norm(N, axis=1, keepdims=True))
    low = P_.reshape(-1, T.AROUND, 3).mean(1)
    gap = low[:, 1] * 100 - deep * np.sin(2 * np.pi * low[:, 2] * 100 / wide)
    assert gap.min() > .02 and low[:, 1].max() * 100 < deep + .35, ("in a fold or far over it", gap.min(), low[:, 1].max() * 100)


def dressed(rng):
    J, V, layout, shape = leg(rng)
    ratio = P.width_worn(V[J["pid"] == 0], J["UV"][J["pid"] == 0] * 100)
    assert np.isclose(ratio, .045 * np.pi / .2, rtol=.01), "how narrow it is worn"
    tall = 3.5
    for band in (tall, 0):
        high = P.relief(J, V, layout, shape, band)[0]
        for k in range(4):
            own = high[:, k * 22 * FINE + 2 * FINE:(k + 1) * 22 * FINE - 2 * FINE]
            above = layout[k, 2] - J["UV"][J["pid"] == k, 1].max() * 100
            waist, foot = own[int((above + .2) * FINE):int((above + tall) * FINE)], own[int((above + 60 - J["hem"] * 50) * FINE)]
            leg_ = own[int((above + 19) * FINE):50 * FINE]
            assert (waist.std(1).min() > .03) == bool(band), ("gathers at the waist", k, band, waist.std())
            assert np.abs(leg_).max() < .01 and abs(foot.mean() - G.LAYER) < .01, ("the hem's layer", k, foot.mean())
    taped(rng, J, V, layout, shape)


def taped(rng, J, V, layout, shape):
    UV, paths, panels = J["UV"] * 100, [], rng.permutation(4)[:3]
    for k in panels:
        q = UV[J["pid"] == k]
        y = np.arange(q[:, 1].min() + 10, q[:, 1].min() + 40, T.STEP)
        paths.append(np.c_[q[:, 0].min() + 8 + np.sin(y / 9), y])
    lost = [np.array([[500., 500], [500, 501], [500, 502]])]      # off the cloth
    made = dict(tape_panel=[*panels, 0], tape_half=np.full(4, .4), tape_colour=np.full((4, 3), .2), tape_of=np.repeat(range(4), [*map(len, paths), 3]),
                tape_path=np.concatenate(paths + lost))
    made |= dict(cord=False, nap=[], layout=layout)
    flat = np.zeros(shape)
    W, F, colour = P.tapes(J, V, made, flat)
    assert F.max() == len(W) - 1 and len(np.unique(F)) == len(W) and np.allclose(colour, .2), "the pieces are not joined to one"
    each = np.split(W, 3)
    for k, piece in zip(panels, each):
        axis = np.array([.2 * (k // 2 * 2 - 1), 0])
        off = np.linalg.norm(piece[:, :2] - axis, axis=1) * 100 - 4.5
        assert -.03 < off.min() and .15 < off.max() < .45, ("a tape is in the cloth or off it", k, off.min(), off.max())
        side = (piece[:, 1] > 0).mean()
        assert side > .95 if k % 2 == 0 else side < .05, ("a tape is on another panel", k)
    raised = P.tapes(J, V, made, flat + 1.)[0]
    assert np.allclose(np.linalg.norm(raised - W, axis=1), .01, atol=5e-4), "a tape does not lie on what stands out of the cloth"
    assert P.tapes(J, V, dict(made, tape_panel=[]), flat) is None
    corded(P.tapes(J, V, dict(made, tape_panel=[], tape_colour=np.zeros((0, 3)), cord=True), flat), V)


def corded(got, V):
    """a loop hangs from the side seam of each leg's hem, out of the leg, and not through the ground"""
    W, F, colour = got
    assert F.max() == len(W) - 1 and np.allclose(colour, P.BLACK) and W[:, 2].min() > -1e-4
    for side in (-1, 1):
        own = W[W[:, 0] * side > 0]
        off = np.linalg.norm(own[:, :2] - [.2 * side, 0], axis=1) * 100 - 4.5
        assert len(own) == len(W) // 2 == sum(len(P_) for P_, _ in T.loop(np.zeros(3), [1, 0, 0])), ("loops a leg", side)
        assert -.3 < off.min() < 1 and 4 < off.max() < 6.5, ("the loop of a hem's cord", side, off.min(), off.max())
        assert np.abs(own[:, 1]).max() < .02, ("it hangs from another place than the side seam", np.abs(own[:, 1]).max())


def hung(rng):
    """from any height a loop hangs as long, and lies down on the ground where that is nearer"""
    for high in (0, rng.uniform(.005, .03), .2):
        parts = T.loop(np.array([0, 0, high]), [1, 0, 0])
        low = min(P_[:, 2].min() for P_, _ in parts)
        assert low > -1e-4 and (high < .1 or abs(high - low - T.LOOP[0]) < .004), ("a loop in the ground, or not hanging", high, low)


def pocketed(rng):
    """a layer more in its box and none beside it; its corners round below, its mouth not stitched to the cloth"""
    left, top, r = rng.uniform(3, 8), rng.uniform(3, 8), rng.uniform(1.5, 4)
    wide, tall = rng.uniform(9, 15), rng.uniform(9, 14)
    y, x = np.mgrid[0:25 * FINE, 0:26 * FINE] / FINE
    high, shade = G.patch(x, y, (left, left + wide, top, top + tall, r))
    at = lambda c, d: (int(round(d * FINE)), int(round(c * FINE)))
    assert np.isclose(high[at(left + wide / 2, top + tall / 2)], 2 * G.LAYER) and np.isclose(high[at(left + .7, top + .3)], 2 * G.LAYER, atol=.02)
    outside = (left - 1, top + 3), (left + wide + 1, top + 3), (left + wide / 2, top - 1), \
        (left + wide / 2, top + tall + 1), (left + .2 * r, top + tall - .1 * r)
    for c, d in outside:
        assert abs(high[at(c, d)]) < .01, ("a pocket beside its box", c - left, d - top)
    seam = high[at(left + .35, top + tall / 2)], high[at(left + wide / 2, top + tall - .35)]
    assert max(seam) < 2 * G.LAYER - .03 and shade.min() > .2 and shade.max() <= 1, "no stitches round it"


def main(seed):
    rng = np.random.default_rng(seed)
    for _ in range(6):
        gathered(rng)
        hemmed(rng)
        closed(rng)
        folded(rng)
        pocketed(rng)
        caught_in_seam(rng)
        hung(rng)
    napped(rng)
    for _ in range(10):
        drawn(rng)
    for _ in range(2):
        dressed(rng)
    print("ok gathers, hems, cords and tapes")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
