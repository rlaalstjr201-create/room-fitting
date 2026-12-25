"""ground_sheet.py on random pairs of legs with feet, apart, turned and of any thickness.
  (1) legs and ground are one surface: every edge has a face on each side but for the ground's rim and the open tops; every face of the flat ground looks up
  (2) lifted, the legs are the body's own, LIFT higher, over flat ground, the ankles drawn out evenly; down, they are the body's own;
      in the last pose the ground covers the feet
  (3) all this one foot ahead, wide and turned out, and with the legs almost touching, in float32 as in float64
  (4) it does not matter in which order the body's points come
Planted faults that must fail: FAULT=turn (an outline running the wrong way round), FAULT=lift (half as high), FAULT=foot (the feet left out),
FAULT=hole (ground inside the legs' holes), FAULT=round (float32 left as it is),
FAULT=ankle, fade, heel, unmoved (the ankle or the heel misplaced), FAULT=twist, tight, through (seed 0: hard stances), FAULT=touch
(outlines over the middle between close legs). Run: python drape/test_ground_sheet.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ground_sheet as G
from body_cross import crossings
from shoes_first import in_shoes

FAULTS = {"ankle": ("(1 - s) * (CUT + lift)", "(1 - s) * CUT"), "fade": ("high + s * shoe", "high + shoe"), "heel": ("+ .003)", "- .02)"),
          "unmoved": ("+= (away * w[:, None])[tube]", "+= 0"),
          "twist": ("(0, .1, .2, .35, .5, 1)", "(0, 1)"), "through": ("n == 0", "True"), "tight": ("apart >= 2 * APART", "True"),
          "turn": ("q if t > 0 else q[::-1]", "q if t < 0 else q[::-1]"), "lift": ("Q[~tube, 2] += lift", "Q[~tube, 2] += lift / 2"),
          "foot": ("s * shoe * grow", "s * shoe * grow / 2"), "round": ("np.asarray(V, float)", "V"), "touch": ("APART = .001", "APART = -.01"),
          "hole": ("T = T[~in_hole(X, T, holes)]", "T = T[in_hole(X, T, holes) < 2]")}
if FAULT := os.environ.get("FAULT", ""):
    text = pathlib.Path(G.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), G.__file__, "exec"), G.__dict__)


def leg(r, side):
    """a tube from the hip to the ground, drawn out in front below 9 cm, closed underneath"""
    k, z = 36, np.r_[np.linspace(.9, .2, 12), np.linspace(.18, .003, 22)]
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    thick, turn = r.uniform(.036, .05), side * r.uniform(0, .25)
    long = np.clip((.09 - z) / .05, 0, 1) * r.uniform(.12, .17)
    R = thick * (1 + np.clip(z - .1, 0, 1) * r.uniform(.3, .8))
    y = R[:, None] * np.sin(a)
    P = np.stack([R[:, None] * np.cos(a), np.where(y < 0, y * (1 + long / R)[:, None], y), np.repeat(z[:, None], k, 1)], 2).reshape(-1, 3)
    i = np.arange(len(z) * k).reshape(len(z), k)
    p, q, s, t = i[:-1].ravel(), i[1:].ravel(), np.roll(i[1:], -1, 1).ravel(), np.roll(i[:-1], -1, 1).ravel()
    F = np.r_[np.c_[p, q, s], np.c_[p, s, t], np.c_[np.full(k, len(P)), np.roll(i[-1], -1), i[-1]]]
    P = np.r_[P, [P[-k:].mean(0)]] @ np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    return P + [side * (R[0] + r.uniform(.03, .07)), r.uniform(-.02, .02), 0], F


def legs(seed, stance="", out=0):
    """(points, faces) of two legs; stance: "ahead" one foot 12 cm in front, "wide" 30 cm further apart and turned out by 30 degrees, "close" 4 mm apart;
    out: each foot turned out by so many degrees more"""
    r = np.random.default_rng(seed)
    (a, f), (b, g) = leg(r, 1), leg(r, -1)
    for p, t in ((a, np.radians(out)), (b, -np.radians(out))):      # about its own ankle
        mid = p[np.abs(p[:, 2] - .18) < .012, :2].mean(0)
        p[:, :2] = (p[:, :2] - mid) @ [[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]] + mid
    if stance == "ahead":
        b[:, 1] -= .12
    if stance == "wide":
        c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
        a, b = a @ [[c, s, 0], [-s, c, 0], [0, 0, 1]], b @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        a[:, 0] += .15
        b[:, 0] -= .15
    if stance == "close":      # at the cut; the feet turn out of each other's way
        low = [np.abs(p[:, 2] - G.CUT).argmin() for p in (a, b)]
        ring = [p[np.abs(p[:, 2] - p[i, 2]) < 1e-9, 0] for p, i in zip((a, b), low)]
        a[:, 0] += .002 - ring[0].min()
        b[:, 0] -= ring[1].max() + .002
    return np.r_[a, b], np.r_[f, g + len(a)]


def rims(F):
    """how many closed lines the edges with one face make, or None where they do not close"""
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    have = set(map(tuple, e.tolist()))
    assert len(have) == len(e), "two faces run along an edge the same way"
    nxt, n = {a: b for a, b in have if (b, a) not in have}, 0
    while nxt:
        a, n = next(iter(nxt)), n + 1
        while a in nxt:
            a = nxt.pop(a)
    return n


def hard():
    """feet turned far out, whose outlines are not whole as they come; legs closer than the ground between them needs"""
    for seed, out in ((5018, 30), (48652, 36.1), (95459, 38.7)):
        V, F = legs(seed, out=out)
        assert not G.surface(V, F)[4], "this stance is no longer a hard one"
        Q, E = G.poses(V, F)
        n = [len(crossings(q, E)[0]) for q in (*Q, in_shoes(Q))]      # in the photo's shoes, the widest, it showed first
        assert rims(E) == 3 and not any(n), f"feet turned out by {out}: {rims(E)} open lines, through itself {n}"
    must_refuse(*legs(13, "wide"), "through itself")
    V, F = legs(1, "close")
    V[V[:, 0] > 0, 0] -= .003
    must_refuse(V, F, "side by side")


def must_refuse(V, F, why):
    try:
        G.poses(V, F)
    except AssertionError as e:
        assert why in str(e), e
    else:
        raise AssertionError(f"passes, though it should be refused: {why}")


def main(seed):
    if seed == 0:
        hard()
    for stance in ("ahead", "wide", "close"):
        V, F = legs(seed, stance)
        Q, E = G.poses(V, F)
        assert rims(E) == 3, f"{stance}: {rims(E)} open lines"
        P, _, loops = G.cut_legs(V, F)
        even = next(e for e in G.EVEN if G.surface(V, F, e)[4])
        a, b = sorted((x[:, 0] for x in G.outlines(P, loops, V, even)), key=np.mean)
        for ring, loop in zip(G.outlines(P, loops, V, even), loops):
            to = np.linalg.norm(Q[1][:, None, :2] - ring[None], axis=2) + 9 * (np.abs(Q[1][:, None, 2]) > 1e-9)
            assert to.min(0).max() < 1e-9, f"{stance}: the ground does not begin at the legs' outlines"
            side = np.sign(ring[:, 0].mean())
            low = V[(V[:, 2] < .07) & (V[:, 0] * side > 0) & (V[:, 1] > P[loop, 1].min()), :2]
            if stance != "close":
                out = low[~Path(ring).contains_points(low)]
                far = np.linalg.norm(out[:, None] - ring[None], axis=2).min(1)      # the outline has a point every 9 degrees only
                assert (far < .012).all(), f"{stance}: the heel sticks {far.max() * 100:.1f} cm out of the trouser leg"
        assert a.max() < b.min(), f"{stance}: the legs' outlines on the ground overlap by {(a.max() - b.min()) * 1000:.1f} mm"
    V, F = legs(seed)
    n = len(G.cut_legs(V, F)[0])
    for x in np.random.default_rng(seed).uniform(-.05, .05, 40):      # in float32 the cut comes apart now and then only
        P, _, loops = G.cut_legs(np.float32(V + [0, x, 0]), F)
        assert len(P) == n and len(loops) == 2, f"in float32 the cut legs have {len(P)} points, in float64 {n}"
    (up, down, shod), E = G.poses(V, F)
    assert rims(E) == 3, f"{rims(E)} open lines; the two tops and the ground's rim are 3"
    body = down[:, 2] > G.CUT + 1e-9
    assert body.sum() == (V[:, 2] > G.CUT).sum(), "points of the legs lost"
    assert np.allclose(np.sort(down[body], 0), np.sort(V[V[:, 2] > G.CUT], 0), atol=1e-7), "the legs moved"
    assert np.allclose(up[body], down[body] + [0, 0, G.LIFT]) and np.allclose(shod[body], down[body]), "the legs are not lifted by LIFT"
    tube = ~body & (down[:, 2] < G.CUT - 1e-9)
    share = 1 - down[tube, 2] / G.CUT
    assert np.allclose(up[tube, 2], (1 - share) * (G.CUT + G.LIFT)), "the lifted ankle is not drawn out evenly"
    rise = shod[tube, 2] - down[tube, 2]
    assert (rise >= -1e-9).all() and (rise <= share * .125).all(), "the shoe's height does not fade out up the ankle"
    flat = (np.abs(down[E][:, :, 2]) < 1e-9).all(1)
    n = np.cross(*(down[E[flat]][:, k] - down[E[flat]][:, 0] for k in (1, 2)))[:, 2]
    assert (n > 0).all() and abs(up[E[flat]][:, :, 2]).max() < 1e-9, "the ground is not flat and looking up"
    area = n.sum() / 2
    whole = np.ptp(down[:, 0]) * np.ptp(down[:, 1])
    assert .9 * whole < area < whole - .003, f"the ground is {area:.3f} m2 of {whole:.3f}: the holes are filled or it is torn"
    top = V[(V[:, 2] > .04) & (V[:, 2] < .08) & (V[:, 1] < V[:, 1].min() + .10)]      # over the toes: well inside the foot's outline, away from the shin
    at = np.array([np.argmin(np.linalg.norm(down[:, :2] - p, axis=1) + 9 * (abs(down[:, 2]) > 1e-9)) for p in top[:, :2]])
    gap = np.linalg.norm(down[at, :2] - top[:, :2], axis=1)
    assert len(top) > 10 and gap.max() < G.STEP, "no ground under the toes"
    share = np.median(shod[at, 2] / top[:, 2])      # the middle one: at the foot's edge the nearest ground point may be the one beside it
    assert .85 < share < 1.15 and shod[at, 2].max() < .12, f"the ground covers the feet to {share:.2f} of their height"
    order = np.random.default_rng(seed + 99).permutation(len(V))
    again = G.poses(V[order], np.argsort(order)[F])[0]
    assert again.shape == (3, *up.shape) and np.allclose(np.sort(again[2][:, 2]), np.sort(shod[:, 2]), atol=.004), "the order of the points matters"
    print(f"seed {seed}: ok, {len(E)} faces")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
