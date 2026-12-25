"""trouser_panels.py: flat meshes, elastic, cord and seams on random trousers (test_trouser_edges.py draws them), and the panels stood round two round legs.
  (1) edges sewn together have as many points as each other; a panel's triangles cover its own area once and all face the same way
  (2) an elastic band and a drawn hem want to be as narrow as they were given, only within their depth, and nothing else does; without them nothing does
  (3) each leg's two panels only turn and shift: no length in them changes; they stay on their own side of the middle; the fronts stand before the body
      and the backs behind it, CLEAR of it; the band is at the lowest place over the hip where the body is no rounder than it
  (4) a seam's points are paired in the same order at both ends: the pairs' places across the room run the same way
  (6) an elastic waist that is given a height over the crotch is worn there
  (5) a panel whose edges do not follow one another is refused, not made into another shape
Planted faults that must fail: FAULT=count (sewn edges counted each alone), FAULT=cord (the cord's share
taken for what is taken away), FAULT=elastic (its depth ignored),
FAULT=stretch (the panel made wider to cover the leg), FAULT=order (seams never turned round), FAULT=low
(the band at the highest place that fits), FAULT=loop (not refused),
FAULT=above (the height an elastic waist is worn at not heeded), FAULT=small (not told). Run: python drape/test_trouser_panels.py <seed>"""
import contextlib
import io
import os
import pathlib
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ, was = {k: v for k, v in os.environ.items() if k != "FAULT"}, os.environ
import test_trouser_edges as made
import trouser_panels as T

FAULTS = {"count": ("            count[x] = most", "            pass"), "cord": ('= 1 - cord["drawn"]', '= cord["drawn"]'),
          "elastic": ('top - elastic["deep_cm"] / 100', 'top - 1'),
          "stretch": ("return (P - top) @ R.T + top", "return (P - top) * [1.05, 1] @ R.T + top"), "order": ("            b = b[::-1]\n", "            pass\n"),
          "small": ("there > cut * 100", "False"),
          "above": ('"above_cm" in gum', "False"),
          "loop": ("if any(a[1] != b[0]", "if False and any(a[1] != b[0]"), "low": ("fits.min() if len(fits)", "fits.max() if len(fits)")}
if FAULT := was.get("FAULT", ""):
    text = pathlib.Path(T.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), T.__file__, "exec"), T.__dict__)


def area(P):
    x, y = np.asarray(P).T
    return abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2


def outline(q):
    """a panel's corners in order round it"""
    left, ring = [e["endpoints"] for e in q["edges"]], []
    at = left[0][0]
    while left:
        e = next(e for e in left if at in e)
        left.remove(e)
        ring.append(q["vertices"][at])
        at = e[1] if e[0] == at else e[0]
    return ring


def flat(r, case):
    pat, number = made.trousers(r, loop=True)
    sp = r.uniform(2.5, 4)
    UV, F, pid, at = T.meshes(pat, sp)
    for s in pat["stitches"]:
        assert len({len(at[x["panel"], x["edge"]]) for x in s}) == 1, (case, "a seam's two edges have different numbers of points")
    a = UV[F]
    signed = np.cross(np.c_[a[:, 1] - a[:, 0], 0 * pid[F[:, 0]]], np.c_[a[:, 2] - a[:, 0], 0 * pid[F[:, 0]]])[:, 2] / 2
    assert (signed > 0).all(), (case, "a triangle faces the other way")
    for k, n in enumerate(pat["panels"]):
        want = area(outline(pat["panels"][n])) / 1e4
        assert abs(signed[pid[F[:, 0]] == k].sum() - want) < .004 * want, (case, n, "the triangles do not cover the panel once")
    q = pat["panels"][names[0]] if (names := list(pat["panels"])) else None
    i, j = r.choice(6, 2, replace=False)
    q["edges"][i], q["edges"][j] = q["edges"][j], q["edges"][i]
    try:
        T.mesh(q, [3] * 6, sp)
        raise SystemExit(f"{case}: a panel with its edges out of order was not refused")
    except ValueError:
        pass
    round_, deep, drawn, high = r.uniform(50, 80), r.uniform(2, 6), r.uniform(.4, .95), r.uniform(2, 5)
    cut = round_ / 100 * r.uniform(1.1, 1.8)
    s = T.gathered(UV, pid, cut, dict(round_cm=round_, deep_cm=deep), dict(drawn=drawn, deep_cm=high))
    top, low = (np.array([f(UV[pid == k, 1]) for k in range(4)])[pid] for f in (np.max, np.min))
    edge = (np.abs(UV[:, 1] - top + deep / 100) < 1e-5) | (np.abs(UV[:, 1] - low - high / 100) < 1e-5)      # either will do there
    band, hem = (UV[:, 1] > top - deep / 100) & ~edge, (UV[:, 1] < low + high / 100) & ~edge
    assert np.allclose(s[band] * cut, cut - round_ / 100), (case, "the elastic does not come to its own length")
    assert np.allclose(1 - s[hem], drawn) and not s[~band & ~hem & ~edge].any(), (case, "the hem on its cord")
    assert not T.gathered(UV, pid, cut).any(), (case, "cloth drawn in with nothing to draw it")


def standing(r):
    """a body of round slices, widest at the hip, on two round legs: (V, how round it is over the hip by height)"""
    tall, hip = r.uniform(1.5, 1.85), r.uniform(.13, .16)
    a, out = np.linspace(0, 2 * np.pi, 60, endpoint=False), []
    for z in np.arange(0, 1.0001, .004) * tall:
        if z < .47 * tall:
            q = hip * (.35 + .25 * z / (.47 * tall))
            out += [np.c_[s * hip * .62 + q * np.cos(a), q * np.sin(a), 0 * a + z] for s in (1, -1)]
        else:
            q = hip * (1 - 1.2 * abs(z / tall - .54))
            out.append(np.c_[q * 1.2 * np.cos(a), q * np.sin(a), 0 * a + z])
    return np.concatenate(out)


def stands(r, case):
    pat, _ = made.trousers(r, loop=True, least=28)      # wide enough to cover these legs
    for n, q in pat["panels"].items():
        x = np.array(q["vertices"])[:, 0]
        q["translation"] = [1 - x.min() if n[-1] == "l" else -1 - x.max(), 0, 0]      # beside the middle, the inseam in
    B = standing(r)
    if case % 2 == 0:      # .9 of the hip: it fits at several heights, and only the lowest is right
        pat["elastic"] = dict(round_cm=.9 * 2 * np.pi * 1.1 * np.ptp(B[:, 0]) / 2.4 * 100, deep_cm=4)
    with contextlib.redirect_stdout(io.StringIO()):
        g = T.build(pat, dict(V=B, F=np.zeros((1, 3), int), lab=np.zeros(len(B), int)), 5.0)
    V, UV, pid, names = g["V"], g["UV"], g["pid"], list(g["names"])
    for k, n in enumerate(names):
        P, U = V[pid == k], UV[pid == k]
        i, j = r.integers(0, len(P), (2, 200))
        assert np.allclose(np.linalg.norm(P[i] - P[j], axis=1), np.linalg.norm(U[i] - U[j], axis=1)), (case, n, "a panel was stretched")
        assert (P[:, 0] * (1 if n[-1] == "l" else -1) > -1e-9).all(), (case, n, "over the middle")
        assert (P[0, 1] < B[:, 1].min() + .02 if "_f_" in n else P[0, 1] > B[:, 1].max() - .02) or abs(P[0, 1]) > T.CLEAR, (case, n, "not clear of the body")
    leg, tall = g["body"], np.ptp(B[:, 2])
    cut = 2 * sum(np.linalg.norm(np.diff(T.edges.corners(pat, n, i), axis=0)) for n in ("pant_f_l", "pant_b_l") for i in T.edges.waist(pat, n)) / 100
    band = pat["elastic"]["round_cm"] / 100 if "elastic" in pat else cut
    girth = T.waist_height(leg, tall, band)[1]
    zs = np.arange(.52, .68, .005) * tall
    q = np.array([girth(z) for z in zs])
    fits = zs[(zs > zs[q.argmax()]) & (q <= band)]
    assert np.isclose(g["waist"], fits[0] if len(fits) else zs[q.argmin()]), (case, "the band is not at the lowest place that fits")
    for s in (np.r_[g["sew"]],):
        across = V[s[:, 0]] - V[s[:, 1]]
        assert np.median(np.abs(across[:, 2])) < .06, (case, "a seam is paired the wrong way round")


def worn_low(r, case):
    """an elastic waist worn at a height of its own (centimetres over the crotch), lower or higher than it would find by itself, still wanting to be as
    narrow as it is; and it is said when it cannot be stretched so far. The crotch's place and the girth are waist_fit.py's to find"""
    pat, B = made.trousers(r, loop=True, least=28)[0], standing(r)
    for n, q in pat["panels"].items():
        x = np.array(q["vertices"])[:, 0]
        q["translation"] = [1 - x.min() if n[-1] == "l" else -1 - x.max(), 0, 0]
    cut = 2 * sum(np.linalg.norm(np.diff(T.edges.corners(pat, n, i), axis=0)) for n in ("pant_f_l", "pant_b_l") for i in T.edges.waist(pat, n))
    above, crotch, small = r.uniform(*T.waist_fit.WORN), r.uniform(70, 72) + 20 * (case % 2), case > 1
    pat["elastic"] = dict(round_cm=60, deep_cm=4, above_cm=above)
    F, lab, said, W = np.zeros((1, 3), int), (np.arange(len(B)) == len(B) - 1).astype(int), io.StringIO(), T.waist_fit      # one point is no trunk
    with (contextlib.redirect_stdout(said), mock.patch.object(W, "trunk") as trunk, mock.patch.object(W, "crotch", return_value=crotch) as low,
          mock.patch.object(W, "around", return_value=cut + (3 if small else -3)) as girth):
        g = T.build(pat, dict(V=B + [0, 0, .3], F=F, lab=lab), 5.0)
    assert trunk.called, "the height given is not heeded"
    P, *rest = trunk.call_args.args
    assert np.allclose(P, B) and rest[0] is F and rest[1] is lab and low.call_args.args == (trunk.return_value,), "another body was measured"
    assert girth.call_args.args == (trunk.return_value, crotch + above), "the body was measured elsewhere"
    assert np.isclose(g["waist"] * 100, crotch + above), "an elastic waist is not worn where it was said to be"
    fronts = np.isin(g["pid"], [k for k, n in enumerate(g["names"]) if "_f_" in n])
    assert abs(g["V"][fronts, 2].max() - g["waist"] - .01) < .006, "the panels do not stand at the height it is worn"
    assert np.isclose(g["shrink"].max() * cut, cut - 60), "it does not want to be as narrow as it is"
    assert ("3.0 cm too small" in said.getvalue()) == small, "a waist too small for the body, or one that is not, is not told"
    for wrong in (T.waist_fit.WORN[0] - .1, T.waist_fit.WORN[1] + .1, 0, -10, .125, float("nan")):
        pat["elastic"]["above_cm"] = wrong
        try:
            T.build(pat, dict(V=B, F=F, lab=lab), 5.0)
        except SystemExit as e:
            assert "above the crotch" in str(e), "refused for another reason"
            continue
        raise AssertionError(f"a waist {wrong} cm over the crotch was not refused")


r = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
for case in range(60):
    flat(r, case)
for case in range(4):
    stands(r, case)
for case in range(4):
    worn_low(r, case)
print("trouser panels: 60 random patterns meshed, 4 stood round a body")
