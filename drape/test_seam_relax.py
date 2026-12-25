"""seam_relax.py on random pairs of panels sewn along a straight seam, their points strewn unevenly, bent to a roof with the seam for its ridge or laid flat.
  (1) laid flat nothing moves: no point slides along the cloth, so the print stays where it was, and a straight seam stays straight
  (2) of a roof the ridge gets rounder, and the seam stays straight; the two sides of the seam stay together
  (3) open edges and everything further from the seam than the band stay where they were
  (4) no point comes nearer to the body than 4 mm that was not nearer before
  (5) a crease that points inwards is smoothed as one that points outwards, and a tube of 5 cm keeps its width
  (6) in cloth crumpled and folded shut no edge is folded sharper than it was, or than 60 degrees, with a body near or not
  (7) how much a right-angled ridge sinks, and the cloth on both sides of it moves, lies in the range measured over 24 seeds
  (8) where the panels lie on the pattern makes no difference; panels that look opposite ways are refused
Planted faults that must fail: FAULT=shrink (no step back), FAULT=oneway (points only move in), FAULT=weak (too few rounds), FAULT=free (no step held
back), FAULT=panel (the band across panels), FAULT=ways (opposite faces pass), FAULT=slide (points moved as the averages say), FAULT=open (open edges
move), FAULT=band (everything moves), FAULT=body (the body not asked), FAULT=still (nothing smoothed), FAULT=area (faces counted by their area),
FAULT=turns (the body asked once only, last), FAULT=double (moved twice as far). Run: python drape/test_seam_relax.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seam_relax as R

FAULTS = {"slide": ("((P - old) * N).sum(1, keepdims=True) * N, np", "P - old, np"), "shrink": ("(.5, -.53)", "(.5, 0)"),
          "oneway": ("((P - old) * N).sum(1, keepdims=True) * N, np", "np.minimum(((P - old) * N).sum(1, keepdims=True), 0) * N, np"),
          "double": ("sum(1, keepdims=True) * N, np", "sum(1, keepdims=True) * N * 2, np"),
          "weak": ("rounds=40", "rounds=8"), "panel": ("UV[np.intersect1d(sewn, m)]", "UV[sewn]"),
          "ways": (".max() == 1", ".max() > 0"), "free": ("if not worse.any():", "if True:"), "open": ("w[np.unique(e[count == 1])] = 0", "pass"),
          "band": ("np.clip(1 - cKDTree(UV[np.intersect1d(sewn, m)]).query(UV[m])[0] / band, 0, 1)", "1"),
          "body": ("np.minimum(body_dist(old), GAP)", "np.zeros(n)"), "turns": ("        step[body_dist(old + step) < least] = 0\n", ""),
          "area": ("f * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None]", "np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])"),
          "still": ("rounds=40", "rounds=0")}
if FAULT := os.environ.get("FAULT", ""):
    text = pathlib.Path(R.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), R.__file__, "exec"), R.__dict__)


def panels(r):
    """(UV, F, sew, inv, side): two rectangles 16 by 40 cm with the same uneven points along the seam x = 0, one on each side"""
    y = np.r_[0, np.sort(r.uniform(.01, .39, 38)), .4]
    y = y[np.r_[True, np.diff(y) > .003]]
    U, F, n = [], [], 0
    for s in (1, -1):
        rest = np.r_[r.uniform([.006, .006], [.154, .394], (900, 2)), np.c_[np.full(30, .16), np.linspace(0, .4, 30)],
                     np.c_[np.linspace(.01, .15, 12), np.zeros(12)], np.c_[np.linspace(.01, .15, 12), np.full(12, .4)]]
        keep = [i for i, p in enumerate(rest) if i >= 900 or np.linalg.norm(rest[:i] - p, axis=1).min(initial=9) > .006]
        P = np.r_[np.c_[0 * y, y], rest[keep]] * [s, 1]
        T = Delaunay(P).simplices
        a = P[T]
        turn = np.linalg.det(a[:, 1:] - a[:, :1])
        T = T[np.abs(turn) > 1e-9]
        T[turn[np.abs(turn) > 1e-9] < 0] = T[turn[np.abs(turn) > 1e-9] < 0][:, [0, 2, 1]]
        U.append(P)
        F.append(T + n)
        n += len(P)
    a, k = len(U[0]), len(y)
    inv = np.r_[np.arange(a), np.arange(k), np.arange(a, n - k)]
    return np.concatenate(U), np.concatenate(F), np.c_[np.arange(k), a + np.arange(k)], inv, k


def amount(UV, F, sew, inv, far, inside):
    X = np.c_[UV[:, 0], UV[:, 1], -np.abs(UV[:, 0])] * [.5 ** .5, 1, .5 ** .5]
    Y = R.relax(X, F, UV, sew, inv, far)[0]
    sinks = -np.median(Y[:len(inside), 2][inside]) * 1000
    step = np.linalg.norm(Y - X, axis=1) * 1000
    sides = [step[(s * UV[:, 0] > .008) & (s * UV[:, 0] < .02) & (UV[:, 1] > .05) & (UV[:, 1] < .35)].mean() for s in (1, -1)]
    assert 3.45 < sinks < 5.5 and .7 < min(sides) and max(sides) < 1.25, f"the ridge sinks {sinks:.1f} mm, its sides {sides[0]:.2f} and {sides[1]:.2f}"


def layout(UV, F, sew, inv, far):
    X = np.c_[UV, .004 * np.sin(UV[:, 0] * 150) * np.cos(UV[:, 1] * 130) - .5 * np.abs(UV[:, 0])]
    second = np.arange(len(UV)) >= sew[0, 1]
    a, b = (R.relax(X, F, UV + second[:, None] * [x, 0], sew, inv, far)[0] for x in (-1, .1))
    assert np.allclose(a, b, atol=1e-9), f"the panels' places on the pattern matter: {np.abs(a - b).max() * 1000:.1f} mm"
    G = np.where(second[F[:, :1]], F[:, ::-1], F)
    try:
        R.relax(X, G, UV, sew, inv, far)
    except AssertionError as e:
        assert "opposite ways" in str(e), e
    else:
        raise AssertionError("panels that look opposite ways pass")


def crumpled(r, UV, F, sew, inv, far):
    c = 1 / np.hypot(1, 6)
    X = np.c_[UV[:, 0] * c, UV[:, 1], -6 * c * np.abs(UV[:, 0])]
    for _ in range(25):
        way, turn = r.normal(size=2), r.uniform(0, 6)
        X += np.outer(np.sin(UV @ (way / np.linalg.norm(way)) * 2 * np.pi / r.uniform(.02, .05) + turn), r.normal(size=3)) * .0012
    X = X[np.unique(inv, return_index=True)[1]][inv]      # the two sides of the seam in one place
    W = inv[F]
    e = np.sort(R.edges(W), 1)
    o = np.lexsort((e[:, 1], e[:, 0]))
    two = np.nonzero((e[o[1:]] == e[o[:-1]]).all(1))[0]
    sides = np.c_[o[two], o[two + 1]] % len(W)

    def folds(X):
        P = X[np.unique(inv, return_index=True)[1]]
        n = np.cross(P[W[:, 1]] - P[W[:, 0]], P[W[:, 2]] - P[W[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return np.degrees(np.arccos(np.clip((n[sides[:, 0]] * n[sides[:, 1]]).sum(1), -1, 1)))
    plane = lambda P: np.abs(P[:, 2] + .002)      # the body's surface cuts through the cloth near its ridge: many points may not come nearer
    for body in (far, plane):
        over = folds(R.relax(X, F, UV, sew, inv, body)[0]) - np.maximum(folds(X), 60)
        assert (over < 7.6).all(), f"{(over > 7.6).sum()} edges folded sharper than they were, by up to {over.max():.0f} degrees"


def main(seed):
    r = np.random.default_rng(seed)
    UV, F, sew, inv, k = panels(r)
    far = lambda P: np.full(len(P), 1.)
    turn = np.linalg.qr(r.normal(size=(3, 3)))[0]
    for steep in (0, r.uniform(.3, 1.7)):
        X = np.c_[UV, -steep * np.abs(UV[:, 0])]
        Y, moved = R.relax(X @ turn, F, UV, sew, inv, far)
        Y = Y @ turn.T
        step = np.linalg.norm(Y - X, axis=1)
        assert abs(moved - step.max()) < 1e-9 and np.allclose(Y[sew[:, 0]], Y[sew[:, 1]]), "the seam comes apart"
        edge = (np.abs(UV[:, 0]) > .159) | (UV[:, 1] < 1e-9) | (UV[:, 1] > .4 - 1e-9)
        assert step[edge].max() < 1e-12 and step[np.abs(UV[:, 0]) > .041].max() < 1e-12, "an open edge moves, or cloth away from the seam"
        assert np.abs(Y[:k, 0]).max() < 1e-6, f"the straight seam is {np.abs(Y[:k, 0]).max() * 1000:.1f} mm crooked"
        if not steep:
            assert step.max() < 1e-9, f"flat cloth slides {step.max() * 1000:.1f} mm"
            continue
        inside = (UV[:k, 1] > .05) & (UV[:k, 1] < .35)
        assert np.median(Y[:k, 2][inside]) < -.001, "the ridge is as sharp as before"
        plane = lambda P: P @ turn.T @ [0, 0, 1.] + .0015 + .003      # a body 4.5 mm under the ridge, nearer or not to the rest
        Y = R.relax(X @ turn, F, UV, sew, inv, lambda P: np.abs(plane(P)))[0]
        new, old = np.abs(plane(Y)), np.abs(plane(X @ turn))
        assert (new >= np.minimum(old, .004) - 1e-9).all(), "a point goes into the body"
    X = np.c_[UV, -r.uniform(.3, .8) * np.abs(UV[:, 0])]
    up, down = ((R.relax(X * [1, 1, way], F, UV, sew, inv, far)[0] * [1, 1, way] - X)[:k, 2][inside] for way in (1, -1))
    assert abs(np.median(up)) > .001 and np.allclose(up, down, atol=1e-6), "an inward crease is not smoothed as an outward one"
    X = np.c_[.05 * np.sin(UV[:, 0] / .05), UV[:, 1], .05 * np.cos(UV[:, 0] / .05)]
    Y = R.relax(X, F, UV, sew, inv, far)[0]
    near = (np.abs(UV[:, 0]) < .02) & (UV[:, 1] > .05) & (UV[:, 1] < .35)
    thin = .05 - np.hypot(Y[near, 0], Y[near, 2]).mean()
    assert abs(thin) < .0015, f"a tube of 5 cm shrinks by {thin * 1000:.1f} mm"
    amount(UV, F, sew, inv, far, inside)
    layout(UV, F, sew, inv, far)
    crumpled(r, UV, F, sew, inv, far)
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
