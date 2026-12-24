"""finer.py: python drape/test_finer.py [seed]
Over random surfaces with a random choice of edges: every chosen edge is halved and no other; the pieces lie on the triangles they come from, cover them once and are
turned the same way; no gap opens (each edge inside still has two triangles, the border grows by its chosen edges only). Faults planted in the file must be caught."""
import pathlib
import sys
import types

import numpy as np

import finer

FAULTS = (("(mid < 0).argmax(1) + 1", "(mid < 0).argmax(1)"), ("(a, bc, c))), (3", "(a, c, bc))), (3"), ("points + np.arange", "np.arange"), ("(ab, bc, ca)))):", "(ab, bc, c)))):"), ("(mid >= 0).argmax(1), np", "0, np"))


def surface(r):
    """points and triangles of a bent sheet, its numbers and corners shuffled"""
    n = r.integers(2, 9)
    k = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    p, q, s, t = (z.ravel() for z in (k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]))
    F = np.r_[np.c_[p, q, s], np.c_[p, s, t]]
    V = np.c_[np.stack(np.meshgrid(range(n + 1), range(n + 1), indexing="ij"), 2).reshape(-1, 2) + r.uniform(-0.2, 0.2, ((n + 1) ** 2, 2)), r.uniform(-1, 1, (n + 1) ** 2)]
    order = r.permutation(len(V))
    F = np.argsort(order)[F]
    return V[order], np.take_along_axis(F, (r.integers(3, size=(len(F), 1)) + np.arange(3)) % 3, 1)


def times(F):
    """how many triangles each edge has"""
    return np.unique(finer.edges(F)[1], return_counts=True)[1]


def wrong(m, V, F, which):
    E, own = m.edges(F)
    G = m.split(F, E, own, which, len(V))
    W = np.vstack([V, V[E[which]].mean(1)])
    if G.min() < 0 or G.max() != len(W) - 1:
        return "a point that is not there"
    flat = lambda T: np.cross(T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2])      # the sheet never folds over: seen from above every piece turns one way
    if (flat(W[G]) <= 0).any() or abs(flat(W[G]).sum() - flat(V[F]).sum()) > 1e-9 or len(G) != len(F) + which[own].sum():
        return "the pieces do not cover the triangles once"
    big, small = (np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() for T in (V[F], W[G]))
    if abs(big - small) > 1e-9:
        return "the pieces leave the triangles they come from"
    left = {tuple(e) for e in finer.edges(G)[0]}
    if any((tuple(e) in left) == bool(w) for e, w in zip(E, which)):
        return "a chosen edge is whole, or another is not"
    if times(G).max() > 2 or (times(G) == 1).sum() != (times(F) == 1).sum() + which[times(F) == 1].sum():
        return "a gap"
    return None


def main(seed):
    r = np.random.default_rng(seed)
    cases = []
    for _ in range(200):
        V, F = surface(r)
        cases.append((V, F, r.random(len(finer.edges(F)[0])) < r.choice([0, 0.2, 0.6, 1])))
        if e := wrong(finer, *cases[-1]):
            sys.exit(f"seed {seed}: {e}")
    text = pathlib.Path(finer.__file__).read_text(encoding="utf-8")
    for a, b in FAULTS:
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        exec(text.replace(a, b), m.__dict__)
        try:
            seen = next((e for c in cases if (e := wrong(m, *c))), None)
        except (IndexError, ValueError) as e:
            seen = str(e)
        if not seen:
            sys.exit(f"a planted fault went unseen: {b}")
        print("caught:", b[:40], "|", seen)
    print(f"seed {seed}: ok")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
