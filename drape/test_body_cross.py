"""body_cross.py on random small triangles strewn in a box, a few of them much larger than the rest.
  (1) it names the pairs that every pair tried one by one names, no more and no fewer; two triangles with a common point are never a pair
  (2) turning and moving everything changes nothing
  (3) a wall through a floor is found also where its points lie exactly on the floor's; so are two long
      thin triangles crossing at their tips; a corner resting above a face is no crossing
Planted faults that must fail: FAULT=big (large triangles found only as far as the usual ones reach), FAULT=one (only one triangle's edges tried),
FAULT=shared (neighbours counted), FAULT=reach and FAULT=far (searched
less far than two triangles reach), FAULT=nudge (a corner exactly on the other's plane counted as no crossing),
FAULT=box (their boxes taken too small). Run: python drape/test_body_cross.py <seed>"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body_cross as C

FAULTS = {"big": ("r[big] + r.max()", "0 * r[big]"), "one": ("((0, 1), (1, 0))", "((0, 1),)"),
          "reach": ("query_pairs(2 * usual", "query_pairs(1.0 * usual"), "far": ("r[big] + r.max()", "r[big]"),
          "nudge": ("+ NUDGE", "+ 0"), "box": ("T.min(1) - REACH", "T.min(1) + .3 * r[:, None]"),
          "shared": ("return P[~(", "return P[(P[:, 0] >= 0) | ~(")}
if FAULT := os.environ.get("FAULT", ""):
    text = pathlib.Path(C.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), C.__file__, "exec"), C.__dict__)


def pierces(p, q, T):
    """the segment p-q goes through the triangle T: signs of the volumes it makes with T's corners"""
    vol = lambda a, b, c, d: np.linalg.det([b - a, c - a, d - a])
    if vol(*T, p) * vol(*T, q) >= 0:
        return False
    s = [vol(p, q, T[k], T[(k + 1) % 3]) > 0 for k in range(3)]
    return all(s) or not any(s)


def truth(V, F):
    T, found = V[F], set()
    for i in range(len(F)):
        for j in range(i + 1, len(F)):
            if not set(F[i]) & set(F[j]):
                if any(pierces(A[k], A[(k + 1) % 3], B) for A, B in ((T[i], T[j]), (T[j], T[i])) for k in range(3)):
                    found.add((i, j))
    return found


def aligned(r):
    """a wall of squares standing half below a floor of squares, its points exactly on the floor's: as many crossings as with the wall a little aside"""
    n, x = 12, np.arange(12.)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    F = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    A, B = (q.ravel() for q in np.meshgrid(x, x, indexing="ij"))
    step = r.uniform(.005, .02)
    floor, wall = np.c_[A, B, 0 * A] * step, np.c_[A, np.full(n * n, 5.), B - 6] * step
    F, seen = np.r_[F, F + n * n], []
    for aside in (0, .13 * step):
        P = C.crossings(np.r_[floor, wall + aside], F)[0]
        assert ((P < len(F) // 2).sum(1) == 1).all(), "a flat sheet goes through itself"
        seen.append(set(np.minimum(P[:, 0], P[:, 1])) if len(P) else set())
    assert len(seen[0]) >= 11 and len(seen[1]) >= 11, f"a wall through the floor at its grid points: {len(seen[0])} floor triangles, aside {len(seen[1])}"


def scenes(r):
    """two long thin triangles that cross at their very tips, alone and among many small ones; a corner that rests just above a face; two triangles each with a
    corner exactly in the other's plane; no triangles at all"""
    V = np.array([[0, 0, 0], [-9, .1, 0], [-9, -.1, 0], [-.1, 0, 0], [9, 0, .1], [9, 0, -.1]])
    small = r.uniform(20, 30, (400, 1, 3)) + r.normal(0, .05, (400, 3, 3))
    F = np.arange(6 + 1200).reshape(-1, 3)
    got = lambda V, F: [p for p in C.crossings(V, F)[0].tolist() if p[0] < 2]
    assert got(V, F[:2]) == [[0, 1]], "two long triangles whose tips cross"
    assert got(np.r_[V, small.reshape(-1, 3)], F) == [[0, 1]], "the same two among small ones"
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [.2, .2, 1e-6], [.3, .2, 1], [.2, .3, 1]])
    assert got(rest, F[:2]) == [], "a corner a micron above a face"
    both = np.array([[1, 0, 0], [-3, 1, 0], [-3, -1, 0], [-1, 0, 0], [3, 0, 1], [3, 0, -1]], float)
    assert got(both, F[:2]) == [[0, 1]], "each with a corner in the other's plane"
    assert len(C.crossings(V, F[:0])[0]) == len(C.crossings(V, F[:1])[0]) == 0


def main(seed):
    r, total = np.random.default_rng(seed), 0
    for case in range(6):
        n = 110
        size = np.where(np.arange(n) == n - 1, 6, .22)[:, None, None]
        V = (r.uniform(0, 1, (n, 1, 3)) + size * r.normal(0, .5, (n, 3, 3))).reshape(-1, 3)
        F = np.arange(3 * n).reshape(n, 3)
        F[n // 2:, 0] = F[:n - n // 2, 1]      # half of them hang on a corner of another
        F = F[r.permutation(n)]
        want = truth(V, F)
        Q = np.linalg.qr(r.normal(size=(3, 3)))[0]
        for name, X in (("as strewn", V), ("turned", V @ Q + r.normal(size=3))):
            P, c = C.crossings(X, F)
            got = set(map(tuple, np.sort(P, 1).tolist()))
            assert len(got) == len(P), "a pair named twice"
            assert got == want, f"seed {seed} case {case}, {name}: {len(want - got)} pairs missed, {len(got - want)} too many of {len(want)}"
            assert np.allclose(c, X[F].mean(1))
        total += len(want)
    assert total > 50, "hardly anything crossed"
    aligned(r)
    scenes(r)
    print(f"seed {seed}: ok, {total} crossings")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
