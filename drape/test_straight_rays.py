"""straight_rays.py: python drape/test_straight_rays.py [seed]
Over heaps of random triangles, small and large, points among them and ways at random (also square to the axes): a point sees the open exactly when the plain sum for
one ray and one triangle finds none in its way, wherever the point lies, also outside the heap; with no triangles everything is open; a surface does not hide its own
points. Faults planted in the file must be caught."""
import pathlib
import re
import sys
import types

import numpy as np

import straight_rays

FAULTS = (("whole > z + START", "whole > z + 0.1"), ("whole > z + START", "whole < z + START"), ("x1 = int((max(", "x1 = int((min("), ("if (d1 < 0 or d2 < 0 or d3 < 0) and", "if (d1 < 0 or d2 < 0) and"), ("START = 0.0004", "START = -0.0004"))


def plain(A, B, C, P, d):
    """for one way: does each point see the open? (by the volume of the ray with each side of a triangle)"""
    e, f = B - A, C - A
    h = np.cross(d, f)
    det = (e * h).sum(1)
    s = P[:, None] - A[None]
    u, q = (s * h).sum(2) / det, np.cross(s, e[None])
    v, t = (q @ d) / det, (q * f).sum(2) / det
    return ~((u >= 0) & (v >= 0) & (u + v <= 1) & (t > straight_rays.START)).any(1)


def heap(r):
    """triangles (corners, numbers), points and ways"""
    n = int(r.integers(1, 120))
    V = (r.uniform(-0.1, 0.1, (n, 1, 3)) + r.normal(0, r.choice([0.002, 0.01, 0.05]), (n, 3, 3))).reshape(-1, 3)
    D = np.vstack([r.normal(size=(5, 3)), np.eye(3)[r.integers(3)] * r.choice([-1, 1])])
    return V, np.arange(3 * n).reshape(-1, 3), r.uniform(-0.15, 0.15, (60, 3)), D / np.linalg.norm(D, axis=1)[:, None]


def wrong(m, case):
    V, F, P, D = case
    got = m.opened(V, F, P, D)
    if any((got[k] != plain(*(V[F[:, c]] for c in range(3)), P, d)).any() for k, d in enumerate(D)):
        return "a point sees through a triangle, or is hidden by none"
    n = np.cross(V[F[:1, 1]] - V[F[:1, 0]], V[F[:1, 2]] - V[F[:1, 0]])
    if not m.opened(V[:3], F[:1], np.vstack([V[:3], V[:3].mean(0)]), n / np.linalg.norm(n)).all():
        return "a surface hides its own points"
    return None


def main(seed):
    r = np.random.default_rng(seed)
    cases = [heap(r) for _ in range(60)]
    for c in cases:
        if e := wrong(straight_rays, c):
            sys.exit(f"seed {seed}: {e}")
    assert straight_rays.opened(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((4, 3)), np.eye(3)).all(), "with no triangles something is hidden"
    text = re.sub(r", cache=True|cache=True", "", pathlib.Path(straight_rays.__file__).read_text(encoding="utf-8"))      # text without a file cannot be kept compiled
    for a, b in FAULTS:
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        exec(text.replace(a, b), m.__dict__)
        seen = next((e for c in cases if (e := wrong(m, c))), None)
        if not seen:
            sys.exit(f"a planted fault went unseen: {b}")
        print("caught:", b[:40], "|", seen)
    print(f"seed {seed}: ok")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
