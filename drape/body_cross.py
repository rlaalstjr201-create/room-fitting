"""Where a surface goes through itself or another: pairs of triangles without a common point where an edge of one passes through the other.
Surfaces that only touch may be named or not."""
import numpy as np
from scipy.spatial import cKDTree

NUDGE = np.array([.61, -.47, .64]) * 1e-9      # m: one of each pair is moved so far: a wall through a floor at its very grid points has no edge going through
REACH = 1e-8      # m: more than NUDGE


def near_pairs(V, F):
    """pairs of triangles close enough to touch, without a common point; and every triangle's middle"""
    T = V[F]
    c = T.mean(1)
    if len(F) < 2:
        return np.zeros((0, 2), int), c
    r = np.linalg.norm(T - c[:, None], axis=2).max(1)
    tree, usual = cKDTree(c), np.percentile(r, 99)
    big = np.nonzero(r > usual)[0]      # asked one by one: with their reach for everyone the list of pairs is many times longer
    far = [(i, j) for i, near in zip(big, tree.query_ball_point(c[big], r[big] + r.max())) for j in near if j != i]
    P = np.r_[tree.query_pairs(2 * usual, output_type="ndarray"), np.array(far, int).reshape(-1, 2)]
    P = P[np.linalg.norm(c[P[:, 0]] - c[P[:, 1]], axis=1) < r[P[:, 0]] + r[P[:, 1]]]
    low, high = T.min(1) - REACH, T.max(1) + REACH
    P = P[((low[P[:, 0]] <= high[P[:, 1]]) & (low[P[:, 1]] <= high[P[:, 0]])).all(1)]      # their boxes meet: few of the pairs, so they are sorted last
    one = np.unique(P.min(1).astype(np.int64) * len(F) + P.max(1))
    P = np.c_[one // len(F), one % len(F)]
    return P[~(F[P[:, 0]][:, :, None] == F[P[:, 1]][:, None, :]).any((1, 2))], c


def crossings(V, F):
    """(pairs of triangles that go through each other, every triangle's middle)"""
    P, c = near_pairs(V, F)
    T, hit = V[F], np.zeros(len(P), bool)
    two = T[P[:, 0]], T[P[:, 1]] + NUDGE
    for a, b in ((0, 1), (1, 0)):
        A, B = two[a], two[b]
        n = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
        for i in range(3):
            p, q = A[:, i], A[:, (i + 1) % 3]
            dp, dq = ((p - B[:, 0]) * n).sum(1), ((q - B[:, 0]) * n).sum(1)
            ok = dp * dq < 0
            x = p + np.where(ok, dp / np.where(ok, dp - dq, 1), 0)[:, None] * (q - p)
            for k in range(3):
                ok &= (np.cross(B[:, (k + 1) % 3] - B[:, k], x - B[:, k]) * n).sum(1) >= 0
            hit |= ok
    return P[hit], c
