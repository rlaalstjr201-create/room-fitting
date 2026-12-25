"""Seams made smooth across, for the picture. The solver joins panels with sewing springs only: nothing resists bending ACROSS a seam, so seams hinge into
sharp creases. Real seams are smooth across, the allowance stiffens them."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from scipy.spatial import cKDTree

SHARP = np.radians(60)      # an edge folded less than this may be folded so far
GAP = .004      # m: nothing is moved to nearer than this from the body, unless it was nearer before


def edges(F):
    return np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])


def near_seams(F, UV, sew, band):
    """1 on a sewn edge, 0 from `band` (m on the pattern) away from it, on each panel of the unwelded mesh"""
    e = edges(F)
    panel = cg.connected_components(sp.coo_matrix((np.ones(len(e)), e.T), shape=(len(UV),) * 2), directed=False)[1]
    sewn, w = np.unique(np.asarray(sew, int).ravel()), np.zeros(len(UV))
    for c in np.unique(panel[sewn]):
        m = np.nonzero(panel == c)[0]
        w[m] = np.clip(1 - cKDTree(UV[np.intersect1d(sewn, m)]).query(UV[m])[0] / band, 0, 1)
    return w


def normals(P, F):
    """each face counted by its angle at the point: by its area, the normal on a crease leans to the side with the larger triangles"""
    unit = lambda x: x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-15)
    f, N = unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])), np.zeros((len(P), 3))
    for k in range(3):
        a, b = (unit(P[F[:, (k + j) % 3]] - P[F[:, k]]) for j in (1, 2))
        np.add.at(N, F[:, k], f * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def turns(P, F, sides):
    """the angle between the two faces at each inner edge, radians"""
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
    return np.arccos(np.clip((n[sides[:, 0]] * n[sides[:, 1]]).sum(1), -1, 1))


def held_back(old, step, F):
    """the steps, less where they would fold the cloth sharper than it was: in an armpit, folded shut, no normal says which way is out of the surface,
    and a few edges went from 13 to 94 degrees (code review, 2026-12-26)"""
    e = np.sort(edges(F), 1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    two = np.nonzero((e[order[1:]] == e[order[:-1]]).all(1))[0]
    sides = np.c_[order[two], order[two + 1]] % len(F)
    most = np.maximum(turns(old, F, sides), SHARP) + SHARP / 8
    for _ in range(12):
        worse = turns(old + step, F, sides) > most
        if not worse.any():
            break
        step[np.unique(F[sides[worse]])] *= .5
    return step


def relax(V, F, UV, sew, inv, body_dist, band=.04, rounds=40):
    """(new V, the furthest any point moved): the welded surface Taubin-smoothed in a band round each sewn edge, fading to nothing at the band's edge; open
    edges (neck, hem, cuffs) stay put. V: the welded place of every point; inv: point -> welded point; body_dist: places -> distance to the body.
    Points only move out of the surface or into it. The average of a point's neighbours lies also to the side of it where they stand unevenly, and along a
    seam they always do: the cloth stayed smooth, but its print slid with the points, and a straight back seam was drawn as a zigzag (3.6 mm, 2026-12-26)"""
    n = inv.max() + 1
    P = np.zeros((n, 3))
    np.add.at(P, inv, V)
    P /= np.bincount(inv)[:, None]
    W = inv[F]
    W = W[(W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])]
    assert np.unique(edges(W), axis=0, return_counts=True)[1].max() == 1, "two faces look opposite ways (is this the body it was worn on?): across their seam no normal is right"
    w = np.zeros(n)
    np.maximum.at(w, inv, near_seams(F, UV, sew, band))
    e, count = np.unique(np.sort(edges(W), 1), axis=0, return_counts=True)
    w[np.unique(e[count == 1])] = 0
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    many = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    old, N = P.copy(), normals(P, W)
    for _ in range(rounds):
        for step in (.5, -.53):
            P = P + (w * step)[:, None] * (A @ P / many - P)
    step, least = ((P - old) * N).sum(1, keepdims=True) * N, np.minimum(body_dist(old), GAP)
    for _ in range(4):      # a point put back alone folds the cloth beside it, so the two take turns
        step[body_dist(old + step) < least] = 0
        step = held_back(old, step, W)
    step[body_dist(old + step) < least] = 0
    P = old + step
    return P[inv], float(np.linalg.norm(P - old, axis=1).max())
