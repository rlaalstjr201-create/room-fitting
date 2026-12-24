"""Triangles split in two along chosen edges, without gaps: split(F, which) -> (triangles, the edges that got a point in their middle)."""
import numpy as np


def edges(F):
    """(edges once each, lower number first; for each triangle the numbers of its edges ab, bc, ca)"""
    e, back = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0, return_inverse=True)
    return e, back.reshape(3, -1).T


def split(F, E, own, chosen, points):
    """F with the chosen ones of its edges E (own: each triangle's) halved; the new points are numbered on from `points`, in the order of E[chosen]"""
    new = np.full(len(E), -1)
    new[chosen] = points + np.arange(chosen.sum())
    mid = new[own]
    many = (mid >= 0).sum(1)
    out = [F[many == 0]]
    # turned so that the only halved edge comes first, or the only whole one last
    first = np.where(many == 1, (mid >= 0).argmax(1), np.where(many == 2, ((mid < 0).argmax(1) + 1) % 3, 0))
    turn = (first[:, None] + np.arange(3)) % 3
    (a, b, c), (ab, bc, ca) = np.take_along_axis(F, turn, 1).T, np.take_along_axis(mid, turn, 1).T
    for n, parts in ((1, ((a, ab, c), (ab, b, c))), (2, ((ab, b, bc), (a, ab, bc), (a, bc, c))), (3, ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))):
        out += [np.stack(p, 1)[many == n] for p in parts]
    return np.vstack(out)
