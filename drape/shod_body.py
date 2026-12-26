"""The lower body that trousers are put on: no arms, no head, and feet as thick as the shoes they stand in. Metres, z up, the ground at 0."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from body_cross import crossings

SOLE = .03      # the shoes lift the body by so much
OVER = .14      # the trunk is kept so far above the waist
ARMS = 1, 2, 3      # the head and both arms
HANDS = 2, 3
PIECE = .02      # of the points: a smaller piece that hangs on nothing is a fingertip that carries the trunk's label
FOOT = .05      # the toes are under this
UPPER = .09, .04      # the shoe's upper: whole below .05, gone at .09
WIDER = .02      # so much wider and longer than the foot once its toes are one, which makes it shorter (the photo's shoes are bulky; not measured)
ANKLE = .06      # what lies under this is drawn down to the sole


def without_arms(B, F, lab, waist):
    """(which points are kept, their triangles)"""
    keep = ~np.isin(lab, ARMS) & (B[:, 2] < waist + OVER)
    F = F[keep[F].all(1)]
    _, piece = connected_components(coo_matrix((np.ones(3 * len(F)), (F.ravel(), np.roll(F, 1, 1).ravel())), shape=(len(B),) * 2), False)
    keep &= np.bincount(piece)[piece] > PIECE * keep.sum()
    return keep, F[keep[F].all(1)]


def one_toe(B, F):
    """the toes run into one shape, as in a shoe: at least 12 rounds, and on until the skin no longer goes through itself"""
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)
    near = np.maximum(np.bincount(E.ravel(), minlength=len(B)), 1)[:, None]
    foot = (B[:, 2] < FOOT)[:, None]
    for k in range(200):
        if k >= 12 and not len(crossings(B, F)[0]):
            break
        S = np.zeros_like(B)
        np.add.at(S, E[:, 0], B[E[:, 1]])
        np.add.at(S, E[:, 1], B[E[:, 0]])
        B = np.where(foot, .5 * B + .5 * S / near, B)
    return B


def widened(B, keep):
    B = B.copy()
    share = np.clip((UPPER[0] - B[:, 2]) / UPPER[1], 0, 1)
    for side in (1, -1):
        m = keep & (side * B[:, 0] > 0) & (B[:, 2] < UPPER[0])
        low, high = B[m, :2].min(0), B[m, :2].max(0)
        B[m, :2] += share[m, None] * (B[m, :2] - (low + high) / 2) * WIDER / (high - low)
    return B


def soled(B, keep):
    """raised by the sole, the foot drawn down to 1 mm over the ground"""
    B, z = B.copy(), B[:, 2]
    down = ANKLE - (ANKLE - z) * (ANKLE + SOLE - .001) / (ANKLE - z[keep].min())
    B[:, 2] = np.where(z < ANKLE, down, z) + SOLE
    return B


def shod(B, F, lab, waist):
    """(points, triangles, which points they use)"""
    if not all((B[lab == k, 2] > waist).any() for k in HANDS):      # some toes carry an arm's label too
        raise SystemExit("shod_body: this body's arms are not marked, and trousers would be put on over its hands")
    keep, F = without_arms(B, F, lab, waist)
    B = soled(widened(one_toe(B, F), keep), keep)
    n = len(crossings(B, F)[0])
    if n:
        raise SystemExit(f"shod_body: the shod body goes through itself in {n} places")
    return B, F, keep
