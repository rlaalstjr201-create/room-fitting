"""The photo's low lace-up shoe: upper, sole and laces over the solid foot, for the cloth to meet (shoes_first.py) and for the picture.
Sizes read off the studio photos (shoes_photo.png): 10.7 cm across, the sole 2.7 cm in front and about 4 at the heel, the hem lying on it 12 cm up. The length,
27 cm, is a guess"""
import numpy as np

LONG, S = .27, np.linspace(0, 1, 61)
HALF = np.interp(S, [0, .12, .35, .55, .7, .82, 1], [.036, .037, .036, .044, .0525, .052, .046])      # half the width, heel to toe
TOP = np.interp(S, [0, .1, .3, .42, .55, .7, .85, .95, 1], [.085, .10, .115, .112, .094, .077, .071, .064, .052])
SOLE = np.interp(S, [0, .3, .5, 1], [.038, .036, .030, .029])


def rounded(s, heel=.13, toe=.24):
    a = np.clip((heel - s) / heel, 0, 1)
    b = np.clip((s - 1 + toe) / toe, 0, 1)
    return (1 - a ** 2.3) ** (1 / 2.3) * (1 - b ** 2.3) ** (1 / 2.3)


def sheet(P):
    """faces of a grid of points (rows, columns, 3)"""
    r, c = P.shape[:2]
    i = np.arange(r * c).reshape(r, c)
    a, b, d, e = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return P.reshape(-1, 3), np.r_[np.c_[a, b, d], np.c_[a, d, e]]


class Foot:
    """where a shoe lies, from the points of the solid shoe on its side (metres): its length runs from the heel to the toe, which points to -y"""

    def __init__(self, solid):
        low = solid[(solid[:, 2] > .004) & (solid[:, 2] < .17)]
        m = low[:, :2].mean(0)
        a = np.linalg.svd(low[:, :2] - m, full_matrices=False)[2][0]
        self.a = a = a if a[1] < 0 else -a
        self.b = np.array([-a[1], a[0]])
        self.heel = m + a * (((low[:, :2] - m) @ a).min() + .002)

    def at(self, s, v):
        """s: along the shoe, 0 at the heel to 1 at the toe; v: m to its side"""
        return self.heel + np.multiply.outer(s * LONG, self.a) + np.multiply.outer(v, self.b)


def upper(foot, w, u):
    """grid of points (along, across, 3)"""
    G = np.zeros((len(S), len(u), 3))
    for k, s in enumerate(S):
        xy = foot.at(np.full(len(u), s), u * w[k])
        z = SOLE[k] + (TOP[k] - SOLE[k]) * rounded(s, .07, .16) * (1 - np.abs(u) ** 2.8) ** (1 / 2.2)
        G[k] = np.c_[xy, z]
    return G


def sole(foot, w, n=72):
    """grid of points: rings from the middle of its top, over the welt and down, to the middle of its underside"""
    ring = np.r_[np.c_[S, w], np.c_[S[::-1], -w[::-1]]]
    e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.c_[ring[:, 0] * LONG, ring[:, 1]], axis=0), axis=1))]
    q = np.linspace(0, e[-1], n + 1)
    s, v = np.interp(q, e, ring[:, 0]), np.interp(q, e, ring[:, 1])
    top, mid = np.interp(s, S, SOLE), foot.heel + foot.a * LONG / 2
    rows = [(-.9, top), (.03, top), (.045, top - .004), (.045, np.full(n + 1, .006)), (.02, np.full(n + 1, .001)), (-.9, np.full(n + 1, .001))]
    return np.stack([np.c_[mid + (foot.at(s, v) - mid) * (1 + g), z] for g, z in rows])


def over_laces(u):
    """(along, across): how much higher the upper would be if it held its laces: cloth lifted off that lies over them. Off the cords themselves it was
    pushed to and fro between their round sides, by 25 mm"""
    def hill(x, first, last, slope):
        return np.clip(np.minimum(x - first, last - x) / slope + 1, 0, 1)
    return .0046 * np.outer(hill(S, .49, .69, .05), hill(u, -.44, .44, .15))


def laces(foot, w, u, G):
    """(points, faces): four thin cords over the upper"""
    V, F, c, x = [], [], 0, np.linspace(-.42, .42, 13)
    th = np.linspace(0, 2 * np.pi, 9)
    round_ = .0022 * (np.cos(th)[None, :, None] * np.r_[foot.a, 0] + np.sin(th)[None, :, None] * [0, 0, 1.])
    for s in (.50, .56, .62, .68):
        k = int(round(s * 60))
        mid = np.c_[foot.at(np.full(13, s) + .02 * x, x * w[k]), np.interp(x, u, G[k, :, 2]) + .001]
        p, f = sheet(mid[:, None] + round_)
        V.append(p)
        F.append(f + c)
        c += len(p)
    return np.concatenate(V), np.concatenate(F)


def one(solid, whole):
    """solid: the points of the solid shoe on this side (metres). -> dict name -> (V, F)"""
    foot, w = Foot(solid), HALF * rounded(S)
    u = np.linspace(-1, 1, 41)
    u = np.sign(u) * (1 - (1 - np.abs(u)) ** 1.6)
    G = upper(foot, w, u)
    parts = {"upper": sheet(G), "sole": sheet(sole(foot, w)), "laces": laces(foot, w, u, G)}
    if whole:
        G[..., 2] += over_laces(u)
        parts = {"upper": sheet(G), "sole": parts["sole"]}
    return parts


def pair(B, whole=False):
    """B: the solid legs and ground in shoes -> name -> dict(V, F), both feet, faces turned outward; whole: for cloth to lie on, the laces one with the upper"""
    two = [one(B[np.sign(B[:, 0]) == s], whole) for s in (-1, 1)]
    res = {}
    for k in two[0]:
        (v, f), (p, q) = two[0][k], two[1][k]
        X, F = np.r_[v, p], np.r_[f, q + len(v)]
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        if k == "upper" and n[:, 2].sum() < 0 or k != "upper" and (X[F].mean(1) * n).sum() < 0:
            F = F[:, ::-1]
        res[k] = dict(V=X, F=F)
    return res
