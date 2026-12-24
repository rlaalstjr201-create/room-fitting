"""What test_lamp_shade.py holds lamp_shade.py against: simple bodies, scenes hung at random, and how much of a lamp straight lines worked out one by one say is seen.
Nothing here is taken from lamp_shade.py."""
import functools
import math

import numpy as np

import viewer_light as vl

TRUE_WAYS = []      # (300, 3) for each lamp: places spread over the same ellipse the page puts its three lamps on
for x_, y_, z_, _, size_ in vl.LAMPS:
    k_ = np.arange(300)
    q_, a_ = size_ * np.sqrt((k_ + 0.5) / 300), 2.4 * k_
    w_ = np.c_[x_ + q_ * np.cos(a_), y_ + q_ * np.sin(a_) - 0.9, z_ + q_ * np.sin(a_ + 2)]
    TRUE_WAYS.append(w_ / np.linalg.norm(w_, axis=1)[:, None])


def sheet(middle, u, v, n):
    """a square of (n + 1)^2 points spanned by u and v: points, triangles, normals"""
    a = np.linspace(-1, 1, n + 1)
    x, y = (q.ravel() for q in np.meshgrid(a, a, indexing="ij"))
    k = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    p, q, s, t = (z.ravel() for z in (k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]))
    normal = np.cross(u, v)
    return middle + x[:, None] * u + y[:, None] * v, np.r_[np.c_[p, q, s], np.c_[p, s, t]], np.tile(normal / np.linalg.norm(normal), (len(x), 1))


def ball(radius, n=90):
    """a closed round body about (0, 0.9, 0)"""
    a, b = (x.ravel() for x in np.meshgrid(np.linspace(0, math.pi, n), np.linspace(0, 2 * math.pi, 2 * n), indexing="ij"))
    N = np.c_[np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)]
    k = np.arange(2 * n * n).reshape(n, 2 * n)
    p, q, s, t = (z.ravel() for z in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    return N * radius + [0, 0.9, 0], np.r_[np.c_[p, q, s], np.c_[p, s, t]], N


def by_lines(P, N, cards, way):
    """(point, side): the share of one lamp's 300 places that no card hides, each by how squarely it falls"""
    out = np.zeros((len(P), 2))
    clear = np.ones((len(P), len(way)), bool)
    for middle, u, v in cards:
        n = np.cross(u, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((middle - P) @ n)[:, None] / (way @ n)[None]
            at = P[:, None] + t[..., None] * way[None] - middle
            clear &= ~((t > 1e-4) & (abs(at @ u) < u @ u) & (abs(at @ v) < v @ v))
    for side in range(2):
        w = np.maximum(N @ way.T * (1 - 2 * side), 0)
        out[:, side] = (w * clear).sum(1) / np.maximum(w.sum(1), 1e-9)
    return out


@functools.lru_cache(1)
def scene(seed):
    """(a wall with points 50 mm apart, two cards before it at random), places on the wall, and what straight lines say each sees, for each choice of the cards: (lamp, point, side)"""
    r = np.random.default_rng(seed)
    turn = r.uniform(0, 2 * math.pi)
    u, v = 0.2 * np.array([math.cos(turn), 0, math.sin(turn)]), np.array([0, 0.2, 0])
    middle = np.array([0, 0.9, 0])
    wall = sheet(middle, u, v, 8)
    away = wall[2][0] * r.choice([-1, 1])
    cards = [(middle + away * r.uniform(0.05, 0.2) + u * r.uniform(-0.5, 0.5) + v * r.uniform(-0.3, 0.8), u * r.uniform(0.3, 0.6), v * r.uniform(0.3, 0.6)) for _ in range(2)]
    at = r.uniform(-0.92, 0.92, (500, 2))
    P = middle + at[:, :1] * u + at[:, 1:] * v
    n = np.tile(wall[2][0], (len(P), 1))
    return [wall, *(sheet(*c, 9) for c in cards)], P, [[by_lines(P, n, shown, way) for way in TRUE_WAYS] for shown in ([], cards[:1], cards[1:], cards)]


def on(V, F, P):
    """for places P on a flat piece: what gives what the page draws there from what each of its points has"""
    a, b, c = (V[F[:, k]] for k in range(3))
    e, f = b - a, c - a
    ee, ef, ff = (e * e).sum(1), (e * f).sum(1), (f * f).sum(1)
    de, df = (P @ q.T - (a * q).sum(1) for q in (e, f))
    s, t = (ff * de - ef * df) / (ee * ff - ef ** 2), (ee * df - ef * de) / (ee * ff - ef ** 2)
    k = np.minimum(np.minimum(s, t), 1 - s - t).argmax(1)
    s, t = (np.take_along_axis(q, k[:, None], 1)[:, :, None] for q in (s, t))
    return lambda x: x[F[k, 0]] * (1 - s - t) + x[F[k, 1]] * s + x[F[k, 2]] * t


def as_pieces(meshes):
    return [(dict(V=V, N=N), F) for V, F, N in meshes]


def joined(meshes):
    """several meshes as one"""
    at = np.cumsum([0] + [len(V) for V, _, _ in meshes])
    return np.vstack([V for V, _, _ in meshes]), np.vstack([F + a for (_, F, _), a in zip(meshes, at)]), np.vstack([N for _, _, N in meshes])
