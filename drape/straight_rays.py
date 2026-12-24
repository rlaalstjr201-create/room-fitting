"""Which points see the open along given ways, by exact meetings of rays and triangles: opened(V, F, P, D) -> (way, point) of bool.
For one way at a time the triangles are dropped into the squares of a grid that lies square to it, and each point is tried against those over
its own square. (bounce.first_seen looks for points spread over the surfaces, at 1.5 mm: an eye behind its lid was a quarter too dark.)"""
import numpy as np
from numba import njit, prange

CELL = 0.003      # m, the grid's squares: with 2 or 4 mm it takes longer
START = 0.0004      # m: what is met nearer than this is the point's own surface, or one it lies on


@njit(cache=True)
def frame(d):
    """two ways square to d and to one another"""
    e = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.7 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, e)
    u /= np.sqrt((u * u).sum())
    return u, np.cross(d, u)


@njit(cache=True)
def turned(X, u, w, d):
    """X in the frame of one way: across, across, along"""
    out = np.empty_like(X)
    for i in range(len(X)):
        for k, a in enumerate((u, w, d)):
            out[i, k] = X[i, 0] * a[0] + X[i, 1] * a[1] + X[i, 2] * a[2]
    return out


@njit(cache=True)
def squares(T, F, low, wide, tall):
    """(start of each square's list, the lists): the triangles over each square of the grid"""
    count = np.zeros(wide * tall + 1, np.int64)
    entries = np.empty(0, np.int32)
    for fill in (False, True):
        if fill:
            count = running(count)
            entries = np.empty(count[-1], np.int32)
            at = count.copy()
        for t in range(len(F)):
            a, b, c = T[F[t, 0]], T[F[t, 1]], T[F[t, 2]]
            x0 = int((min(a[0], b[0], c[0]) - low[0]) / CELL)
            x1 = int((max(a[0], b[0], c[0]) - low[0]) / CELL)
            y0 = int((min(a[1], b[1], c[1]) - low[1]) / CELL)
            y1 = int((max(a[1], b[1], c[1]) - low[1]) / CELL)
            for x in range(max(x0, 0), min(x1, wide - 1) + 1):
                for y in range(max(y0, 0), min(y1, tall - 1) + 1):
                    if fill:
                        entries[at[x * tall + y]] = t
                        at[x * tall + y] += 1
                    else:
                        count[x * tall + y] += 1
    return count, entries


@njit(cache=True)
def running(count):
    """from how many are in each square to where each square's list starts"""
    out = np.zeros_like(count)
    for i in range(1, len(count)):
        out[i] = out[i - 1] + count[i - 1]
    return out


@njit(cache=True)
def met(x, y, z, t):
    """does the way straight up from x, y, z go through the triangle t (its corners one after another), further than START? Edge on, it is not met"""
    if max(t[2], t[5], t[8]) <= z + START:
        return False
    d1 = (t[3] - t[0]) * (y - t[1]) - (t[4] - t[1]) * (x - t[0])
    d2 = (t[6] - t[3]) * (y - t[4]) - (t[7] - t[4]) * (x - t[3])
    d3 = (t[0] - t[6]) * (y - t[7]) - (t[1] - t[7]) * (x - t[6])
    if (d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0):
        return False
    whole = d1 + d2 + d3
    return whole != 0 and (d2 * t[2] + d3 * t[5] + d1 * t[8]) / whole > z + START


@njit(cache=True)
def one_way(V, F, P, d, out):
    """opened for one way"""
    u, w = frame(d)
    T, Q = turned(V, u, w, d), turned(P, u, w, d)
    low = np.array([Q[:, 0].min(), Q[:, 1].min()])      # the grid lies over the points asked about: few of them take little time
    wide, tall = int((Q[:, 0].max() - low[0]) / CELL) + 1, int((Q[:, 1].max() - low[1]) / CELL) + 1
    start, entries = squares(T, F, low, wide, tall)
    near = np.empty((len(entries), 9), np.float32)      # each list's triangles side by side, their far ends: else most of the time goes in fetching them
    for k in range(len(entries)):
        f = F[entries[k]]
        for c in range(3):
            near[k, 3 * c], near[k, 3 * c + 1], near[k, 3 * c + 2] = T[f[c], 0] - low[0], T[f[c], 1] - low[1], T[f[c], 2]
    for i in range(len(Q)):
        px, py = Q[i, 0] - low[0], Q[i, 1] - low[1]
        x, y = int(np.floor(px / CELL)), int(np.floor(py / CELL))
        out[i] = True
        if 0 <= x < wide and 0 <= y < tall:
            for k in range(start[x * tall + y], start[x * tall + y + 1]):
                if met(px, py, Q[i, 2], near[k]):
                    out[i] = False
                    break


@njit(parallel=True, cache=True)
def opened(V, F, P, D):
    """(way, point): does the point see the open that way, past every triangle?"""
    out = np.ones((len(D), len(P)), np.bool_)
    if len(F) and len(P):
        for q in prange(len(D)):
            one_way(V, F, P, D[q], out[q])
    return out
