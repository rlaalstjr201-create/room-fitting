"""Legs and ground as one surface. The solver lets no fixed point go through its floor, so the shoes are the ground
itself, risen into their shape under the hem. Each leg ends in a tube of RINGS rings from CUT down to the ground, inside the leg's own outline there."""
import numpy as np
import trimesh
from matplotlib.path import Path
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from body_cross import crossings

CUT, RINGS, STEP, LIFT = .17, 10, .012, .22      # m: where the legs end; rings; between ground points; how high the legs wait
APART = .001      # m: the least from a leg's outline to the middle between the legs
EVEN = (0, .1, .2, .35, .5, 1)      # how far the outlines' points are spaced evenly, the least that gives a whole surface: it twists the tube a little


def height(xy, V, F):
    """the highest the surface stands over each point of the ground (0 where nothing does)"""
    T = V[F]
    T = T[T[:, :, 2].min(1) < CUT]
    out, tree, c = np.zeros(len(xy)), cKDTree(xy), T.mean(1)
    r = np.linalg.norm(T[:, :, :2] - c[:, None, :2], axis=2).max(1)
    for t, m, q in zip(T, c, r):
        i = tree.query_ball_point(m[:2], q + 1e-6)
        A = np.c_[t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]]
        if not i or abs(np.linalg.det(A)) < 1e-12:
            continue
        w = np.linalg.solve(A, (xy[i] - t[0, :2]).T).T
        ok = (w >= -1e-6).all(1) & (w.sum(1) <= 1 + 1e-6)
        z = t[0, 2] + w @ (t[1:, 2] - t[0, 2])
        i = np.array(i)[ok]
        out[i] = np.maximum(out[i], np.minimum(z[ok], CUT - .05))
    return out


def heel(ring, V):
    """each point of the leg's outline, moved out to where the heel and the ankle together end on the ground: the heel is inside the trouser leg from the
    start, only the shoe's front comes up under the hem"""
    side = np.sign(ring[:, 0].mean())
    low = V[(V[:, 2] < .07) & (V[:, 0] * side > 0) & (V[:, 1] > ring[:, 1].min())][:, :2]
    P = np.r_[ring, low]
    P = P[ConvexHull(P).vertices]
    m, out = ring.mean(0), np.empty_like(ring)
    A, D = P - m, np.roll(P, -1, 0) - P
    for i, d in enumerate(ring - m):
        n = np.linalg.norm(d)
        d = d / n
        det = d[0] * -D[:, 1] + d[1] * D[:, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        t = (A[:, 0] * -D[:, 1] + A[:, 1] * D[:, 0]) / det
        u = (d[0] * A[:, 1] - d[1] * A[:, 0]) / det
        out[i] = m + d * (max(t[(t > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)].max(), n) + .003)
    return out


def crowd(g, holes):
    """ground points inside the circle over one of the outline's edges: they would keep that edge out of the triangulation"""
    a, b = np.concatenate(holes), np.concatenate([np.roll(h, -1, 0) for h in holes])
    near = np.zeros(len(g), bool)
    for p, q in zip(a, b):
        near |= np.linalg.norm(g - (p + q) / 2, axis=1) <= np.linalg.norm(p - q) / 2 + 1e-9
    return near


def in_hole(X, T, holes):
    """which triangles lie in a hole. One with all its corners on a hole's own outline is judged by which way round they come: a sliver there has its middle
    on the line itself, and one judged wrong left the surface open"""
    m = X[T].mean(1)
    inside, n = np.any([Path(h).contains_points(m) for h in holes], 0), 0
    for h in holes:
        own = ((T >= n) & (T < n + len(h))).all(1)
        a = X[np.sort(T[own], 1)]
        u, v = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
        inside[own] = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] > 0
        n += len(h)
    return inside


def open_lines(F):
    """how many closed lines the edges with a face on one side only make; None where the faces do not make a surface (an edge used twice the same way, a line
    that does not close)"""
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    have = set(map(tuple, e.tolist()))
    o = [(a, b) for a, b in have if (b, a) not in have]
    nxt, n = dict(o), 0
    if len(have) != len(e) or len(nxt) != len(o) or set(nxt) != set(nxt.values()):
        return None
    while nxt:
        a, n = next(iter(nxt)), n + 1
        while a in nxt:
            a = nxt.pop(a)
    return n


def cut_legs(V, F):
    """(points, faces, the two outlines at the cut, each running left round): the body above CUT"""
    V = np.asarray(V, float)      # in float32 two faces cut one edge at two points, and the outline comes apart
    v, f = trimesh.intersections.slice_faces_plane(V, F, np.array([0., 0, 1]), np.array([0, 0, CUT]))[:2]
    top = trimesh.Trimesh(v, f, process=True)
    P = top.vertices.copy()
    e, c = np.unique(np.sort(top.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True)
    e = e[c == 1]
    nxt = {}
    for a, b in e[(P[e][:, :, 2] < CUT + 1e-6).all(1)]:
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    loops, left = [], set(nxt)
    while left:
        loop = [min(left)]
        while loop[-1] in left:
            left.discard(loop[-1])
            loop += [x for x in nxt[loop[-1]] if x in left][:1]
        loops.append(loop)
    assert len(loops) == 2, f"{len(loops)} legs"
    turn = [np.sum(P[q, 0] * np.roll(P[q, 1], -1) - P[q, 1] * np.roll(P[q, 0], -1)) for q in loops]
    return P, top.faces.copy(), [q if t > 0 else q[::-1] for q, t in zip(loops, turn)]


def sheet(holes, ids, n):
    """(points, faces) of the flat ground round the holes; ids: the holes' points as they are numbered already, n: the first free number"""
    g = np.stack(np.meshgrid(np.arange(-.55, .55, STEP), np.arange(-.55, .45, STEP)), 2).reshape(-1, 2)
    rim = np.concatenate(holes)
    g = g[(cKDTree(rim).query(g)[0] > .7 * STEP) & ~np.any([Path(h).contains_points(g) for h in holes], 0)]
    g = g[~crowd(g, holes)]
    X = np.r_[rim, g]
    T = Delaunay(X).simplices
    T = T[~in_hole(X, T, holes)]
    a = X[T]
    flip = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return np.c_[g, np.zeros(len(g))], np.r_[np.concatenate(ids), np.arange(n, n + len(g))][T]


def respaced(ring):
    """the same outline with its points at even distances: a long side beside a short one at a corner is lost in the triangulation"""
    r = np.r_[ring, ring[:1]]
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]
    to = np.linspace(0, at[-1], len(ring), endpoint=False)
    return np.c_[np.interp(to, at, r[:, 0]), np.interp(to, at, r[:, 1])]


def outlines(P, loops, V, even=0):
    """where each leg's tube ends on the ground, each on its own side of the middle between them; even: how far its points are spaced evenly, 0 to 1.
    Legs that overlap sideways are refused, however far one is before the other: the shoes tell left from right by the sign of x"""
    rings = [P[L][:, :2] for L in loops]
    left = int(rings[1][:, 0].mean() > rings[0][:, 0].mean())
    apart = rings[left][:, 0].min() - rings[1 - left][:, 0].max()
    assert apart >= 2 * APART, f"only {apart * 1000:.1f} mm sideways between the ankles: the feet must stand side by side, not one before the other"
    mid = rings[left][:, 0].min() - apart / 2
    out = []
    for i, ring in enumerate(rings):
        wide = heel(ring, V)
        wide[:, 0] = np.maximum(wide[:, 0], mid + APART) if i == left else np.minimum(wide[:, 0], mid - APART)
        out.append(wide * (1 - even) + respaced(wide) * even)
    return out


def surface(V, F, even=0):
    """(points with the tubes drawn flat on the ground, faces, how far down its tube each point is (-1: the leg itself), how far out it goes there,
    whether it is whole)"""
    P, F, loops = cut_legs(V, F)
    lines = open_lines(F)      # the legs' two, and those of the body's top
    pts, faces, share, away, holes, ids, n = [P], [F], [np.full(len(P), -1.)], [np.zeros_like(P)], [], [], len(P)
    for L, wide in zip(loops, outlines(P, loops, V, even)):
        q, k, prev = P[L] * [1, 1, 0], len(L), np.array(L)
        wide = np.c_[wide, np.zeros(k)]
        for j in range(1, RINGS + 1):
            now = np.arange(n, n + k)
            n += k
            pts.append(q)
            away.append(wide - q)
            share.append(np.full(k, j / RINGS))
            a, b = np.roll(prev, -1), np.roll(now, -1)
            faces += [np.c_[prev, now, b], np.c_[prev, b, a]]
            prev = now
        holes.append(wide[:, :2])
        ids.append(prev)
    g, T = sheet(holes, ids, n)
    faces = np.concatenate(faces + [T])
    return (np.concatenate(pts + [g]), faces, np.r_[np.concatenate(share), np.ones(len(g))], np.concatenate(away + [np.zeros_like(g)]),
            lines is not None and open_lines(faces) == lines - 2 + 1)


def poses(V, F):
    """(3 poses of the points, faces): lifted over flat ground, down on flat ground, standing in shoes"""
    for even in EVEN:
        P, faces, s, away, whole = surface(V, F, even)
        if whole:
            break
    assert whole, "the surface of legs and ground is not whole"
    tube = s >= 0
    shoe = np.zeros(len(P))
    shoe[tube] = height((P + away)[tube, :2], V, F)

    def pose(lift, grow):
        Q = P.copy()
        Q[~tube, 2] += lift
        high = (1 - s) * (CUT + lift)
        w = np.clip((.10 - high) / .04, 0, 1)
        w = w * w * (3 - 2 * w)
        Q[tube] += (away * w[:, None])[tube]
        Q[tube, 2] = (high + s * shoe * grow)[tube]
        return Q
    P = np.stack([pose(LIFT, 0), pose(0, 0), pose(0, 1)])
    made = faces[(P[1][faces][:, :, 2] <= CUT + 1e-9).all(1)]      # tubes and ground: what the legs above them do is the body's affair
    n = len(crossings(P[2], made)[0])
    assert n == 0, f"the ground under these legs goes through itself in {n} places: the feet are turned too far out"
    return P, faces
