"""Cords and bindings sewn on a panel, as things of their own: a flat tape, as wide as the photo shows it, that stands on the worn cloth. Drawn into the
cloth's picture they look printed (blind judges, LOG.md 2026-12-26)."""
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

THICK = .3      # of its width: a cord's or a folded ribbon's thickness
STEP = .1      # cm along it
AROUND = 16
SMOOTH = .5      # cm: its middle is read over so much
TAUT = 1.5      # cm: on the cloth it spans folds as narrow as this
LONG, THIN = 5., .4      # cm: nothing shorter or narrower is a tape
LOOP = .052, .0013      # m: how far the loop of a hem's cord hangs, half the cord's width: read off a worn photo (oheshio_pants)
STOPPER = .0055, .017      # m: half its width, its length; by the same photo
BELOW = 10      # cm: a cord and a pocket begin no farther under the waist; a dark place that begins lower is the shadow of a fold
INTO = 5      # cm: a tape that would leave its panel within so much goes on into the seam there
BESIDE = .8      # cm: farther from every point of the panel the picture is not the cloth's


def things(on, shown, fine, corner, UV, outward):
    """[{"path": (n, 2) cm in the pattern, "half": cm, "colour": 0..1 (3)}] for each long piece of the mask `on` of a panel's picture `shown`, fine px
    a cm, whose first pixel lies at `corner` (x, y) cm; UV: the panel's points, cm; outward: into_seam()'s"""
    y, x = np.nonzero(on)
    if not len(y):
        return []
    cloth = np.zeros_like(on)
    cloth[y, x] = cKDTree(UV).query(np.c_[corner[0] + x / fine, corner[1] - y / fine])[0] < BESIDE
    lab, n = nd.label(cloth)
    out = []
    for k, (rows, cols) in enumerate(nd.find_objects(lab)):
        piece = lab[rows, cols] == k + 1
        wide = piece.sum(1)
        if len(piece) < LONG * fine or np.median(wide) < THIN * fine or len(piece) < 3 * np.median(wide):      # a stripe's end, or a patch
            continue
        if UV[:, 1].max() - (corner[1] - rows.start / fine) > BELOW:
            continue
        middle = nd.gaussian_filter1d((piece * np.arange(piece.shape[1])).sum(1) / wide, SMOOTH * fine, mode="nearest")
        at = np.arange(0, len(piece), max(int(STEP * fine), 1))
        path = np.c_[corner[0] + (cols.start + middle[at]) / fine, corner[1] - (rows.start + at) / fine]
        out.append(dict(path=into_seam(path, UV, outward), half=np.median(wide) / 2 / fine, colour=np.median(shown[rows, cols][piece], 0) / 255))
    return out


def into_seam(path, UV, outward):
    """the path, each end carried on along its own curve to the side seam, if that is near: a pocket's binding is caught there; a cord's end hangs free.
    outward: +1 when the side seam lies at the panel's greater x"""
    near, bend = cKDTree(UV), np.polyfit(path[:, 1], path[:, 0], 2)
    middle, top = UV[:, 0].mean(), UV[:, 1].max()
    for turn in (1, -1):
        P = path[::turn]
        y = P[-1, 1] + np.sign(P[-1, 1] - P[0, 1]) * np.arange(1, int(INTO / STEP) + 1) * STEP
        more = np.c_[np.polyval(bend, y) + P[-1, 0] - np.polyval(bend, P[-1, 1]), y]
        gone = (near.query(more)[0] > .75 * BESIDE) & (outward * (more[:, 0] - middle) > 0) & (y < top)
        if gone.any():
            path = np.r_[P, more[:gone.argmax()]][::turn]
    return path


def normals(V, F):
    n, face = np.zeros_like(V), np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], face)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def tape(path, out, half, thick):
    """(points, triangles) of a flat tape along `path` (m), its face looking `out`; half its width and half its thickness, m. Its ends are closed"""
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    out = out - (out * t).sum(1, keepdims=True) * t
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    w = np.linspace(0, 2 * np.pi, AROUND, endpoint=False)
    c, s = (np.sign(f) * np.abs(f) ** .6 for f in (np.cos(w), np.sin(w)))      # nearly a rectangle, its edges round
    V = (path[:, None] + half * c[None, :, None] * np.cross(t, out)[:, None] + thick * s[None, :, None] * out[:, None]).reshape(-1, 3)
    i = np.arange(len(V)).reshape(-1, AROUND)
    p, q, r, u = i[:-1].ravel(), i[1:].ravel(), np.roll(i[1:], -1, 1).ravel(), np.roll(i[:-1], -1, 1).ravel()
    fan = np.arange(1, AROUND - 1)
    F = np.r_[np.c_[p, q, r], np.c_[p, r, u], np.c_[0 * fan, fan, fan + 1], np.c_[0 * fan, fan + 1, fan] + i[-1, 0]]
    a = V[F] - path.mean(0)
    return V, F if (a[:, 0] * np.cross(a[:, 1], a[:, 2])).sum() > 0 else F[:, ::-1]


def worn(thing, UV, V, N):
    """tape() of a thing on the worn panel: UV (cm), V (m) and N are its points and their normals, out of the leg. None where the cloth is not"""
    at = LinearNDInterpolator(UV, np.c_[V, N])(thing["path"])
    at = at[np.isfinite(at[:, 0])]
    if len(at) < 2:
        return None
    smooth = nd.gaussian_filter1d(at, TAUT / STEP, axis=0, mode="nearest")
    P, out = smooth[:, :3], smooth[:, 3:] / np.linalg.norm(smooth[:, 3:], axis=1, keepdims=True)
    over = nd.maximum_filter1d(np.maximum(((at[:, :3] - P) * out).sum(1), 0), int(2 * TAUT / STEP), mode="nearest")      # it lies on the folds, not in them
    thick = THICK * thing["half"] / 100
    return tape(P + (nd.gaussian_filter1d(over, TAUT / STEP / 2, mode="nearest") + thick)[:, None] * out, out, thing["half"] / 100, thick)


def loop(at, out):
    """[(points, triangles)] of the loop of cord and its stopper that hang from a hem at `at` (m, the ground is 0), `out` of the leg; it lies
    down on the ground"""
    hang, thin = LOOP
    fat, long = STOPPER
    out = np.array([out[0], out[1], 0]) / np.hypot(out[0], out[1])
    s, fall = np.linspace(0, hang, 40), max(at[2] - .8 * fat, 0)
    down, flat = np.minimum(s, fall), np.maximum(s - fall, 0)
    middle = at + .006 * out + down[:, None] * [0, 0, -1] + flat[:, None] * out
    middle[:, 2] = np.maximum(middle[:, 2], .8 * fat)
    middle = nd.gaussian_filter1d(middle, 2, axis=0, mode="nearest")
    t = np.clip((s - long) / (hang - long), 0, 1)
    wide = .0016 + .0075 * np.sin(np.pi * np.sqrt(t))      # the two strands lie together in the stopper and part under it
    along = np.array([-out[1], out[0], 0])
    ring = nd.gaussian_filter1d(np.r_[middle + wide[:, None] * along, (middle - wide[:, None] * along)[::-1]], 1.5, axis=0, mode="nearest")
    face, body = np.cross(np.gradient(middle, axis=0), along), s <= long
    return [tape(ring, np.r_[face, face[::-1]], thin, thin), tape(middle[body], face[body], fat, .8 * fat)]
