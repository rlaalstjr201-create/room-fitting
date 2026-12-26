"""How a body gets into a pair of trousers: the way the body, the ground, the shoes and the held waistband go, second by second, for nedo_wear.py.
The shoes stand on the ground first and the trousers come down over them with the legs in; then the shoes' fronts rise into place. Down on flat ground
first, the hem lay on it and the rising shoe rolled it up inside the leg (jeans32, 2026-12-26). Last, body, floor and band are shaken together, as one
shakes the legs into place: the folds the drop makes by chance froze as they were. Metres and seconds."""
import numpy as np
from scipy.spatial import cKDTree

POSE = .02, .4      # straight legs, as sewn, into the stance the trousers are put on in
SHOES = .4, 1.4      # the shoes come up under it, their fronts dropped
DOWN = 1.4, 3.4      # the trousers come down
TOES = 3.4, 4.4      # the shoes' fronts rise
PULLED = 3.6, 4.6      # the band is pulled up by `hoist`, for trousers that ask for it
SHAKEN = 4.6, 6.1      # twice a second, dying away
END = 8.0
STEPS = 20


def ease(x):
    return .5 - .5 * np.cos(np.pi * x)


def steps(start, way, when, n=STEPS):
    """[(pose, from, to)]: from `start` along `way`, slow at both ends, in n straight pieces"""
    a, b = when
    return [(start + way * ease((i + 1) / n), a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]


def loops(F):
    """the openings of a mesh, each as its points in order"""
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    have = set(map(tuple, e.tolist()))
    rim = [(b, a) for a, b in have if (b, a) not in have]
    ahead, found = dict(rim), []
    if len(ahead) < len(rim):
        raise SystemExit("trouser_motion: two openings of the mesh share a point")
    while ahead:
        a = next(iter(ahead))
        loop = [a]
        while ahead[loop[-1]] != a:
            loop.append(ahead[loop[-1]])
        [ahead.pop(i) for i in loop]
        found.append(loop)
    return found


def solid_ground(F, poses, down=1):
    """the ground sheet closed by a point half a metre under it: NeDO asks what is inside (its own fan would lie in the sheet)"""
    ring = max(loops(F), key=lambda q: np.ptp(poses[down][q, 0]))
    n = poses.shape[1]
    fan = np.array([(ring[i], ring[(i + 1) % len(ring)], n) for i in range(len(ring))])
    apex = poses[:, ring].mean(1, keepdims=True) - [0, 0, .5]
    return np.r_[F, fan], np.concatenate([poses, apex], 1)


def with_skin(X, L, H):
    """how far the skin beside each point X goes when the body goes from L to H: the held band goes with it, as a belt does. Held still while the body
    took its stance, the skin came 0.7 mm through it (jeans14)"""
    w, i = cKDTree(L).query(X, k=6)
    w = 1 / (w + 1e-3) ** 2
    return ((H - L)[i] * (w / w.sum(1, keepdims=True))[:, :, None]).sum(1)


def swing(t):
    """-1 to 1: how far to the side they are shaken"""
    when = np.linspace(*SHAKEN, 31)
    return np.interp(t, when, np.sin(4 * np.pi * (when - when[0])) * (1 - (when - when[0]) / (when[-1] - when[0])))


def body(J, shake):
    """(the start, its triangles with solid ground, [(pose, from, to)], the stance). J: the job; shake: m, x y z"""
    extra = [J[k].astype(float) for k in ("straight", "shod", "toe")]
    F, P = solid_ground(J["BF"].astype(np.int64), np.stack([*J["poses"].astype(float), *extra]))
    lifted, _, worn, straight, shod, toe = P
    go = [(lifted, *POSE), *steps(lifted, toe - lifted, SHOES, 10), *steps(toe, worn - shod, DOWN)]
    a, b = TOES
    go += [(worn + (toe - shod) * (1 - ease((i + 1) / STEPS)), a + (b - a) * i / STEPS, a + (b - a) * (i + 1) / STEPS) for i in range(STEPS)]
    if np.any(shake):
        when = np.linspace(*SHAKEN, 31)
        go += [(worn + shake * swing(t), s, t) for s, t in zip(when, when[1:])]
    return straight, F, go, lifted


def band(skin, lift, higher, shake, hoist=0):
    """time -> how far each held point has been carried. It comes down with the body, `higher` less than all the way: worn higher so, and not pulled up
    afterwards, which drags the hem back over the shoe and rolls it (jeans26, 27, 29). hoist: m let down further first and then pulled up by the band, as one
does; it took the twist out of a low elastic waist (check16, 2026-12-26)"""
    a, b = DOWN
    when, how = np.linspace(a, b, STEPS + 1), [ease(i / STEPS) for i in range(STEPS + 1)]

    def path(t):
        up = hoist * ease(np.clip((t - PULLED[0]) / (PULLED[1] - PULLED[0]), 0, 1))
        return skin * np.interp(t, POSE, [0, 1]) + [0, 0, (higher - hoist - lift) * np.interp(t, when, how) + up] + shake * swing(t)
    return path
