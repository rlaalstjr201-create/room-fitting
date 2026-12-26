"""Our cloth's own numbers for NeDO (github.com/zhojyu/nedo), the same energies ppf_cloth.py gives the ppf solver. Its network only sees an energy's
slope, so the energy can be changed without training it again.
  membrane, per area:  K/2 ((|Fu|-1)^2 + (|Fv|-1)^2) + G/2 (Fu.Fv)^2      put into NeDO's source by swap()
  bending, per hinge:  1/2 (B/0.75) |e|^2/(A1+A2) angle^2                 NeDO's own form, our weight
Not carried over: bending that differs between the threads; their mean goes in."""
import os

import numpy as np

HINGE = .75      # ppf_cloth.py's BEND_B: a strip of such hinges bends as a sheet of stiffness B
STRETCHING = '''@wp.func
def stretching(a: wp.vec3, b: wp.vec3, dm00: float, dm10: float, dm01: float, dm11: float,
               area: float, mu: float, bulk: float, slope: float,
               compute_values: bool, compute_gradients: bool):
    """bodyscan's cloth: mu carries K, bulk carries G; slope is not used"""
    fu, fv = a * dm00 + b * dm10, a * dm01 + b * dm11
    lu, lv, c = wp.max(wp.length(fu), 1e-8), wp.max(wp.length(fv), 1e-8), wp.dot(fu, fv)
    value = 0.0
    g1, g2 = wp.vec3(0.0), wp.vec3(0.0)
    if compute_values:
        value = area * (0.5 * mu * ((lu - 1.0) * (lu - 1.0) + (lv - 1.0) * (lv - 1.0)) + 0.5 * bulk * c * c)
    if compute_gradients:
        p0 = area * (mu * (1.0 - 1.0 / lu) * fu + bulk * c * fv)
        p1 = area * (mu * (1.0 - 1.0 / lv) * fv + bulk * c * fu)
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


'''


def swap(nedo):
    """NeDO's stretching() replaced in its source: call it before anything of NeDO is imported"""
    path = os.path.join(nedo, "nedo", "energy", "kernels.py")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    a, b = (source.find("@wp.func\ndef " + name + "(") for name in ("stretching", "normal_derivative"))
    if not 0 <= a < b:
        raise SystemExit(f"nedo_energy: {path} is not the source this was written for, or only half of it")
    if source[a:b] == STRETCHING:
        return
    with open(path + ".new", "w", encoding="utf-8") as f:
        f.write(source[:a] + STRETCHING + source[b:])
    os.replace(path + ".new", path)


def fabric(f):
    """measured values -> K, G (N/m), B (N m), rho (kg/m2), as ppf_cloth.params reads them"""
    K = (f["Ew"] + f["Ef"]) / 2
    G = 1 / max(4 / f["Eb"] - 1 / f["Ew"] - 1 / f["Ef"], 1 / K)
    B = 4.5 * (f["Bw"] + f["Bf"] + 2 * f["Bb"]) / 4 if "Bb" in f else (f["Bw"] + f["Bf"]) / 2
    return K, G, B, f["rho"]


def rest(uv, F, layers=None):
    """each triangle's shape in the pattern, not where the cloth stands: (inverse of its edges, area, area times its layers).
    uv (faces, 3, 2), m; layers: per point, how many are sewn together there. The pull and the weight go by the last, the bending by the plain area"""
    D = np.stack([uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], 2).astype(float)
    area = .5 * np.abs(np.linalg.det(D))
    assert area.min() > 0, "a triangle of the pattern has no area"
    return np.linalg.inv(D), area, area if layers is None else area * np.asarray(layers, float)[F].mean(1)


def masses(F, thick, rho, points):
    """kg at each point: a third of every triangle around it"""
    return np.bincount(F.ravel(), np.repeat(thick * rho / 3, 3), points)


def hinges(uv, F, pairs, shared, area, B, stiff=None):
    """the bending weight of each hinge. pairs: its two triangles; shared: its edge's two points; stiff: per point, how many times B"""
    L = np.zeros(len(pairs))
    row = np.arange(len(pairs))
    for side in (0, 1):      # a seam's edge has another length on each side of it
        t = F[pairs[:, side]]
        i, j = ((t == shared[:, [k]]).argmax(1) for k in (0, 1))
        L += .5 * np.linalg.norm(uv[pairs[:, side]][row, i] - uv[pairs[:, side]][row, j], axis=1)
    weight = B / HINGE * L ** 2 / area[pairs].sum(1)
    return weight if stiff is None else weight * np.asarray(stiff)[shared].mean(1)


def batches(steps, last, most=10):
    """[(from, to)]: the steps in batches of `most` or fewer, one of them ending just `last` steps before the end"""
    marks = sorted({*range(0, steps, most), max(0, steps - last), steps})
    return list(zip(marks, marks[1:]))


def closed(F, poses):
    """the body with its cuts (chin, knees) closed by a fan, so that inside and outside are defined. poses (times, points, 3)"""
    from trouser_motion import loops
    n, fans, middles = poses.shape[1], [F], [poses]
    for k, loop in enumerate(loops(F)):
        fans.append(np.array([(a, b, n + k) for a, b in zip(loop, loop[1:] + loop[:1])]))
        middles.append(poses[:, loop].mean(1, keepdims=True))
    return np.concatenate(fans), np.concatenate(middles, 1)


def keys(start, moves, seconds):
    """[(pose, from, to)] one after another -> (times, poses): between two moves it stands still"""
    times, poses = [0.], [start]
    for X, a, b in moves:
        if a > times[-1] + 1e-9:
            times.append(a)
            poses.append(poses[-1])
        times.append(b)
        poses.append(X)
    return [*times, max(seconds, times[-1]) + 1], np.stack([*poses, poses[-1]])
