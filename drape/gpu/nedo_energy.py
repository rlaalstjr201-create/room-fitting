"""Our cloth's own numbers for NeDO (github.com/zhojyu/nedo), the same energies ppf_cloth.py gives the ppf solver. Its network only sees an energy's
slope, so the energy can be changed without training it again.
  membrane, per area:  K/2 ((|Fu|-1)^2 + (|Fv|-1)^2) + G/2 (Fu.Fv)^2      put into NeDO's source by swap()
  bending, per hinge:  1/2 (B/0.75) |e|^2/(A1+A2) (angle - rest)^2        NeDO's own form, our weight, and a rest angle for pressed seams
  where the threads grip each other (fabric's "grip"), per hinge besides:  weight r g^2 log cosh((angle - rest) / g)
      woven cloth bent a little is stiffer than bent far: until they slide its threads hold each other. It is 1 + r times as stiff at first, and no more
      than a moment of `grip` (N m per m of fold) stiffer than B when bent far: the KES bending test's HB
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


# a pressed seam opens the way it was pressed from wherever it stands, all but SHUT short of folded shut the other way: from there it goes through shut.
# By the shorter way round, a seam pressed by 150 degrees and bent in by 31 was folded shut inward (4 of the jeans' at the crotch, 2026-12-27)
SHUT = .25
TURNED = f'''        angle = wp.atan2(sine, cosine)
        if rest != 0.0:
            over = {SHUT} * wp.sign(rest)
            angle = wp.atan2(wp.sin(angle - over), wp.cos(angle - over)) + over - rest
'''
VALUE = """            past = wp.abs(angle) / grip
            value = weight * (0.5 * angle * angle + firmer * grip * grip * (past + wp.log(1.0 + wp.exp(-2.0 * past)) - 0.6931472))
"""
SLOPE = "            scale = weight * (angle + firmer * grip * wp.tanh(angle / grip)) / (cosine * cosine + sine * sine)\n"
# (NeDO's own words, ours, how often they stand there): bending_weight has four columns: the weight, the angle the hinge rests at, the angle its threads grip
# to, and how many times firmer that makes it
RESTS = [("def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float,\n",
          "def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float, rest: float, grip: float, firmer: float,\n", 1),
         ("            value = 0.5 * weight * angle * angle\n", VALUE, 1),
         ("            scale = weight * angle / (cosine * cosine + sine * sine)\n", SLOPE, 1),
         ("        angle = wp.atan2(sine, cosine)\n", TURNED, 1),
         ("weight: wp.array[float],\n", "weight: wp.array2d[float],\n", 2), ("weight[h],", "weight[h, 0], weight[h, 1], weight[h, 2], weight[h, 3],", 1),
         ("    bending_weight: wp.array[float]\n", "    bending_weight: wp.array2d[float]\n", 1),
         ("bending_weight[idx],", ", ".join(f"bending_weight[idx, {k}]" for k in range(4)) + ",", 1),
         ("t.bending_weight[index],", ", ".join(f"t.bending_weight[index, {k}]" for k in range(4)) + ",", 2)]


def swap(nedo):
    """NeDO's stretching() replaced in its source, and its bending() given rest angles: call it before anything of NeDO is imported"""
    path = os.path.join(nedo, "nedo", "energy", "kernels.py")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    a, b = (source.find("@wp.func\ndef " + name + "(") for name in ("stretching", "normal_derivative"))
    if not 0 <= a < b:
        raise SystemExit(f"nedo_energy: {path} is not the source this was written for, or only half of it")
    if source[a:b] == STRETCHING and all(ours in source for _, ours, _ in RESTS):
        return
    source = source[:a] + STRETCHING + source[b:]
    for theirs, ours, times in RESTS:
        if source.count(theirs) != times:
            raise SystemExit(f"nedo_energy: {path} is not the source this was written for: {theirs.strip()}")
        source = source.replace(theirs, ours)
    with open(path + ".new", "w", encoding="utf-8") as f:
        f.write(source)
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


def grips(uv, F, pairs, shared, area, f):
    """(hinges, 2): the angle to which each hinge's threads grip, and how many times firmer they make it. f: the fabric's "grip", N m per m of fold, and
    "firmer". A hinge that turns by an angle stands for cloth bent by angle / span; in a sheet bent evenly the hinges' share comes out right on the whole"""
    if not f.get("grip"):
        return np.tile([1., 0.], (len(pairs), 1))
    if not (f["grip"] > 0 and (f.get("firmer") or 0) > 0):
        raise ValueError(f"the fabric's grip and firmer are above 0, not {f['grip']} and {f.get('firmer')}")
    B = fabric(f)[2]
    span = 3 ** -.5 * area[pairs].sum(1) / np.sqrt(hinges(uv, F, pairs, shared, area, HINGE) * area[pairs].sum(1))
    return np.c_[f["grip"] / (f["firmer"] * B) * span, np.full(len(pairs), float(f["firmer"]))]


def rests(F, pairs, shared, pressed=None):
    """the angle each hinge rests at, as NeDO counts it: + when the fold points out of the cloth and the edge runs the way of its first triangle.
    pressed: per point, by how many radians the seam it is on was pressed; an edge between two such points is that seam"""
    if pressed is None:
        return np.zeros(len(pairs))
    first = F[pairs[:, 0]]
    along = (first[np.arange(len(first)), ((first == shared[:, [0]]).argmax(1) + 1) % 3] == shared[:, 1])
    ends = np.asarray(pressed, float)[shared]
    return np.where(along, 1, -1) * np.where((ends > 0).all(1), ends.mean(1), 0)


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
