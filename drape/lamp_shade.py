"""How much of each lamp a point of the cloth or the skin sees, worked out once and kept in the page: shaded(html) -> html.
The viewer asked its shadow maps anew for every point of every picture. Their 2.1 mm grid drew an arm's shadow as a row of upright stripes,
"smeared" to a blind judge (m6120599, 2026-12-24); a finer and wider look at the maps shaded round bodies by themselves, leaked at the
armpits, washed out the shade under a hem and was slower (two code reviews). Nothing on the page moves, so rays are sent once from every
point to places all over each lamp. A picture then takes 10 ms, not 26 to 32; a page 45 s, once. Only the floor still uses the maps.
Cloth has a point every 2.5 mm; skin has them up to 22 mm apart, too far for a finger's shadow: triangles are halved where a shadow's edge
crosses them (with fewer points the edge was feathered; evening them out with the points beside put it up to 0.2 of a lamp off, not 0.06). Each piece keeps
what it sees for every choice of the other pieces shown, 2 for a body and a tee, 4 with trousers."""
import base64
import json
import re

import numpy as np

from finer import edges, split
from straight_rays import opened

RAYS = 24      # places on each lamp
TURN = 2.39996      # rad from one to the next, the golden angle; the page puts its three lamps for one the same way
LONG, BESIDE, SHORT = 0.012, 0.004, 0.0015      # m: longer edges are always halved, or a finger's shadow falls between their ends; beside a shadow's edge from the second on: between
#                                             two fingers' shadows is a streak of light narrower than that; shorter ones only by SHARP
APART = 0.08      # of a lamp facing them: between those, the edges whose ends are lit so differently
TINY, SHARP = 0.0005, 0.3      # and down to this the few so different on the outer side with everything shown: the shadow under a collar, 1 mm wide, had teeth
TIMES = 8      # 22 mm come down to 1.4 and, there, to 0.5
BODY = "몸"      # the skin's inner side is never seen
MIDDLE = (0, 0.9, 0)      # what the page's lamps look at
DATA = "const DATA = "
KEPT = {"V": (np.float32, 3), "N": (np.float32, 3), "col": (np.uint8, 3), "ease": (np.uint8, 3), "uv": (np.float32, 2), "sky": (np.float32, 2)}      # what the page has for each point
READ = ("( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ], directionalLightShadow.shadowMapSize, directionalLightShadow.shadowBias, "
        "directionalLightShadow.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0")
SHADER = f"""const mapped = "{READ}";
if (!THREE.ShaderChunk.lights_fragment_begin.includes(mapped)) throw new Error("three.js lights another way now: lamp_shade.py");
const KEPT = THREE.ShaderChunk.lights_fragment_begin.replace(mapped, "vLamp[ UNROLLED_LOOP_INDEX / 3 ]");
// what each piece sees past those of the others that are shown: the first of the others counts 1, the next 2, the next 4
function reshade() {{ for (const o of objs) {{ let by = 0, one = 1; for (const q of objs) if (q !== o) {{ if (q.shown) by += one; one *= 2; }}
  for (const k of [0, 1]) o.m.geometry.setAttribute(["lampOut", "lampIn"][k], o.lamp[2 * by + k]); }} }}
"""
WIRES = (("for (const d of DATA) {\n", SHADER + "for (const d of DATA) {\n"),
         ("  for (const [k, side] of d.sent.entries())", '  const lamp = d.lamp.map(x => new THREE.BufferAttribute(dec(x, Uint8Array), 4, true)); g.setAttribute("lampOut", lamp.at(-2)); g.setAttribute("lampIn", lamp.at(-1));\n'
          "  for (const [k, side] of d.sent.entries())"),
         ('SENT: "sentOut",', 'SENT: "sentOut", LAMP: "lampOut",'), ('SENT: "sentIn",', 'SENT: "sentIn", LAMP: "lampIn",'),
         ('"attribute vec2 sky;', '"attribute vec4 LAMP; varying vec4 vLamp; attribute vec2 sky;'), ("vSky = sky;", "vSky = sky; vLamp = LAMP;"),
         ('"varying vec2 vSky; varying vec3 vSent;\\n" + s.fragmentShader', '"varying vec4 vLamp; varying vec2 vSky; varying vec3 vSent;\\n" + s.fragmentShader.replace("#include <lights_fragment_begin>", KEPT)'),
         ("name: d.name, shown: true};", "name: d.name, shown: true, lamp};"), ("m.visible = o.shown;", "m.visible = o.shown; reshade();"))


def toward(lamps, rays=RAYS):
    """(lamp, ray, 3): the ways to places all over each lamp"""
    k = np.arange(rays)
    a, out = TURN * k, []
    for x, y, z, _, size in lamps:
        q = size * np.sqrt((k + 0.5) / rays)
        out.append(np.c_[x + q * np.cos(a), y + q * np.sin(a), z + q * np.sin(a + 2)] - MIDDLE)
    out = np.array(out)
    return out / np.linalg.norm(out, axis=2, keepdims=True)


def seen(P, N, meshes, lamps):
    """how much of each lamp points P with the normals N see, on their outer and inner side, 0 to 1: (point, side, lamp) for each choice of the meshes (points, triangles)
    after the first in their way; the first, their own, always is. The first of the others counts 1 in the choice's number, the next 2, the next 4"""
    D = toward(lamps)
    P = np.ascontiguousarray(P, float)
    N = np.nan_to_num(N)
    N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    past = [opened(np.ascontiguousarray(V, float), F, P, D.reshape(-1, 3)).reshape(*D.shape[:2], -1) for V, F in meshes]
    square = [[np.maximum(N @ D[j].T * (1 - 2 * side), 0) for j in range(len(lamps))] for side in range(2)]
    out = []
    for choice in range(2 ** (len(meshes) - 1)):
        free = np.logical_and.reduce([past[0]] + [q for k, q in enumerate(past[1:]) if choice >> k & 1])
        out.append(np.stack([np.stack([(w * f.T).sum(1) / np.maximum(w.sum(1), 1e-9) for w, f in zip(ws, free)], 1) for ws in square], 1))
    return out


def finer(p, F, lights, sides, lamps):
    """(the edges to halve, each triangle's edges, which): by their length and by how much light their ends get; lights: shares of the lamps, as they face them"""
    E, own = edges(F)
    a, b = E.T
    long = np.linalg.norm(p["V"][a] - p["V"][b], axis=1)
    face = p["N"] @ toward(lamps, 1)[:, 0].T
    apart, sharp = np.zeros((2, len(E)))
    for x in lights:
        for side in range(sides):
            light = x[:, side] * np.maximum(face * (1 - 2 * side), 0)
            now = np.abs(light[a] - light[b]).max(1)
            apart = np.maximum(apart, now)
            if side == 0:
                sharp = now      # the last of the lights: everything is shown
    which = (long > LONG) | (long > SHORT) & (apart > APART) | (long > TINY) & (sharp > SHARP)
    beside = np.zeros(len(E), bool)
    beside[own[(apart > APART)[own].any(1)]] = True
    which |= beside & (long > BESIDE)
    place = np.unique(np.round(p["V"], 5), axis=0, return_inverse=True)[1].ravel()      # a seam's points are there twice: its edge is halved on both sides, or a gap opens
    same = np.unique(np.sort(place[E], axis=1), axis=0, return_inverse=True)[1].ravel()
    return E, own, np.bincount(same, which)[same] > 0


def shares(pieces, lamps, skin=()):
    """pieces: [({"V": points in metres, "N": normals, whatever else each point has}, triangles), ...]. For each (the same with points added at shadows' edges,
    triangles, what it sees of the lamps as seen() gives it: last with all the others shown). skin: which of them are closed bodies"""
    meshes = [(p["V"], f) for p, f in pieces]
    out = []
    for n, (p, f) in enumerate(pieces):
        way = [meshes[n], *meshes[:n], *meshes[n + 1:]]
        lights = seen(p["V"], p["N"], way, lamps)
        for _ in range(TIMES):
            E, own, which = finer(p, f, lights, 1 if n in skin else 2, lamps)
            if not which.any():
                break
            f = split(f, E, own, which, len(p["V"]))
            added = {k: q[E[which]].mean(1) for k, q in p.items()}
            p = {k: np.concatenate([q, added[k]]) for k, q in p.items()}
            lights = [np.concatenate([x, y]) for x, y in zip(lights, seen(added["V"], added["N"], way, lamps))]
        out.append((p, f, lights))
    return out


def normals(V, F):
    """as three.js works them out where the page has none: each corner's the sum of its faces', by their size"""
    n, face = np.zeros_like(V), np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], face)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def text(a, kind):
    """an array as the page holds it"""
    return base64.b64encode((np.round(a) if np.issubdtype(kind, np.integer) else a).astype(kind).tobytes()).decode()


def lamps_of(html):
    """the lamps that stand in the page: a page kept from before may have others than today's"""
    found = re.search(r"for \(const \[x, y, z, power, size\] of (\[\[.*?\]\])\)", html)
    return json.loads(found[1]) if found else []


def placed(html):
    """a page with its pieces, four lamps, and every line that is changed, each once?"""
    return html.count(DATA + "[") == 1 and len(lamps_of(html)) == 4 and all(html.count(a) == 1 for a, _ in WIRES)


def shaded(html):
    """a page export_viewer.py wrote, with its lamps' light worked out"""
    if SHADER in html:
        return html
    if not placed(html):
        raise ValueError("not a page export_viewer.py wrote: the places for the lamps' light are missing")
    start = html.index(DATA) + len(DATA)
    data, end = json.JSONDecoder().raw_decode(html, start)
    pieces = []
    for d in data:
        F = np.frombuffer(base64.b64decode(d["F"]), np.uint32).reshape(-1, 3).astype(int)
        p = {k: np.frombuffer(base64.b64decode(d[k]), kind).reshape(-1, wide).astype(float) for k, (kind, wide) in KEPT.items() if d.get(k)}
        p |= {f"sent{k}": np.frombuffer(base64.b64decode(x), np.uint16).reshape(-1, 3).astype(float) for k, x in enumerate(d["sent"])}
        pieces.append((p if "N" in p else p | {"N": normals(p["V"], F)}, F))
    for d, (p, F, lights) in zip(data, shares(pieces, lamps_of(html), [k for k, d in enumerate(data) if d["name"] == BODY])):
        d.update({k: text(p[k], kind) for k, (kind, _) in KEPT.items() if k in p}, F=text(F, np.uint32), sent=[text(p[f"sent{k}"], np.uint16) for k in range(2)])
        d["lamp"] = [text(q[:, side] * 255, np.uint8) for q in lights for side in range(2)]
    html = html[:start] + json.dumps(data) + html[end:]
    for a, b in WIRES:
        html = html.replace(a, b)
    return html
