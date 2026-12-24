"""lamp_shade.py: python drape/test_lamp_shade.py [seed]     (draws with Chrome and the viewer's own three.js)
(1) shares: a wall with points far apart, two cards hung at random before it: at random places ON it, whether it is the first piece or not and whichever of the cards
    are shown, each lamp is seen as much as straight lines worked out one by one say, its inner side sees what lies behind it; so are a streak of light and a shadow
    narrower than its points are apart (and no seam opens), also those a piece throws on itself while another covers it; a round body sees everything it faces;
(2) placed, shaded: export_viewer.py's page is changed once and no more, holds each piece's own shares of the lamps that stand in that page, and what the page had
    for each point is there for the added ones too, between its neighbours'; a page without one of the places is refused;
(3) drawn: a square with shares chosen at random is as bright as the lamps' sums say, on both sides, also when a piece before or after it is hidden;
(4) a kept page gets its shares when its light is set again (exposure.renewed), a page too old for them is named, and export_viewer.py writes its page with them.
Each of FAULTS planted in the file's own text must be caught."""
import ast
import base64
import contextlib
import html as text_of
import io
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import exposure
import lamp_shade
import viewer_light as vl
from lamp_truth import TRUE_WAYS, as_pieces, ball, by_lines, joined, on, scene, sheet

HERE = pathlib.Path(lamp_shade.__file__)
FAULTS = {      # by the check that must see them
    "rays": (("RAYS = 24", "RAYS = 3"), ("MIDDLE = (0, 0.9, 0)", "MIDDLE = (0, 0, 0)"), ("q = size *", "q = 0.3 * size *"), ("D[j].T * (1 - 2 * side)", "D[j].T * (2 * side - 1)"),
             ("D[j].T *", "D[0].T *"), ("TIMES = 8", "TIMES = 0"), ("LONG, BESIDE, SHORT = 0.012", "LONG, BESIDE, SHORT = 1"), ("choice >> k & 1", "choice"), ("enumerate(past[1:])", "enumerate(past[:0:-1])"),
             ("finer(p, f, lights, 1", "finer(p, f, lights[-1:], 1"), ("which |= beside & (long > BESIDE)", "pass"), ("np.bincount(same, which)[same] > 0", "which"), ("| (long > TINY) & (sharp > SHARP)", ""), ("np.concatenate([x, y])", "np.concatenate([x, 0 * y])")),
    "page": (("if SHADER in html:", "if False:"), ("html.count(a) == 1", "True"), ("q[:, side] * 255", "q[:, 0] * 255"), ("np.add.at(n, F[:, k], face)", "np.add.at(n, F[:, k], -face)"),
             ("shares(pieces, lamps_of(html), [", "shares(pieces, __import__('viewer_light').LAMPS, ["), ('"uv": (np.float32, 2), ', ""), ("F=text(F, np.uint32), ", ""), ("for q in lights for", "for q in lights[::-1] for"),
             ('p[f"sent{k}"], np', 'p[f"sent{1 - k}"], np'), ("q[E[which]].mean(1) for k", "q[E[which]].mean(1) * (k != 'sky') for k"), ("q[E[which]].mean(1) for k", "q[E[which]].mean(1) * (k != 'ease') for k"),
             ("q[E[which]].mean(1) for k", "q[E[which]].mean(1) * ('sent' not in k) for k")),
    "drawn": (("UNROLLED_LOOP_INDEX / 3", "UNROLLED_LOOP_INDEX / 4"), ('LAMP: "lampIn",', 'LAMP: "lampOut",'), ("vLamp = LAMP;", "vLamp = LAMP * 0.8;"), ("if (q.shown) by", "by"),
              ("one *= 2;", ""), ("if (q !== o)", ""), ("lamp.at(-1)", "lamp[1]"), ("m.visible = o.shown; reshade();", "m.visible = o.shown;"), (', "vLamp[ UNROLL', ', "vLimp[ UNROLL'))}
CHROME = (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
STREAK = (0.012, 0.18)      # how far its light may be off, in the middle and nearly at most; without the points beside an edge it is up to 0.036 and 0.58
#                             (in three scenes of ten that fault does not show, so scene 3, where it does, is always looked at too)
RIM = (0.014, 0.2)      # the same for the shadow close by a rim: 0.010 and 0.17 at the worst of 12 scenes, 0.018 to 0.028 and up to 0.35 without the tiniest edges
COLOUR = 90      # of 255: dark enough for the brightness curve to leave it alone
LOOK = """const said = [], seen = () => { cam.near = 1; cam.updateProjectionMatrix(); r.setPixelRatio(1); r.render(scene, cam); const g = r.getContext(), p = new Uint8Array(4);
  g.readPixels(g.drawingBufferWidth >> 1, g.drawingBufferHeight >> 1, 1, 1, g.RGBA, g.UNSIGNED_BYTE, p); return p[1]; };
for (const z of [1, -1]) { cam.position.set(0, 0.9, 6 * z); cam.lookAt(0, 0.9, 0); said.push(seen()); }
for (const i of [0, 2]) { const box = document.querySelectorAll("#vis input")[i];
  for (const on of [false, true]) { box.checked = on; box.dispatchEvent(new Event("change")); said.push(seen()); } }
document.title = "SAID" + JSON.stringify(said) + "END";
(function loop() {"""


def far_off(got, want, normal, middle, most):
    """the first lamp and side whose light is further off than allowed, as text, or None. (By the light: 0.010 and 0.055 at the worst of 24 scenes)"""
    for j, w in enumerate(want):
        for side in range(2):
            off = abs(got[:, side, j] - w[:, side]) * np.maximum(TRUE_WAYS[j] @ normal * (1 - 2 * side), 0).mean()
            if off.mean() > middle or np.percentile(off, 99) > most:
                return f"lamp {j}, side {side}: {off.mean():.3f} off in the middle, {np.percentile(off, 99):.2f} nearly at most"
    return None


def narrow_right(m, seed):
    """(1) a wall with points 8 to 12 mm apart, askew to them and close before it two cards with 3 mm of light between; and one with points 33 mm apart, and before it a bar
    10 mm wide that shades none of them: each by itself, and as one piece while two lids keep all light off the wall. An error message, or None"""
    r = np.random.default_rng(seed)
    middle, n, u, v = np.array([0, 0.9, 0]), np.array([0, 0, 1.0]), np.array([0.05, 0, 0]), np.array([0, 0.05, 0])
    turn = r.uniform(0.2, 0.6)
    along, across = np.array([math.sin(turn), math.cos(turn), 0]), np.array([math.cos(turn), -math.sin(turn), 0])
    streak = [(middle + 0.005 * n + s * 0.0615 * across, 0.06 * across, 0.06 * along) for s in (1, -1)]
    lids = joined([sheet(middle + k * 0.001 * n, u, v, 1) for k in (1, -1)])
    for name, points, cards, along, across in (("a streak of light", 12, streak, along, across), ("a bar's shadow", 3, [(middle + 0.005 * n, 0.1 * u, v)], v / 0.05, u / 0.05)):
        P = middle + r.uniform(-0.03, 0.03, (500, 1)) * along + r.uniform(-0.012, 0.012, (500, 1)) * across
        want = [by_lines(P, np.tile(n, (len(P), 1)), cards, way) for way in TRUE_WAYS]
        parts = [sheet(middle, u, v, points), *(sheet(*c, 1) for c in cards)]
        p, F, lights = m.shares(as_pieces(parts), vl.LAMPS)[0]
        if e := far_off(on(p["V"], F, P)(lights[-1]), want, n, *STREAK):
            return f"{name}, {e}"
        p, F, lights = m.shares(as_pieces([joined(parts), lids]), vl.LAMPS)[0]
        wall = F[(abs((p["V"][F] - middle) @ n) < 1e-9).all(1)]
        there = on(p["V"], wall, P)
        if there(lights[1]).mean() > 0.01:
            return "light comes through a lid"
        if e := far_off(there(lights[0]), want, n, *STREAK):
            return f"{name} on a piece alone, {e}"
    return None


def rim_right(m, seed):
    """(1) the shadow of a card's straight rim 0.8 mm before a wall, as a collar's on the neck, within 2.5 mm of it: sharp, without teeth; an error message, or None"""
    r = np.random.default_rng(seed)
    middle, n = np.array([0, 0.9, 0]), np.array([0, 0, 1.0])
    turn = r.uniform(0.2, 0.6)
    along, across = np.array([math.sin(turn), math.cos(turn), 0]), np.array([math.cos(turn), -math.sin(turn), 0])
    card = (middle + 0.0008 * n + 0.03 * across, 0.03 * across, 0.06 * along)
    P = middle + r.uniform(-0.02, 0.02, (600, 1)) * along + r.uniform(-0.0025, 0.0025, (600, 1)) * across
    p, F, lights = m.shares(as_pieces([sheet(middle, np.array([0.03, 0, 0]), np.array([0, 0.03, 0]), 8), sheet(*card, 1)]), vl.LAMPS)[0]
    e = far_off(on(p["V"], F, P)(lights[-1]), [by_lines(P, np.tile(n, (len(P), 1)), [card], way) for way in TRUE_WAYS], n, *RIM)
    return e and f"a rim's shadow, {e}"


def seam_right(m, seed):
    """(1) a round body whose first and last rows of points are there twice, half in a card's shadow, stays closed; an error message, or None"""
    r = np.random.default_rng(seed)
    x, y = r.uniform(-0.05, 0.05, 2)
    card = sheet(np.array([x, 0.95 + y, 0.2]), np.array([0.05, 0, 0]), np.array([0, 0.05, 0]), 1)
    p, F, _ = m.shares(as_pieces([ball(0.12, 20), card]), vl.LAMPS)[0]
    place = np.unique(np.round(p["V"], 5), axis=0, return_inverse=True)[1].ravel()
    e = np.sort(place[np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])], axis=1)
    gaps = (np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True)[1] == 1).sum()
    return f"a seam is open at {gaps} edges" if gaps else None


def rays_right(m, seed):
    """(1) an error message, or None"""
    meshes, P, wanted = scene(seed)
    for first in (0, 1):
        p, F, lights = m.shares(as_pieces(meshes[first:] + meshes[:first]), vl.LAMPS)[-first % 3]
        there = on(p["V"], F, P)
        for choice, (x, want) in enumerate(zip(lights, wanted, strict=True)):
            if e := far_off(there(x), want, meshes[0][2][0], 0.015, 0.08):
                return f"piece {-first % 3}, the others' choice {choice}, {e}"
    if e := narrow_right(m, 3) or narrow_right(m, seed) or rim_right(m, seed) or seam_right(m, seed):
        return e
    V, F, N = ball(0.12)
    p, _, (own,) = m.shares(as_pieces([(V, F, N)]), vl.LAMPS)[0]
    for j, way in enumerate(TRUE_WAYS):
        if (low := own[(p["N"] @ way.T).min(1) > 0.15, 0, j].min()) < 0.97:
            return f"a round body alone sees {low:.2f} of lamp {j}"
    return None


def page():
    source = ast.parse(HERE.with_name("export_viewer.py").read_text(encoding="utf-8"))
    return vl.page(next(n.value for n in ast.walk(source) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("<!DOCTYPE")))


def b64(a, kind):
    return base64.b64encode(np.asarray(a, kind).tobytes()).decode()


def told_of(V):
    """what the test's pages hold at places V, each another plain sum of them, so that what lies between two points is known: uv, sky, ease, light sent to each side"""
    x, y = V[:, 0], V[:, 1] - 0.9
    three = lambda q: np.stack([q, 0.5 * q, 0.2 * q], 1)
    return V[:, :2], np.stack([0.5 + x, 0.5 - y], 1), three(100 + 300 * x), three(30000 + 9e4 * x), three(20000 + 7e4 * y)


def filled(html, meshes, plain, lit=False):
    """the page with these pieces as export_viewer.py writes them; plain: this piece without normals of its own; lit: with what told_of says, else under the whole sky and
    without light from the others"""
    data = []
    for k, (V, F, N) in enumerate(meshes):
        uv, sky, ease, *sent = told_of(V) if lit else (V[:, :2], np.ones((len(V), 2)), None, 0 * V, 0 * V)
        data.append(dict(name=f"옷 {k}", V=b64(V, np.float32), F=b64(F, np.uint32), N=None if k == plain else b64(N, np.float32), col=b64(np.full(V.shape, COLOUR), np.uint8), uv=b64(uv, np.float32),
                         ease=None if ease is None else b64(ease.round(), np.uint8), tex=None, relief=None, light=None, ink=None, most=1.0, sky=b64(sky, np.float32), sent=[b64(x.round(), np.uint16) for x in sent]))
    return html.replace("DATAJSON", json.dumps(data))


def held(html):
    """each piece in the page: triangles, points, colours, (uv, sky, ease, light sent to each side), shares (point, side, lamp) for each choice of the others"""
    out = []
    for d in json.JSONDecoder().raw_decode(html, html.index("const DATA = ") + 13)[0]:
        of = lambda x, kind, wide: np.frombuffer(base64.b64decode(x), kind).reshape(-1, wide).astype(float)
        lamp = [of(x, np.uint8, 4) / 255 for x in d["lamp"]]
        more = of(d["uv"], np.float32, 2), of(d["sky"], np.float32, 2), of(d["ease"], np.uint8, 3), *(of(x, np.uint16, 3) for x in d["sent"])
        out.append((of(d["F"], np.uint32, 3), of(d["V"], np.float32, 3), of(d["col"], np.uint8, 3), more, [np.stack(q, 1) for q in zip(lamp[::2], lamp[1::2])]))
    return out


def page_right(m, html):
    """(2) an error message, or None"""
    meshes = [sheet(np.array([0, 0.9, 0.0]), np.array([0.1, 0, 0]), np.array([0, 0.1, 0]), 20), sheet(np.array([0.05, 1.0, 0.1]), np.array([0.08, 0, 0]), np.array([0, 0.08, 0.0]), 13)]
    others = [[x, y, -z, power, size] for x, y, z, power, size in vl.LAMPS[1:] + vl.LAMPS[:1]]
    whole = filled(html, meshes, 1, lit=True)
    for lamps, text in ((vl.LAMPS, whole), (others, whole.replace(json.dumps(vl.LAMPS), json.dumps(others)))):
        new = m.shaded(text)
        if m.shaded(new) != new:
            return "the page is not changed once"
        for (p, F, want), (G, V, col, more, got) in zip(lamp_shade.shares(as_pieces(meshes), lamps), held(new), strict=True):
            if G.shape != F.shape or (G != F).any() or len(got) != len(want) or {len(q) for q in (V, col, *more, *got)} != {len(p["V"])}:
                return "the page holds other points or triangles than were worked out"
            if abs(V - p["V"]).max() > 1e-6 or (col != COLOUR).any() or any(abs(a - b).max() > most for a, b, most in zip(more, told_of(V), (1e-6, 1e-6, 1.1, 1.1, 1.1))):
                return "an added point has not what lies between its neighbours"
            if max(abs(a - b).max() for a, b in zip(got, want)) > 0.01:
                return "the page holds other shares than were worked out"
    for line in [line for line, _ in lamp_shade.WIRES] + [json.dumps(vl.LAMPS)]:
        try:
            m.shaded(whole.replace(line, ""))
        except ValueError:
            continue
        return f"a page without {line[:30]} was taken"
    return None


def brightness(share, z):
    """what a square turned to z shows, 0 to 255, by the page's own twelve lamps and the light from all round"""
    total = vl.ROUND * (vl.SKY + vl.GROUND) / 2
    for j, (x, y, z0, power, size) in enumerate(vl.LAMPS):
        for i in range(3):
            q, a = size * math.sqrt((i + 0.5) / 3), 2.4 * i
            way = np.array([x + q * math.cos(a), y + q * math.sin(a) - 0.9, z0 + q * math.sin(a + 2)])
            total += power / 3 * max(way[2] / np.linalg.norm(way) * z, 0) * share[j]
    c = COLOUR / 255
    lit = vl.pressed(((c + 0.055) / 1.055) ** 2.4 * total / math.pi)
    return 255 * (1.055 * lit ** (1 / 2.4) - 0.055)


def drawn(m, seed, html):
    """(3) an error message, or None. The square looked at is the second of three"""
    meshes = [sheet(np.array([x, 0.9, 0.0]), np.array([0.1, 0, 0]), np.array([0, 0.1, 0]), 2) for x in (-3.0, 0, 3.0)]
    r = np.random.default_rng(seed)
    while True:      # for each choice of the others, outer and inner side: until the four inner sides can be told apart
        share = r.uniform(0.1, 0.9, (4, 2, 4)).round(2)
        if np.diff(sorted(brightness(x[1], -1) for x in share)).min() > 4:
            break
    chosen, m.shares = m.shares, lambda pieces, *_: [(p, F, [np.tile(x, (len(p["V"]), 1, 1)) for x in share]) for p, F in pieces]
    text = m.shaded(filled(html, meshes, 1))
    m.shares = chosen
    assert text.count("(function loop() {") == 1
    text = text.replace("(function loop() {", LOOK)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        f = pathlib.Path(d) / "x.html"
        f.write_text(text, encoding="utf-8")
        got = subprocess.run([next(c for c in CHROME if os.path.exists(c)), "--headless=new", "--use-angle=d3d11", "--ignore-gpu-blocklist", "--enable-unsafe-swiftshader", f"--user-data-dir={d}/p",
                              "--window-size=300,300", "--virtual-time-budget=15000", "--dump-dom", f.as_uri()], capture_output=True, timeout=120).stdout.decode("utf-8", "replace")
    found = re.search(r"<title>.*?SAID(.*?)END", text_of.unescape(got), re.S)
    if not found:
        return "nothing was drawn (or Chrome does not start, or three.js is out of reach, as for the viewer itself)"
    all_, first, last = (brightness(share[choice, 1], -1) for choice in (3, 2, 1))      # all shown, without the first, without the last
    want = [brightness(share[3, 0], 1), all_, first, all_, last, all_]
    names = ("the outer side", "the inner side", "the inner side with the first piece hidden", "the first piece shown again", "the inner side with the last piece hidden", "the last piece shown again")
    said = json.loads(found[1])
    assert len(said) == len(want)
    for said, a, b in zip(names, said, want):
        if abs(a - b) > 1.6:
            return f"{said} is drawn at {a}, the lamps' sums say {b:.1f}"
    return None


def main(seed):
    html, draw = page(), int(np.random.default_rng(seed).integers(1 << 30))
    checks = {"rays": lambda m: rays_right(m, draw), "page": lambda m: page_right(m, html), "drawn": lambda m: drawn(m, draw, html)}
    for check in checks.values():
        if e := check(lamp_shade):
            sys.exit(f"seed {seed}: {e}")
    kept = filled(html, [sheet(np.array([0, 0.9, 0.0]), np.array([0.1, 0, 0]), np.array([0, 0.1, 0]), 5)], 1)
    new = exposure.renewed(kept)
    assert new == lamp_shade.shaded(kept) and exposure.renewed(new) == new, "(4) a kept page keeps the lamps' old shadows"
    told = io.StringIO()
    old = filled(html, [sheet(np.array([0, 0.9, 0.0]), np.array([0.1, 0, 0]), np.array([0, 0.1, 0]), 2)], 0).replace(lamp_shade.WIRES[2][0], "")
    with contextlib.redirect_stderr(told):
        assert "lampOut" not in exposure.renewed(old) and "too old" in told.getvalue(), "(4) a page too old for the lamps' light is not named"
    assert exposure.renewed(html) == html and exposure.renewed("some other page") == "some other page", "(4) a page without its pieces is not left alone"
    source = HERE.with_name("export_viewer.py").read_text(encoding="utf-8")
    assert source.count('shaded(page(html).replace("DATAJSON", json.dumps(data)))') == 1, "(4) the page is written without them"
    text = HERE.read_text(encoding="utf-8")

    def seen(which, a, b):
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        try:
            exec(text.replace(a, b), m.__dict__)
            return checks[which](m)
        except Exception as x:
            return f"{type(x).__name__}: {x}"

    with ThreadPoolExecutor(3) as pool:
        for which, faults in FAULTS.items():
            work = pool.map if which == "drawn" else map      # the rays use every core as it is
            for (_, b), e in zip(faults, work(lambda f: seen(which, *f), faults)):
                if not e:
                    sys.exit(f"a planted fault went unseen: {b}")
                print("caught:", b[:44], "|", e[:120])
    print(f"seed {seed}: ok")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
