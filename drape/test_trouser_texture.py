"""trouser_texture.py on random trousers and photos with known edges.
  (1) the side seams lie on the photo's outer edge and the middle on its inner one, just inside
  (2) the wearer's left leg is on the right of the front photo and on the left of the back one, however a panel was drawn
  (3) the waist is at the photo's waist and the hem at its hem; what was cut slanting at the waist lies level; the front's middle is as much lower as it is told
  (4) a pattern that is not this cloth's, one whose waist or hem is curved and a dip further down than a band hangs are refused
  (5) the command writes a picture with both photos side by side in which each point finds its own photo
  (6) with photos of someone in them, the picture is in the tones of worn_tone.py, joined by seam_tone.py; the waist and the hem where they were said to be
  (7) over a dart the photo is not cut away: each point has its share of the cloth that is left at its height, the two sides of the dart the same place
Planted faults that must fail: FAULT=mirror (left and right legs exchanged), inside (a panel laid the wrong way round), slant (a slanting waist left so),
dip (forgotten), back (the back's points in the front's photo), edge (no distance from the photo's edges), upside (the hem at the waist), told (the dip not
read), high (the legs levelled with the waist), other (another's pattern taken), thigh (looked at only where
it is widest), deep (any dip taken),
clear (a cut-out laid on black), tone (the worn photos not used), low (the waist and the hem not in the photo's rows),
below (a hem under the picture), gone (what a dart took away cut out of the photo), round (a loop
bent with the photo's corner), sag (a curved waist taken), level (the cut waist looked for where it is not).
Run: python drape/test_trouser_texture.py <seed>"""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import test_trouser_edges as made
import test_trouser_photo as drawing
import trouser_edges
import trouser_panels
import trouser_texture as T
import worn_tone

FAULTS = {"level": ("whole[q, 1] = y", "whole[q, 1] = UV[q, 1]"),
          "gone": (".reshape(-1, 2)\n", "[None, [0, -1]]\n"),
          "mirror": ("left != back, 0 if", "left == back, 0 if"), "inside": ("outward = 1 if right == left else -1", "outward = 1"),
          "slant": ("        y = y + low * np", "        y = y + 0 * np"), "dip": ("0 if back else dip)", "0)"), "back": ("wide[0] * back", "0"),
          "clear": ('im.size, "white"', 'im.size, "black"'), "thigh": ("STEP = 5", "STEP = 500"), "other": ("if another(UV[q], a, b, from_):", "if False:"),
          "tone": ('if about.get("worn"):', "if False:"), "low": ('w["bottom"] * len(im)', 'w["bottom"]'), "below": ('w["bottom"] <= 1:', 'w["bottom"]:'),
          "deep": ("if not 0 <= dip <= LOWEST * (bottom - top):", "if False:"),
          "told": ('about.get("front_dip", 0)', "0"), "high": ("trouser_edges.fork(pattern, n)", "0"),
          "edge": ("way * side - SEAM", "way * side"),
          "round": ("np.maximum(r, CORNER)", "r"), "sag": ("if any(\"curvature\"", "if False and any(\"curvature\""),
          "upside": ("(y.max() - y) / tall", "(y - y.min()) / tall")}
if FAULT:
    text = pathlib.Path(T.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), T.__file__, "exec"), T.__dict__)


def cloth(r):
    """(job, names, pattern): the flat meshes of random trousers, x the wearer's left"""
    pattern, number = made.trousers(r, loop=True, least=24)
    names = list(pattern["panels"])
    UV, F, pid, _ = trouser_panels.meshes(pattern, 3.0)
    _, low = trouser_edges.held(pattern, names, UV, pid)
    V = np.c_[UV[:, 0], 0 * UV[:, 0], UV[:, 1]]
    for k, n in enumerate(names):      # the crotch towards the middle
        q = pid == k
        inner = np.mean(made.E.corners(pattern, n, number[n]["crotch"])[:, 0])
        outer = np.mean(made.E.corners(pattern, n, number[n]["side_low"])[:, 0])
        flip = (outer > inner) != (n[-1] == "l")
        V[q, 0] = -UV[q, 0] if flip else UV[q, 0]
    return dict(UV=UV, F=F, pid=pid, low=low, V=V), names, pattern, number


def straight(r):
    """what trouser_photo.rows would say of trousers with straight edges"""
    top, bottom, wide = int(r.integers(30, 90)), int(r.integers(700, 850)), 600
    crotch, n = top + 260, bottom - top + 1
    down = np.linspace(0, 1, n)
    apart = np.where(np.arange(n) + top > crotch, 30, 0)
    return np.zeros((900, wide, 3), np.uint8), (top, bottom, crotch, np.stack([150 - 60 * down, 300. - apart, 300. + apart, 450 + 60 * down], 1))


def check(seed, r):
    J, names, pattern, number = cloth(r)
    photos, dip = [straight(r), straight(r)], r.uniform(5, 30)
    _, uv = T.laid(J, names, pattern, photos, dip)
    at = uv * [1200, 900]
    for k, n in enumerate(names):
        q = np.nonzero(J["pid"] == k)[0]
        back, left = "_b_" in n, n[-1] == "l"
        top, bottom, crotch, sides = photos[back][1]
        x, row = at[q, 0] - 600 * back, at[q, 1]
        right_half = left != back
        assert ((x > 299) if right_half else (x < 301)).all(), (seed, n, "on the other leg")
        UV = J["UV"][q] * 100
        line = {w: made.E.corners(pattern, n, number[n][w]) for w in ("side_low", "inseam", "hem", "waist", "crotch")}
        rows = np.clip(np.interp(row, np.arange(top, bottom + 1), np.arange(bottom - top + 1)).round().astype(int), 0, bottom - top)
        outer, inner = sides[rows, 3 if right_half else 0], sides[rows, 2 if right_half else 1]
        toward = 1 if right_half else -1
        on = {w: beside(UV, *line[w]) < .02 for w in line}
        assert on["side_low"].sum() > 5 and np.abs((outer - x)[on["side_low"]] * toward - T.SEAM).max() < 1, (seed, n, "the side seam")
        leg = on["inseam"] & (row > crotch + 3)
        assert np.abs((x - inner)[leg] * toward - 3 * T.SEAM).max() < 1, (seed, n, "the inseam")
        assert np.allclose(row[on["hem"]], bottom - T.trouser_photo.uneven(bottom - top), atol=.6), (seed, n, "the hem")
        if back:
            unmoved((seed, n), UV[:, 1], row, line["crotch"][:, 1].min(), (top, bottom))
        level = row[on["waist"]] - (0 if back else dip * np.clip((1 - share(x, inner, outer)[on["waist"]]) / .72, 0, 1))
        assert np.allclose(level, top + T.WAIST, atol=1.5), (seed, n, "the waist", level.min() - top, level.max() - top)


def refused(seed, r):
    J, names, pattern, _ = cloth(r)
    photos = [straight(r), straight(r)]

    def moved(change):
        return dict(pattern, panels={n: dict(q, vertices=[change(*v) for v in q["vertices"]]) for n, q in pattern["panels"].items()})
    far, wide = r.uniform(3, 500), r.uniform(1.2, 3)
    n = names[int(r.integers(4))]
    foot = min(v[1] for v in pattern["panels"][n]["vertices"]) + 1
    middle = np.mean([v[0] for v in pattern["panels"][n]["vertices"] if v[1] < foot])
    by = r.choice([-1, 1]) * r.uniform(1.5, 5)
    slim = dict(pattern, panels=pattern["panels"] | {n: dict(pattern["panels"][n], vertices=[
        [x + by * np.sign(x - middle) * (y < foot), y] for x, y in pattern["panels"][n]["vertices"]])})
    bent = json.loads(json.dumps(pattern))
    level = trouser_edges.waist(pattern, n) + trouser_edges.hem(pattern, n)
    bent["panels"][n]["edges"][int(r.choice(level))]["curvature"] = dict(type="quadratic", params=[[.5, .02]])
    bad = {"a curved edge": (bent, 5),
           "another hem": (slim, 5), "wider": (moved(lambda x, y: [x * wide, y]), 5), "elsewhere": (moved(lambda x, y: [x + far, y]), 5),
           "higher": (moved(lambda x, y: [x, y + far]), 5), "a dip of 5000": (pattern, 5000), "a dip upwards": (pattern, -5), "no number": (pattern, np.nan)}
    for what, (p, dip) in bad.items():
        try:
            T.laid(J, names, p, photos, dip)
        except ValueError:
            continue
        raise AssertionError((seed, what, "not refused"))


def gathered(r):
    """a sheet with a wedge cut out from its upper edge down"""
    wide, tall, deep, mouth, n, m = r.uniform(20, 30), r.uniform(20, 40), r.uniform(5, 15), r.uniform(1, 4), 12, 25
    left, y = r.uniform(5, wide - 5 - mouth), np.linspace(0, tall, m)
    gap = mouth * np.clip((y - tall + deep) / deep, 0, 1)
    P = np.concatenate([np.stack([np.linspace(a, b, n), np.broadcast_to(y, (n, m))], 2) for a, b in ((0 * y, left - gap / 2), (left + gap / 2, 0 * y + wide))])
    i, F = np.arange(2 * n * m).reshape(2 * n, m), []
    for q in (i[:n], i[n:]):
        a, b, c, d = (x.ravel() for x in (q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]))
        F += [np.c_[a, b, c], np.c_[a, c, d]]
    F = np.concatenate(F)
    F = np.where((F >= n * m) & (F < n * m + m) & (gap[F % m] == 0), F - m, F)      # below the wedge it is one sheet
    want = ((P[:, :, 0] - gap * (np.arange(2 * n) >= n)[:, None]) / (wide - gap)).ravel()
    P = P.reshape(-1, 2)
    t = T.across(*T.rim(P, F), *P.T, 1)
    assert np.abs(t - want).max() < .003, (wide, tall, deep, mouth, "over a dart", np.abs(t - want).max())
    assert np.allclose(T.across(*T.rim(P, F), *P.T, -1), 1 - t), "counted from the other side"


def bitten(r):
    """a triangle taken out of the back's waist: the points there share the photo's width by the cloth that is left"""
    J, names, pattern, number = cloth(r)
    n = "pant_b_l"
    on = (J["pid"] == names.index(n)) & (beside(J["UV"] * 100, *made.E.corners(pattern, n, number[n]["waist"])) < .02)
    f = r.choice(np.nonzero(on[J["F"]].sum(1) == 2)[0])
    _, uv = T.laid(J | {"F": np.delete(J["F"], f, 0)}, names, pattern, [straight(r), straight(r)], 9)
    q = np.nonzero(on)[0][np.argsort(J["UV"][on, 0])]
    step = np.diff(J["UV"][q, 0]) * ~np.isin([q[:-1], q[1:]], J["F"][f]).all(0)
    got = np.abs(uv[q, 0] - uv[q[0], 0])
    assert np.abs(got / got[-1] - np.r_[0, np.cumsum(step)] / step.sum()).max() < .01, "the waist's share of the photo"


def cornered(r):
    """the photo's waist ends in a rounding: what lies beside it goes straight up, and nothing lies outside the cloth"""
    top, bottom, crotch, sides = straight(r)[1]
    deep, by = int(r.integers(4, 12)), r.uniform(4, 15)
    sides[:, 3] = 500
    sides[:, 3] -= by * np.clip(1 - np.arange(len(sides)) / deep, 0, 1) ** 2
    y = np.linspace(0, 100, 2000)
    for t, right in ((r.uniform(0, .9), True), (1., True), (r.uniform(0, .9), False), (1., False)):
        column, row = T.placed(np.full(2000, t), y, (top, bottom, crotch, sides if right else 600 - sides[:, ::-1]), right, 0)
        column = column if right else 600 - column
        rows = row.round().astype(int) - top
        near = rows < 50
        assert t == 1 or np.ptp(column[near]) < 1e-6, (by, deep, "a line beside the corner is bent by", np.ptp(column[near]))
        assert (column[near] <= sides[rows[near], 3] - T.SEAM + 1e-6).all(), (by, deep, "outside the cloth")


def forked(r):
    """the crotch seam's end between the legs, wherever the inseam goes from there"""
    pattern, number = made.trousers(r, loop=True)
    for n, q in pattern["panels"].items():
        a, b = made.E.corners(pattern, n, number[n]["inseam"])
        want = max(a[1], b[1])
        foot = q["edges"][number[n]["inseam"]]["endpoints"][int(b[1] < a[1])]
        q["vertices"][foot][0] += (1 if a[0] + b[0] > 0 else -1) * r.uniform(0, 12)
        assert np.isclose(trouser_edges.fork(pattern, n), want), (n, "the fork")


def unmoved(case, y, row, end, photo):
    """a waist is levelled above the crotch only: a leg's rows are the panel's own, evenly"""
    top, bottom = photo[:2]
    leg = y <= end
    want = top + T.WAIST + (y.max() - y) / np.ptp(y) * (bottom - top - T.WAIST - T.trouser_photo.uneven(bottom - top))
    assert np.allclose(row[leg], want[leg], atol=1e-6), (case, "a leg's rows moved with the waist")


def beside(P, a, b):
    """cm from the line a-b, for points between its ends"""
    d = b - a
    s = ((P - a) @ d) / (d @ d)
    return np.where((s >= -1e-6) & (s <= 1 + 1e-6), np.abs(np.cross(np.r_[d, 0], np.c_[P - a, 0 * s])[:, 2]) / np.linalg.norm(d), 99)


def share(x, inner, outer):
    return np.clip((x - inner) / (outer - inner), 0, 1)


def cut_out(d):
    """the photos with a clear ground, black under it, give each point the same place"""
    places = {}
    for pre in ("clear_", ""):
        pathlib.Path(d, "photos.json").write_text(json.dumps(dict(front=pre + "a.png", back=pre + "b.png")), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            T.main(d + "/j.npz", d + "/p.json", d + "/photos.json")
        with np.load(d + "/j_uv.npz") as z:
            places[pre] = z["uv"]
        with Image.open(d + "/j_tex.png") as im:
            assert im.getpixel((2, 2))[0] > 200, (pre, "a clear ground came out dark")
    assert np.abs(places["clear_"] - places[""]).max() < .006, "a cut-out is read otherwise"


def in_their_tones(d, r):
    top, bottom = r.uniform(.05, .2), r.uniform(.8, .95)
    note = dict(front="a.png", back="b.png", worn=dict(back=dict(file="a.png", top=top, bottom=bottom)))
    file, given, sent = pathlib.Path(d, "photos.json"), [], []
    file.write_text(json.dumps(note), encoding="utf-8")
    played = mock.patch.object(worn_tone, "toned", lambda *a: given.append(a) or {s: im // 2 for s, (im, _) in a[0].items()})
    joined = mock.patch.object(T.seam_tone, "met", lambda photos: sent.extend(rows for _, rows in photos) or [(255 - im, rows) for im, rows in photos])
    with played, joined, contextlib.redirect_stdout(io.StringIO()):
        T.main(d + "/j.npz", d + "/p.json", d + "/photos.json")
    assert len(given) == 1, "the photos worn were not used"
    flats, shots = given[0]
    assert sent[0] is flats["front"][1] and sent[1] is flats["back"][1], "one photo's rows were taken for the other's"
    with Image.open(d + "/j_tex.png") as im:
        both = np.asarray(im)
        for side, part in zip(("front", "back"), np.hsplit(both, [flats["front"][0].shape[1]])):
            assert (part[:len(flats[side][0])] == 255 - flats[side][0] // 2).all(), (side, "another picture than the toned one was written")
    (im, rows), = shots.values()
    assert list(shots) == ["back"] and (im == flats["front"][0]).all(), "another photo, or for the other side"
    assert np.allclose(rows, [top * len(im), bottom * len(im)]), ("the waist and the hem at", rows)
    note["worn"]["back"]["bottom"] = 1.3
    file.write_text(json.dumps(note), encoding="utf-8")
    try:
        T.main(d + "/j.npz", d + "/p.json", d + "/photos.json")
    except ValueError as e:
        assert "shares" in str(e), e
    else:
        raise AssertionError("a hem below the picture was taken")


def command(r):
    J, names, pattern, _ = cloth(r)
    with tempfile.TemporaryDirectory() as d:
        np.savez(d + "/j.npz", **J)
        np.savez(d + "/j_mesh.npz", names=np.array(names))
        pathlib.Path(d, "p.json").write_text(json.dumps(pattern), encoding="utf-8")
        for f, red in (("a.png", 90), ("b.png", 10)):
            im = drawing.drawn(r)[0]
            im[im.max(2) < 120] = [red, 40, 60]
            Image.fromarray(im).save(f"{d}/{f}")
            seen = np.where(im.astype(int).sum(2) > 600, 0, 255).astype(np.uint8)
            Image.fromarray(np.dstack([im * (seen > 0)[:, :, None], seen])).save(f"{d}/clear_{f}")
        rows = []
        for dip in (0, 60):
            pathlib.Path(d, "photos.json").write_text(json.dumps(dict(front="a.png", back="b.png", front_dip=dip)), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                T.main(d + "/j.npz", d + "/p.json", d + "/photos.json")
            with np.load(d + "/j_uv.npz") as z:
                rows.append(z["uv"][:, 1])
        in_their_tones(d, r)
        cut_out(d)
        with Image.open(d + "/j_tex.png") as im, np.load(d + "/j_uv.npz") as z:
            im = np.asarray(im)
            x, y = (z["uv"] * [im.shape[1], im.shape[0]]).astype(int).T
    back = np.array(["_b_" in n for n in names])[J["pid"]]
    red = im[y, x, 0]
    lower = (rows[1] - rows[0]) * len(im)
    assert np.isclose(lower[~back].max(), 60, atol=2) and np.allclose(lower[back], 0), "the front's dip"
    assert (red[back] == 10).mean() > .97 and (red[~back] == 90).mean() > .97, "a point found the other photo, or the ground"


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n in range(12):
        check((start, n), np.random.default_rng((start, n)))
    for n in range(20):
        forked(np.random.default_rng((start, n)))
    for n in range(20):
        gathered(np.random.default_rng((start, n)))
        cornered(np.random.default_rng((start, n)))
    for n in range(6):
        bitten(np.random.default_rng((start, n)))
        refused((start, n), np.random.default_rng((start, 40 + n)))
    command(np.random.default_rng(start))
    print("ok 12 pairs of trousers laid on their photos")
