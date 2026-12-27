"""trouser_photo.py on drawn trousers whose edges are known: any ground, cloth, stance and size; the legs part in a wedge that begins one pixel wide.
  (1) the waist, the hem and both outer edges are found to 2 pixels, the inner ones to 3, and the crotch where the wedge can be seen
  (2) over the crotch both inner edges are the middle line
  (3) the same picture turned by up to .6 degrees or with one hem a little higher is read, its crotch where it was, and turned by 5 refused;
      so is any colour on any other
  (4) a button lying beside them and a hole in the cloth change nothing, nor does light cloth; legs that do not part, or only at the hem, and
      trousers cut off by the photo's edge are refused, not guessed
  (5) wide legs that lie against each other down to a fifth of the height above the hem are read, two from there on
  (6) the shade the trousers throw on the ground beside them is no cloth: the outer edges are where they were
Planted faults that must fail: FAULT=shade (taken for cloth), broad (an edge moved however far), bites (each row by itself), beyond (a pixel too far), ends
(left at waist and hem), dim (a dark shade taken for cloth), closed (the wedge not looked for), specks (everything that is not ground taken), torn (holes
left), ground (white taken for the ground), swapped (the inner edges exchanged), joined (not refused), bright (cloth taken for black), one (a row through one
leg taken for the crotch), light (the ground taken for the lighter), far (a turned photo taken), near (ragged cloth taken), size (as near to a large photo's
hem), cut (cut off, not refused), high (legs that lie together refused).
Run: python drape/test_trouser_photo.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import trouser_photo as P

FAULTS = {"shade": ("    out_of_shade(far[top:bottom + 1], sides)\n", ""), "broad": ("np.where(first <= wide, first, 0)", "first"),
          "bites": ("8 * wide + 1", "1"), "beyond": ("np.where(first <= wide, first, 0)", "np.where(first <= wide, first + 1, 0)"),
          "ends": ('"reflect"', '"nearest"'), "dim": ("seen > WHITE * np.median(seen", "seen > .3 * np.median(seen"),
          "closed": ("crotch = parted(far[top:], sides, crotch)", "pass"), "one": ("end = len(sides) - int(ONE * long)", "end = len(sides)"),
          "near": ("np.median(far[mask]) < SURE * OTHER", "False"), "far": ("whole[end:].sum() >= uneven(long)", "False"), "size": ("max(long / TALL, 1)", "1"),
          "light": ("return np.abs(im - ground).sum(2)", "return (ground - im).sum(2)"),
          "specks": ("(parts == np.bincount(parts.ravel())[1:].argmax() + 1)", "(parts > 0)"),
          "torn": ("mask = binary_fill_holes(", "mask = ("), "ground": ("ground = np.median", "ground = 0 * np.median"),
          "swapped": ("return x[0], x[k], x[k + 1], x[-1]", "return x[0], x[k + 1], x[k], x[-1]"),
          "joined": ("crotch > (1 - LONG) * len(sides)", "crotch >= len(sides)"), "high": ("LONG = .2 ", "LONG = .25 "),
          "bright": ("dark = np.median(", "dark = 0 * np.median("),
          "cut": ("if top == 0 or", "if False and")}
if FAULT:
    text = pathlib.Path(P.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), P.__file__, "exec"), P.__dict__)


def drawn(r, part=True, light=False):
    """(picture, waist row, hem row, crotch row, the four edges by row)"""
    tall, wide = int(r.integers(500, 900)), int(r.integers(420, 700))
    top, bottom = int(tall * r.uniform(.06, .12)), int(tall * r.uniform(.86, .94))
    crotch = int(top + (bottom - top) * r.uniform(.3, .42))
    y = np.arange(tall)
    down, legs = np.clip((y - top) / (bottom - top), 0, 1), np.clip((y - crotch) / (bottom - crotch), 0, 1)
    middle = wide / 2 + r.uniform(-15, 15) + r.uniform(-8, 8) * down
    waist, hem, apart = wide * r.uniform(.2, .26), wide * r.uniform(.3, .4), wide * r.uniform(.05, .1)
    half = waist + (hem - waist) * down
    edges = np.stack([middle - half, middle - .5 - apart * legs, middle + .5 + apart * legs, middle + half], 1)
    im = np.full((tall, wide, 3), r.integers(225, 252), float) + r.normal(0, 1.5, (tall, wide, 3))
    x = np.arange(wide)[None]
    legs_ = ((x >= edges[:, :1]) & (x <= edges[:, 1:2])) | ((x >= edges[:, 2:3]) & (x <= edges[:, 3:]))
    if not part:
        legs_ = (x >= edges[:, :1]) & (x <= edges[:, 3:])
    whole = (x >= edges[:, :1]) & (x <= edges[:, 3:]) & (y[:, None] < crotch)
    on = (legs_ | whole) & (y[:, None] >= top) & (y[:, None] <= bottom)
    im[on] = (r.uniform(150, 180, 3) if light else r.uniform(20, 70, 3)) + r.normal(0, 3 if light else 6, (on.sum(), 3))
    im[bottom - 60:bottom - 46, 2:14] = 90      # a button beside a leg
    hole = crotch + 20      # where it is wider than the gap between the legs
    im[hole:hole + 9, int(edges[hole, 0]) + 25:int(edges[hole, 0]) + 34] = im[-1, -1]
    im = gaussian_filter(im, (.8, .8, 0))      # no photo is sharper
    return np.clip(im, 0, 255).astype(np.uint8), top, bottom, crotch, edges


def check(seed, r):
    im, top, bottom, crotch, edges = drawn(r, light=seed[1] % 3 == 2)      # every third pair is a light one
    a, b, c, sides = P.rows(im)
    assert abs(a - top) <= 2 and abs(b - bottom) <= 2, (seed, "waist or hem", a - top, b - bottom)
    want = edges[a:b + 1]
    off = np.abs(sides - want)[4:-4]
    assert off[:, [P.LEFT, P.RIGHT]].max() < 2.5, (seed, "an outer edge", off.max(0))
    low = slice(c - a + 12, -4)
    assert np.abs(sides - want)[low][:, [P.INNER_LEFT, P.INNER_RIGHT]].max() < 3.5, (seed, "an inner edge", np.abs(sides - want)[low].max(0))
    seen = np.nonzero(edges[:, 2] - edges[:, 1] > 3)[0]
    assert crotch - 3 <= c <= seen[seen > crotch][0] + 6, (seed, "the crotch", c - crotch)
    up = sides[: c - a - 6]
    assert np.allclose(up[:, 1], up[:, 2], atol=.2) and np.abs(up[:, 1] - edges[a:c - 6, [0, 3]].mean(1)).max() < 12, (seed, "no middle line")


def shaded(seed, r):
    """a line of shade along one side; and one side whose cloth is faded or has pale checks, which are no shade"""
    im, top, bottom, _, edges = drawn(r)
    side, x = r.choice([0, 3]), np.arange(im.shape[1])[None]
    out = (edges[:, [side]] - x) * (1 if side == 0 else -1)      # pixels outwards from the edge
    level = (np.arange(len(im)) >= top) & (np.arange(len(im)) <= bottom)
    shade, faded = (out > 0) & (out < max(r.uniform(.6, .8) * P.SHADE * (bottom - top), 3)) & level[:, None], (out <= 0) & (out > -11) & level[:, None]
    ground = np.median(im[-12:].reshape(-1, 3), 0)
    square = int(P.SHADE * (bottom - top))      # as deep as a shade may be
    check = (out <= 0) & ((np.arange(len(im))[:, None] // square + np.floor(-out / square)) % 2 == 1) & level[:, None]
    x = int(edges[40 + top, [0, 1]].mean())
    cloth = np.median(im[top + 35:top + 45, x - 5:x + 5].reshape(-1, 3), 0)
    for what, where, dark in (("shade", shade, .4 * (ground - cloth)), ("a faded edge", faded, 60), ("checks", check, 50)):
        new = im.astype(float)
        new[where] = ground - dark
        a, b, _, sides = P.rows(new.round().astype(np.uint8))
        off = np.abs(sides[:, side] - edges[a:b + 1, side])[6:-6]
        assert np.percentile(off, 95) < 1.3, (seed, what, "the edge is off by", off.max())
        assert what != "shade" or max(np.median(off[:20]), np.median(off[-20:])) < 1.3, (seed, "the shade stays at an end")


def turned(seed, r):
    """a photo that was not laid straight, and a hem that lies higher"""
    im, top, bottom, crotch, edges = drawn(r)
    ground = np.median(im[-12:].reshape(-1, 3), 0)
    for deg in (r.uniform(.2, .6), -r.uniform(.2, .6), 5, -5):
        a = np.radians(deg)
        way = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        c = np.array([crotch, edges[crotch].mean()])      # turned about the crotch, which stays
        big = np.stack([affine_transform(im[:, :, k].astype(float), way, c - way @ c, order=1, cval=ground[k]) for k in range(3)], 2)
        if abs(deg) == 5:
            try:
                P.rows(big.astype(np.uint8))
            except ValueError:
                continue
            raise AssertionError((seed, "turned by", deg, "and not refused"))
        got = P.rows(big.astype(np.uint8))[2]
        assert abs(got - crotch) < 40, (seed, "turned by", deg, "the crotch is", got, "not", crotch)
    short, up = im.copy(), int(r.integers(1, P.UNEVEN - 2))      # the blur takes two more
    short[bottom - up:bottom + 3, :int(edges[bottom, 1:3].mean())] = ground
    assert abs(P.rows(short)[2] - P.rows(im)[2]) <= 2, (seed, "one hem higher by", up)


def larger(seed, r):
    """what is read, or refused, in a photo is so in the same one three times as large"""
    im, top, bottom, _, edges = drawn(r)
    for up in (1, 14):
        short = im.copy()
        short[bottom - up:bottom + 3, :int(edges[bottom, 1:3].mean())] = np.median(im[-12:].reshape(-1, 3), 0)
        said = []
        for big in (short, short.repeat(3, 0).repeat(3, 1)):
            try:
                P.rows(big)
                said.append("read")
            except ValueError:
                said.append("refused")
        assert said == [["refused", "read"][up == 1]] * 2, (seed, "one hem", up, "higher, and three times that", said)


def coloured(seed, r):
    """the same trousers in every colour on every other: read as the dark ones on white are"""
    im, _, bottom, _, _ = drawn(r)
    on = np.clip((im[-1, -1].astype(float).mean() - im.mean(2)) / (im[-1, -1].mean() - 45.), 0, 1)[:, :, None]
    first = P.rows((np.array([240, 240, 240]) * (1 - on) + 45 * on).astype(np.uint8))
    for cloth, ground in ((250, 128), (225, 180), (240, 0), ([200, 60, 60], [90, 150, 90])):
        got = P.rows((np.array(ground) * (1 - on) + np.array(cloth) * on * np.ones(3)).astype(np.uint8))
        assert np.abs(np.subtract(got[:2], first[:2])).max() <= 2 and abs(got[2] - first[2]) <= 6, (seed, cloth, ground, got[:3], "not", first[:3])
        rows = np.arange(got[2] + 12, bottom - 6)      # of the photo: the waist may be found a pixel higher
        assert np.abs(got[3][rows - got[0]] - first[3][rows - first[0]]).max() < 3.5, (seed, cloth, ground, "an edge of a leg")


def near(seed, r):
    """plain cloth ever nearer to the ground's colour: read rightly, or refused by what is wrong"""
    im, *_ = drawn(r)
    on = np.clip((im[-1, -1].astype(float).mean() - im.mean(2)) / (im[-1, -1].mean() - 45.), 0, 1)[:, :, None]
    first, said = P.rows((245 * (1 - on) + 45 * on * np.ones(3)).astype(np.uint8)), 0
    for less in (60, 40, 32, 28, 27, 26, 25, 24, 20, 5, 0):
        try:
            got = P.rows((245 * (1 - on) + (245 - less) * on * np.ones(3)).round().astype(np.uint8))
        except ValueError as e:
            assert "colour" in str(e) and less < 40, (seed, less, e)
            said += 1
            continue
        rows = np.arange(max(got[2], first[2]) + 12, min(got[1], first[1]) - 6)
        assert np.abs(got[3][rows - got[0]] - first[3][rows - first[0]]).max() < 4.5, (seed, "cloth", less, "darker than the ground is misread")
    assert said >= 3, (seed, "cloth of the ground's colour taken")


def touching(seed, r, first):
    """wide legs that lie against each other far below the crotch: read, their outer edges and the part where they are two"""
    im, top, bottom, crotch, edges = drawn(r)
    low = bottom - int((.212 if first else r.uniform(.21, .3)) * (bottom - top))
    ink = im[top + 40, int(edges[top + 40].mean())]
    for y in range(crotch - 5, low):
        im[y, int(edges[y, 1]) - 3:int(edges[y, 2]) + 4] = ink
    a, _, c, sides = P.rows(im)
    want = edges[a:a + len(sides)]
    assert abs(c - low) < 14, (seed, "the legs part at", c, "not", low)
    assert np.abs(sides - want)[4:-4][:, [P.LEFT, P.RIGHT]].max() < 2.5, (seed, "an outer edge")
    assert np.abs(sides - want)[low - a + 12:-4].max() < 3.5, (seed, "an inner edge")


def refused(r):
    im, top, bottom, crotch, edges = drawn(r)
    left = int(edges[bottom, 0]) + 8
    stub = im.copy()      # joined nearly down to the hem
    low = bottom - int(.185 * (bottom - top))
    for y in range(crotch - 5, low):
        stub[y, int(edges[y, 1]) - 3:int(edges[y, 2]) + 4] = im[top + 40, int(edges[top + 40].mean())]
    cut = {"below": im[:bottom - 20], "above": im[top + 9:], "at the side": im[:, left:]}
    for what, bad in (cut | {"one piece": drawn(r, part=False)[0], "parted at the hem only": stub}).items():
        try:
            P.rows(bad)
        except ValueError:
            continue
        raise AssertionError(f"{what}: not refused")


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n in range(12):
        check((start, n), np.random.default_rng((start, n)))
        shaded((start, n), np.random.default_rng((start, n)))
    for n in range(4):
        turned((start, n), np.random.default_rng((start, 70 + n)))
        larger((start, n), np.random.default_rng((start, 130 + n)))
        touching((start, n), np.random.default_rng((start, 150 + n)), n == 0)
        near((start, n), np.random.default_rng((start, 110 + n)))
        coloured((start, n), np.random.default_rng((start, 90 + n)))
    refused(np.random.default_rng(start))
    print("ok 12 pairs of trousers read from a drawing")
