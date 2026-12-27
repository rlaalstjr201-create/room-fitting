"""seam_tone.py on drawn trousers whose front and back are two photos of other sizes and other tones, all random.
  (1) beside each side seam the front and the back have one tone at every height, the one between theirs; the wearer's left goes with the left
  (2) the middle of each leg, the ground and the size of the pictures stay as they were
  (3) only the tone moves: grain, and a stitch, a rivet or a pale crease at the seam stand out from the cloth beside them as they did
  (4) two photos that agree already stay as they are
Planted faults that must fail: FAULT=crossed (the front's left with the back's right), front (only the front goes), all (the same all over the leg), rivet
(the mean for the middle colour), ground (toned too), rows (the back's waist taken for the front's), bare (not the last pixels at the side), stitch (the
tone is read on the seam's stitches), loop (not evened along the seam), wiped (what is pale gets the cloth's colour).
Run: python drape/test_seam_tone.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import color

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.get("FAULT", "")
import seam_tone as S

FAULTS = {"crossed": ("(trouser_photo.LEFT, trouser_photo.RIGHT), (trouser_photo.RIGHT, trouser_photo.LEFT)",
                      "(trouser_photo.LEFT, trouser_photo.LEFT), (trouser_photo.RIGHT, trouser_photo.RIGHT)"),
          "front": ("ends, (1, -1))", "ends, (2, 0))"), "all": ("np.clip(1 - far / REACH, 0, 1)", "np.ones_like(far)"),
          "rivet": ("np.median(lab[", "np.mean(lab["),
          "bare": ("[trouser_photo.LEFT]] - 1)", "[trouser_photo.LEFT]] + 6)"), "stitch": ("SEEN = .008, .03", "SEEN = 0, .008"),
          "loop": ("ALONG = .015", "ALONG = 1e-6"),
          "wiped": ("    done = []\n", "    done = []\n    labs = [np.where(lab[..., :1] > 80, 50, lab) * [1, 1, 1] for lab in labs]\n"),
          "ground": ("np.where(on[..., None], toned, im)", "toned"), "rows": ("sides, column, 1 if", "sides[::-1], column, 1 if")}
if FAULT:
    text = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), S.__file__, "exec"), S.__dict__)


def fade(r, tall):
    """a tone for each row, L a b: it changes over a fifth of the height or slower"""
    at = np.linspace(0, 1, 6)
    return np.stack([np.interp(np.linspace(0, 1, tall), at, r.uniform(*span, 6)) for span in ((38, 58), (-4, 0), (-24, -14))], 1)


def drawn(r, edges=None):
    """((picture, rows as trouser_photo.rows says), the tone of each side by row, the picture without what lies on the seams)"""
    tall, wide = int(r.integers(620, 800)), int(r.integers(480, 560))
    top, bottom = int(tall * r.uniform(.06, .12)), int(tall * r.uniform(.86, .94))
    n = bottom - top + 1
    down = np.linspace(0, 1, n)
    half = wide * (r.uniform(.2, .26) + r.uniform(.06, .12) * down)
    middle = wide / 2 + r.uniform(-9, 9)
    sides = np.stack([middle - half, middle - .5 - 0 * down, middle + .5 + 0 * down, middle + half], 1)
    left, right = (np.stack([np.interp(down, np.linspace(0, 1, len(e)), e[:, k]) for k in range(3)], 1) for e in edges) if edges else (fade(r, n), fade(r, n))
    x = np.arange(wide)[None]
    part = np.clip((x - sides[:, [0]]) / (sides[:, [3]] - sides[:, [0]]), 0, 1)[..., None]
    lab = np.zeros((tall, wide, 3)) + [97, 0, 0]
    cloth = left[:, None] * (1 - part) + right[:, None] * part
    cloth = cloth + r.normal(0, 2, (n, wide, 1)) * [1, 0, 0]
    on = (x >= sides[:, [0]]) & (x <= sides[:, [3]])
    lab[top:bottom + 1][on] = cloth[on]
    return lab, (top, bottom, top + n // 3, sides), (left, right)


def picture(lab):
    return (color.lab2rgb(lab).clip(0, 1) * 255).round().astype(np.uint8)


def beside(im, rows, column, height, away):
    """the mean colour of a patch of cloth so far (a share of the height) from the side, at that height"""
    top, bottom, _, sides = rows
    tall = bottom - top
    r = int(height * tall)
    c = int(sides[r, column] + (1 if column == 0 else -1) * away * tall)
    w = max(int(.007 * tall), 3)
    return color.rgb2lab(im[top + r - 2 * w:top + r + 2 * w + 1, c - w:c + w + 1]).reshape(-1, 3).mean(0)


def stitched(lab, rows, column):
    """a pale line along the whole side seam, 2 to 7 mm from it on a metre"""
    top, bottom, _, sides = rows
    for k, x in enumerate(sides[:, column]):
        a, b = (x + (1 if column == 0 else -1) * share * (bottom - top) for share in (.002, .0065))
        lab[top + k, int(round(min(a, b))):int(round(max(a, b))) + 1, 0] += 14


def even(seed, step, sides):
    """what was added is as much on the last pixels at the side, and on a rivet or a stitch, as on the cloth beside them"""
    rows = np.arange(len(sides))
    for column, way in ((0, 1), (3, -1)):
        both = np.stack([step[rows, (sides[:, column] + way * k).round().astype(int)] for k in range(1, 20)], 1)
        near, on = both[:, :4], both[:, 7:]
        assert abs(np.median(near - np.median(on[:, :4], 1)[:, None])) < 1.2, (seed, column, "a bare strip at the side")
        assert np.abs(gaussian_filter(np.concatenate([near, on], 1), (0, 1)) - np.median(on, 1)[:, None]).max() < 3.5, (seed, column, "a mark is not as it was")


def check(seed, r):
    front, back = drawn(r), drawn(r)
    marks = []
    for lab, rows, _ in (front, back):      # a rivet beside each seam, and a pale stitch along it
        tall, plain = rows[1] - rows[0], lab.copy()
        for column in (0, 3):
            y, inward = rows[0] + int(r.uniform(.2, .8) * tall), 1 if column == 0 else -1
            c = int(rows[3][y - rows[0], column]) + inward * int(.016 * tall)
            lab[y - 3:y + 4, c - 3:c + 4] = [85, 2, 8]
            stitched(lab, rows, column)
            marks.append((y - rows[0]) / tall)
    photos = [(picture(lab), rows) for lab, rows, _ in (front, back)]
    got = S.met([(im.copy(), rows) for im, rows in photos])
    for h in (.016, .05, .3, .55, .8, .95, .984):
        for a, b in ((0, 3), (3, 0)):
            was = [beside(im, rows, c, h, .017) for (im, rows), c in zip(photos, (a, b))]
            now = [beside(im, rows, c, h, .017) for (im, rows), c in zip(got, (a, b))]
            near = min(abs(h - y) for y in marks) < .05
            assert near or np.abs(now[0] - now[1]).max() < max(.3 * np.abs(was[0] - was[1]).max(), 2.5), (seed, h, a, "the tones do not meet", now, was)
            assert near or np.abs(np.mean(now, 0) - np.mean(was, 0)).max() < 2, (seed, h, a, "not the tone between them")
    for (im, rows), (new, said) in zip(photos, got):
        assert said is rows and new.shape == im.shape and new.dtype == np.uint8, (seed, "another picture")
        top, bottom, _, sides = rows
        x, tall = np.arange(im.shape[1])[None], bottom - top
        far = np.minimum(np.abs(x - sides[:, [0]]), np.abs(x - sides[:, [3]])) / tall > .102      # a tenth of the height, whatever the code says
        off = np.abs(new.astype(int) - im)
        assert off[top:bottom + 1][far].max() <= 1 and off[:top].max() == off[bottom + 1:].max() == 0, (seed, "changed far from a seam")
        assert off[top:bottom + 1][(x < sides[:, [0]] - 1) | (x > sides[:, [3]] + 1)].max() == 0, (seed, "the ground is toned")
        step = color.rgb2lab(new) - color.rgb2lab(im)
        for k in range(3):
            even(seed, step[top:bottom + 1, :, k], sides)
        step = step[..., 0]
        cloth = step[top + 4:bottom - 3][:, int(sides[:, 0].max()) + 2:int(sides[:, 3].min()) - 1]
        rough = np.abs(cloth - gaussian_filter(cloth, 3))
        assert np.percentile(rough, 99) < .8, (seed, "the grain is not as it was", np.percentile(rough, 99))


def same(seed, r):
    """a loop or a pale crease on one side, over less than half of where the tone is read, is no other tone"""
    lab, rows, (left, right) = drawn(r)
    other = drawn(r, (right, left))      # from behind the wearer's sides are the other way round
    tall = rows[1] - rows[0]
    y = int(rows[0] + .5 * tall)
    c = int(rows[3][y - rows[0], 0] + .012 * tall)
    lab[y - tall // 20:y + tall // 20, c:c + int(.0088 * tall)] = [95, 2, 8]
    stitched(lab, rows, 3)
    lab[y + tall // 5:y + tall // 5 + 4, c - int(.012 * tall) + 1:c + int(.025 * tall)] = [95, 2, 8]      # a loop across all of it, 5 mm of the metre high
    photos = [(picture(lab), rows), (picture(other[0]), other[1])]
    for (im, _), (new, _) in zip(photos, S.met(photos)):
        off = np.abs(color.rgb2lab(new) - color.rgb2lab(im)).max(2)
        assert np.percentile(off, 99.5) < 1.6, (seed, "photos that agree are changed by", np.percentile(off, 99.5))


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n in range(5):
        check((start, n), np.random.default_rng((start, n)))
        same((start, n), np.random.default_rng((start, 50 + n)))
    print("ok 5 pairs of photos meet at the side seams")
