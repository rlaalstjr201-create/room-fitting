"""check_cloth.py on drawn photos of trousers, of a check that is known.
  (1) the repeat is found, down and across, though the stripes lean and the light is uneven, in cloth as rough as a real photo's, and where the check is
      fainter one way; plain cloth, cloth with fades and grain, and cloth with stripes one way only, upright or leaning, have none
  (2) in the repeat a leaning stripe stands upright, and its ends meet
Planted faults that must fail: see FAULTS. python drape/test_check_cloth.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_cloth as C

FAULT = os.environ.pop("FAULT", "") if __name__ == "__main__" else ""
FAULTS = {"oneway": ("both_ways(a) > BOTH", "True"), "faint": ("BOTH = .2 ", "BOTH = .5 "), "short": ("ALIKE = .9 ", "ALIKE = .7 "),
          "sure": ("SURE = .5 ", "SURE = .6 "), "hem": ("LOW, HIGH = 6, 34", "LOW, HIGH = 2, 34"), "waist": ("LOW, HIGH = 6, 34", "LOW, HIGH = 6, 58"),
          "threads": (".15 * FINE, axis", ".05 * FINE, axis"),
          "aside": ("ahead(a, 1 - way, way)", "ahead(a, way, way)"), "met": ("np.clip(1 - v / MEET, 0, 1)", "np.clip(0 * v, 0, 1)"),
          "crossed": ("for v in (y, x))", "for v in (x, y))"),
          "leant": ("+ (y + i) * down[k] + (x + j) * over[k]", "+ (y + i) * down[k] * (k == 0) + (x + j) * over[k] * (k == 1)")}
if FAULT:
    text = pathlib.Path(C.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), C.__file__, "exec"), C.__dict__)
PER, TALL, HALF = 7., 100., 27.      # px a cm of the photo; cm: the trousers, half their width


def stripes(r, size):
    """a function of cm: the colour of threads that come again after `size` cm, three stripes of their own width and strength in each repeat"""
    at, wide, much = r.uniform(0, size, 3), r.uniform(.25, .6, 3), r.choice([-1, 1], (3, 3)) * r.uniform(25, 45, (3, 3))
    return lambda x: sum((np.abs((x - a + size / 2) % size - size / 2) < w)[..., None] * m for a, w, m in zip(at, wide, much))


def check(r):
    """(its repeat down and across, cm; colour(x, y))"""
    down, over = r.uniform(4, 9), r.uniform(5, 9.5)
    rows, columns, ground = stripes(r, down), stripes(r, over), np.array([120., 125, 150])
    return (down, over), lambda x, y: np.clip(ground + rows(y) + columns(x), 55, 250)


def photo(r, colour, lean=0.):
    """trousers of straight legs that part 60 cm under the waist, each leg's check beginning at its own place.
    (picture, rows, [each leg's (x, y) of its hem corner])"""
    h, w = int(TALL * PER) + 40, int(2 * HALF * PER) + 60
    y, x = np.mgrid[0:h, 0:w].astype(float)
    top, bottom, left, right, middle = 20, 20 + int(TALL * PER), 30., 30 + 2 * HALF * PER, 30 + HALF * PER
    up, at, im = (bottom - y) / PER, r.uniform(0, 9, (2, 2)), np.full((h, w, 3), 245.)
    for k, (a, b, way) in enumerate(((left, middle, 1), (right, middle, -1))):
        on = (way * (x - a) >= 0) & (way * (b - x) > 0) & (up >= 0) & (up <= TALL)
        im[on] = colour(((x - a) / PER + lean * up * way + at[k, 0])[on], (up + at[k, 1])[on])
    n = bottom - top + 1
    gap = np.where(np.arange(n) > 60 * PER, 1. * PER, 0)
    sides = np.c_[np.full(n, left), middle - gap, middle + gap, np.full(n, right)]
    light = 1 + .1 * np.sin(x / 90 + r.uniform(0, 6)) * np.sin(y / 120)
    im = nd.gaussian_filter(im, (.7, .7, 0)) * light[..., None] + r.normal(0, 3, im.shape)
    return im.clip(0, 255).astype(np.uint8), (top, bottom, top + int(60 * PER), sides), at


def near(a, b):
    """how alike two rows of colours are, -1 to 1"""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum())


def found(seed, r):
    (down, over), colour = check(r)
    lean = r.choice([-1, 1]) * r.uniform(.08, .13)
    im, rows, _ = photo(r, colour, lean)
    aside = C.repeat(C.piece(im, rows, PER))[0][1] / C.FINE
    assert abs(aside - lean * down) < .15, (seed, "the repeat below lies aside by", aside, "not", lean * down)
    one = C.read(im, rows, PER)
    assert one is not None, (seed, "no repeat found", down, over)
    got = np.array(one.shape[:2]) / C.FINE
    assert np.abs(got - [down, over]).max() < .12, (seed, "the repeat", got, "not", (down, over))
    y, x = np.mgrid[0:one.shape[0], 0:one.shape[1]] / C.FINE
    x, y, few = x[::4, ::4], y[::4, ::4], one[::4, ::4].reshape(-1, 3)
    best = max(near(few, colour(x + i, -y + j).reshape(-1, 3)) for i in np.arange(0, over, .2) for j in np.arange(0, down, .2))
    assert best > .88, (seed, "the repeat is another cloth", best)
    faded = lambda x, y: (130 + 40 * np.sin(x / 9) * np.sin(y / 14))[..., None] * [.8, .9, 1.1]
    for name, plain in (("plain", lambda x, y: np.full((*np.shape(x), 3), 130.)), ("faded", faded),
                        ("striped", lambda x, y: colour(x, 0 * y)), ("striped, leaning", lambda x, y: colour(x, 0 * y))):
        im, rows, _ = photo(r, plain, lean * name.endswith("leaning"))
        assert C.read(im, rows, PER) is None, (seed, "a check in cloth that is", name)
    im, rows, _ = photo(r, lambda x, y: colour(x, 0 * y) + .35 * (colour(0 * x, y) - colour(0 * x, 0 * y)))
    assert C.read(im, rows, PER) is not None, (seed, "a check fainter one way is not found")


def upright(seed, r):
    (down, over), colour = check(r)
    lean = r.choice([-1, 1]) * r.uniform(.08, .13)
    y, x = np.mgrid[0:int(28 * C.FINE), 0:int(22 * C.FINE)] / C.FINE
    one = C.tile(colour(x - lean * y, -y), (round(down * C.FINE), round(lean * down * C.FINE)), (0, round(over * C.FINE)))
    seen = C.lines(one, 1)[:, C.FINE // 2:-C.FINE // 2].mean(2)
    quarter = len(seen) // 4
    alike = np.corrcoef(seen[:quarter].mean(0), seen[-quarter:].mean(0))[0, 1]
    assert alike > .95, (seed, "the stripes lean in the repeat: its top and its bottom agree by", alike)


def faint(seed, r):
    """a repeat like a real photo's: stripes that nearly come again sooner, over a hem that is gathered and dark and under hips where the cloth
    lies otherwise, in cloth so rough that it agrees with itself by about .6"""
    (down, over), colour = check(r)
    again = lambda x, y: 125 + .4 * sum(colour(x + .43 * k * over, y + .43 * k * down) - [120., 125, 150] for k in range(4))
    state = r.bit_generator.state
    im, rows, _ = photo(r, again)
    r.bit_generator.state = state
    aside = photo(r, lambda x, y: again(x + over / 2, y + down / 2))[0]
    for part, light in ((np.s_[rows[1] - int(5 * PER):rows[1]], .4), (np.s_[rows[0]:rows[2]], 1)):
        im[part] = np.where(aside[part] < 235, light * aside[part], im[part])
    rough = nd.gaussian_filter(r.normal(0, 1, im.shape), (.8, .8, 0))
    im = (im + 12.5 * rough / rough.std()).clip(0, 255).astype(np.uint8)
    got = C.repeat(C.piece(im, rows, PER))
    off = [abs((cm / own + .5) % 1 - .5) * own for cm, own in ((got[0][0] / C.FINE, down), (got[1][1] / C.FINE, over))] if got else [0]
    assert max(off) < .3, (seed, "neither the repeat of rough cloth nor some of them", got, down, over)
    return got is not None


def meets(seed, r):
    """the repeat's ends meet though the cloth grows lighter: no step at its edges larger than within it"""
    (down, over), y, x = (5., 6.), *np.mgrid[0:int(28 * C.FINE), 0:int(22 * C.FINE)] / C.FINE
    one = C.tile((100 + 4 * y + 4 * x)[..., None] * [1., 1, 1], (round(down * C.FINE), 0), (0, round(over * C.FINE)))
    for way in (0, 1):
        step = np.abs(np.diff(np.concatenate([one, one[:2]] if not way else [one, one[:, :2]], way), axis=way)).max()
        assert step < 4, (seed, "a line where the repeats meet", way, step)


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n in range(3):
        found((start, n), np.random.default_rng((start, n)))
        upright((start, n), np.random.default_rng((start, 90 + n)))
    rng = np.random.default_rng((start, 150))
    read = [faint((start, n), rng) for n in range(6)]
    assert sum(read) >= 5, (start, "no repeat in cloth as rough as the real photo's", read)      # the limits as they are lose one of twelve
    meets(start, rng)
    print("ok 9 checks found, other cloth has none")
