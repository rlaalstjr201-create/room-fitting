"""A woven or printed check: the same few centimetres over and over. One repeat of it is read off a leg of the flat photo and made square, so that it can be
laid along the grain of a panel. (The photo itself, laid row by row as trouser_texture.py lays denim, bends the stripes wherever the leg changes width.)"""
import numpy as np
from scipy import ndimage as nd

import trouser_photo as photo

FINE = 18      # px a cm of the repeat
LOW, HIGH = 6, 34      # cm above the hem: a leg lies flat there, and nothing is sewn on it
IN = 1.5      # cm from the leg's edges, where the cloth turns away
LEAST = 2.      # cm: shorter repeats are the weave's own
ALIKE = .9      # of the best agreement: the shortest step that good is the repeat
SURE = .5      # cloth that agrees with itself less has no repeat
BOTH = .2      # of the way a check changes most: how much it changes along the other, at least. Stripes one way only, however they lean, do not
SLANT = .15      # a stripe leans by no more than this in the photo
OVER = .35      # of the leg's piece: the least that must lie on itself
MEET = .2      # of a repeat: the ends pass into one another over so much


def leg(im, rows, per, wide, tall, side=photo.LEFT):
    """a leg of the photo, FINE px a cm: rows up from the hem by `tall` (from, to), cm, columns in from its outer edge by `wide`, cm.
    rows: trouser_photo.rows(im); per: photo px a cm"""
    _, bottom, _, sides = rows
    way = 1 if side == photo.LEFT else -1
    up, over = np.arange(tall[0], tall[1], 1 / FINE), np.arange(wide[0], wide[1], 1 / FINE)
    edge = np.interp(up * per, np.arange(len(sides)), sides[::-1, side])
    at = np.repeat(bottom - up[:, None] * per, len(over), 1), edge[:, None] + way * over[None] * per
    return np.stack([nd.map_coordinates(im[..., k].astype(float), at, order=1, mode="nearest") for k in range(3)], 2)


def lines(a, along):
    """what changes along the rows' way (0) or the columns' way (1) within a few mm: the stripes that cross it, and not those that run with it"""
    return nd.gaussian_filter1d(nd.gaussian_filter1d(a, .15 * FINE, axis=along, order=1), .3 * FINE, axis=1 - along)


def agreement(a):
    """for every step (rows down, columns over) how well the cloth agrees with itself, -1 to 1; nothing where too little of it lies on
    itself. The middle is no step"""
    shape = [2 * n for n in a.shape[:2]]
    turned = lambda x: np.fft.rfft2(x, shape, axes=(0, 1))
    back = lambda x: np.fft.fftshift(np.fft.irfft2(x, shape, axes=(0, 1)), (0, 1))
    A, one, square = turned(a), turned(np.ones(a.shape[:2])), turned((a ** 2).sum(2))
    both, there, here = back((A * A.conj()).sum(2)), back(square * one.conj()), back(one * square.conj())
    n = back(one * one.conj())
    return np.where(n > OVER * n.max(), both / np.sqrt(np.maximum(there * here, 1e-9)), -1), (shape[0] // 2, shape[1] // 2)


def ahead(a, seen, way):
    """agreement() of the stripes that cross the way `seen`: for steps on along `way` from 0 (rows of the answer) and aside by no more than SLANT of it"""
    got, middle = agreement(lines(a, seen))
    got = got[middle[0]:] if way == 0 else got[:, middle[1]:].T
    aside = middle[1 - way]
    return np.where(np.abs(np.arange(got.shape[1]) - aside)[None] <= SLANT * np.arange(len(got))[:, None], got, -1), aside


def step(a, way):
    """(rows, columns) after which the cloth comes again along the rows' way (0) or the columns' way (1), or None. How far, the stripes that cross the way
    tell; how far aside, only those that run along it"""
    best = ahead(a, way, way)[0].max(1)
    peak = (best == nd.maximum_filter1d(best, int(FINE * LEAST / 2) | 1)) & (np.arange(len(best)) > LEAST * FINE)
    if not peak.any() or best[peak].max() < SURE:
        return None
    first = int(np.nonzero(peak & (best > ALIKE * best[peak].max()))[0][0])
    got, aside = ahead(a, 1 - way, way)
    off = int(got[first].argmax()) - aside
    return (first, off) if way == 0 else (off, first)


def both_ways(a):
    """how much the cloth changes along the way it changes least, of the way it changes most: 0 for stripes one way only, 1 for a check as strong both ways"""
    g = np.stack([nd.gaussian_filter(a, (.2 * FINE, .2 * FINE, 0), order=o)[4:-4, 4:-4].ravel() for o in ((1, 0, 0), (0, 1, 0))])
    least, most = np.linalg.eigvalsh(g @ g.T)
    return np.sqrt(max(least, 0) / max(most, 1e-9))


def repeat(a):
    """(one step down the cloth, one step across it) after which it comes again, or None: the cloth has no check"""
    down = step(a, 0)
    if down is None:
        return None
    if not both_ways(a) > BOTH:
        print(f"stripes one way, or a check much fainter the other way ({both_ways(a):.2f} of {BOTH}): not taken for a check")
        return None
    tall, middle = int(.6 * down[0]), len(a) // 2      # a leg's stripes lean one way at its top and another at its hem: across, so much of it as is needed
    over = step(a[max(middle - tall, 0):middle + tall], 1)
    return None if over is None else (down, over)


def tile(a, down, over):
    """one repeat, square, whose ends meet: the cloth and the cloth one repeat on pass into one another over MEET of it"""
    rows, cols = (int(round(np.hypot(*s))) for s in (down, over))
    y, x = np.mgrid[0:rows, 0:cols] / np.array([rows, cols])[:, None, None]
    corner = [(a.shape[k] - (1 + MEET) * (down[k] + over[k])) / 2 for k in (0, 1)]

    def look(i, j):
        at = [corner[k] + (y + i) * down[k] + (x + j) * over[k] for k in (0, 1)]
        return np.stack([nd.map_coordinates(a[..., k], at, order=1, mode="reflect") for k in range(3)], 2)
    wy, wx = (np.clip(1 - v / MEET, 0, 1)[..., None] for v in (y, x))
    return wy * (wx * look(1, 1) + (1 - wx) * look(1, 0)) + (1 - wy) * (wx * look(0, 1) + (1 - wx) * look(0, 0))


def piece(im, rows, per):
    """clean cloth of the leg on the picture's left, rows from the waist's side down"""
    wide = np.median(np.diff(rows[3][-int(HIGH * per):-int(LOW * per)][:, :2], axis=1)) / per
    return leg(im, rows, per, (IN, wide - IN), (LOW, HIGH))[::-1]


def read(im, rows, per):
    """the check of the photo's cloth, one repeat, rows from the waist's side down, columns as in the picture; or None"""
    a = piece(im, rows, per)
    steps = repeat(a)
    if steps is None:
        return None
    size = max(np.hypot(*s) for s in steps) / FINE
    shade = nd.uniform_filter(a.mean(2), int(size * FINE), mode="reflect")
    return tile(a * (np.median(shade) / shade)[..., None], *steps)
