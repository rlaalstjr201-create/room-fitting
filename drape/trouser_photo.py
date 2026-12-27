"""A pair of trousers lying flat in a shop photo on a plain ground: row by row, where each leg begins and ends."""
import numpy as np
from scipy.ndimage import binary_fill_holes, binary_opening, gaussian_filter1d, label, percentile_filter

OTHER = 75      # the three colours together: that far from the ground's colour is cloth
SURE = 1.2      # times that: cloth whose middle colour is nearer to the ground's comes out ragged
LEGS = .2      # of the height: over it a gap in a row is no gap between legs
GAP = 6      # pixels
WHITE, EDGE = .5, .14      # from the cloth's colour to the ground's: how near the wedge between the legs comes in its middle, and where it ends
ONE = .06      # of the height: so near the hem a row may cross one leg only, where the photo is turned or a hem lies higher
UNEVEN, TALL = 6, 790      # pixels, and more in trousers taller than that: one leg that ends so much higher than the other would show the ground at its hem
LONG = .2      # of the height: legs seen apart over less than that are none, but a hem that was cut or drawn. Wide legs lie side by side far down
SHADE = .01      # of the height: the cloth's own shade on the ground is no wider
LEFT, INNER_LEFT, INNER_RIGHT, RIGHT = range(4)      # the columns of `sides`, as seen in the photo


def uneven(long):
    """how much higher one leg may not end, for trousers so many pixels long. trouser_texture.py keeps this far from the hem"""
    return UNEVEN * max(long / TALL, 1)


def from_ground(im):
    """how far each point's colour is from the ground's, the three colours together"""
    ground = np.median(np.r_[im[-12:, :].reshape(-1, 3), im[:, -12:].reshape(-1, 3)], 0)
    return np.abs(im - ground).sum(2)


def cloth(far):
    """the largest thing in the photo that is not the ground, its holes filled"""
    mask = binary_opening(far > OTHER, iterations=2)
    parts, n = label(mask)
    if n:
        mask = binary_fill_holes(parts == np.bincount(parts.ravel())[1:].argmax() + 1)
    if not n or np.median(far[mask]) < SURE * OTHER:
        raise ValueError("the cloth's colour is too near to the ground's in this photo")
    return mask


def row_ends(row, legs):
    """the row's two ends, and the ends of its widest gap where it lies among the legs"""
    x = np.nonzero(row)[0]
    gap = np.diff(x)
    k = gap.argmax() if len(gap) else 0
    if legs and len(gap) and gap[k] > GAP:
        return x[0], x[k], x[k + 1], x[-1]
    return x[0], np.nan, np.nan, x[-1]


def out_of_shade(far, sides):
    """in place: the outer edges from the shade the cloth throws onto the ground, which the mask takes along, to where it is the cloth's own colour.
    Shade runs along the seam and a check does not: a row goes no further than most of those above and below it.
    far: from_ground of the photo's rows from the waist down"""
    wide = max(round(SHADE * len(sides)), 1)
    for column, inward in ((LEFT, 1), (RIGHT, -1)):
        at = sides[:, column].astype(int)[:, None] + inward * np.arange(3 * wide)
        seen = np.take_along_axis(far, at.clip(0, far.shape[1] - 1), 1)
        own = seen > WHITE * np.median(seen[:, wide:], axis=1)[:, None]      # nearer to the cloth beside it than to the ground
        first = own.argmax(1)
        sides[:, column] += inward * percentile_filter(np.where(first <= wide, first, 0), 25, 8 * wide + 1, mode="reflect")


def two_legs(sides, long):
    """in place: the rows by the hem that cross one leg only take the edges of the last row that crosses both -> the row under which the legs are two"""
    whole = np.isnan(sides[:, INNER_LEFT])
    end = len(sides) - int(ONE * long)
    crotch = np.nonzero(whole[:end])[0].max() + 1
    if crotch > (1 - LONG) * len(sides):
        raise ValueError("the legs do not part in this photo")
    if whole[end:].sum() >= uneven(long):
        raise ValueError(f"one leg ends {whole[end:].sum()} pixels higher than the other: the photo is turned, or the trousers do not lie straight")
    for r in np.nonzero(whole[end:])[0] + end:
        sides[r] = sides[r - 1]
    return crotch


def parted(far, sides, crotch):
    """The thin wedge of ground where the legs part, found by its colour: the mask closes it, and the seams came out white there. Moves the inner edges
    onto the cloth -> the row where the wedge begins. far: from_ground of the photo's rows from the waist down"""
    light, ground = -far, 0      # so that the ground is the lightest, whatever lies on it
    first = crotch
    for r in range(crotch - 60, len(sides) - 12):
        c = int(round(sides[r, INNER_LEFT:RIGHT].mean()))
        x = c - 6 + int(light[r, c - 6:c + 7].argmax())
        dark = np.median(light[r, int(sides[r, LEFT]):int(sides[r, RIGHT]) + 1])
        white, edge = (dark + share * (ground - dark) for share in (WHITE, EDGE))
        if light[r, x] < white:
            continue
        low, high = x, x
        while light[r, low] > edge and low > sides[r, LEFT]:
            low -= 1
        while light[r, high] > edge and high < sides[r, RIGHT]:
            high += 1
        sides[r, INNER_LEFT:RIGHT] = min(low, sides[r, INNER_LEFT]), max(high, sides[r, INNER_RIGHT])
        first = min(first, r)
    return first


def rows(im):
    """im: (h, w, 3) -> (the row of the waist, of the hem, of the crotch, sides: for each row from waist to hem four columns). Over the crotch both inner
    ones are the middle line"""
    far = from_ground(im.astype(int))
    mask = cloth(far)
    wide = mask.sum(1)
    top, bottom = np.nonzero(wide > .3 * wide.max())[0][[0, -1]]
    sides = np.array([row_ends(mask[y], y - top > LEGS * (bottom - top)) for y in range(top, bottom + 1)], float)
    crotch = two_legs(sides, bottom - top)
    if top == 0 or bottom == len(im) - 1 or sides[:, LEFT].min() == 0 or sides[:, RIGHT].max() == im.shape[1] - 1:
        raise ValueError("the trousers are cut off by the photo's edge")
    out_of_shade(far[top:bottom + 1], sides)
    waist = (sides[5:30, LEFT] + sides[5:30, RIGHT]).mean() / 2
    sides[:crotch, INNER_LEFT:RIGHT] = np.linspace(waist, sides[crotch, INNER_LEFT:RIGHT].mean(), crotch)[:, None]
    sides = gaussian_filter1d(sides, 2, axis=0, mode="nearest")
    crotch = parted(far[top:], sides, crotch)
    return top, bottom, top + crotch, sides
