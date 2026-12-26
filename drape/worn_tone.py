"""A shop grades the flat photo of its trousers and the photos of someone in them differently. This carries the flat photo's colours to those of the same
trousers worn. Lightness goes by rank: as much of the legs' cloth is darker than each tone before and after. The hue goes along with lightness, since a
fade has another hue than the dye: it is for cloth of one dye, not for prints. What is no denim (brass thread, leather, lining) only gets its lightness.
All this is of the cloth without its grain, which stays as it was photographed. trouser_texture.py asks for it when the product has photos of the same
colour worn on a plain ground."""
import numpy as np
from scipy import ndimage
from skimage import color

LEGS = .30, .88      # of the way from the waist to the hem: below a shirt and hands, above the shoes and the folds over them
GROUND = 20      # columns at each side of the picture; those on the left are the plain ground
OFF_GROUND = 16      # Lab: further from the ground's colour than this is cloth
SHADED = 25      # Lab: the two sides this far apart, and a leg stands at one, or the ground is lit too unevenly to tell from cloth
EDGE = 5      # pixels of the cloth's edge left out: ground shines through there
GRAIN = .015      # of the trousers' height: threads, slubs and mottled dye are finer, fades are not
SEEN = .5      # of the legs' cloth in the flat photo: less in the worn one, for its size, and part of it was taken for the ground
RANKS = np.linspace(1, 99, 40)      # per cent
STEEP = 2.5      # tones at most so many times as far apart as before: a lamp's shading on even cloth is no fade
DENIM = 6, 12      # Lab: a hue this near to the cloth's of the same lightness goes along whole, and not at all from the second on


def cloth(lab, flat=False):
    """which points are not the ground. flat: laid flat, where the ground is never shut in by cloth and what looks like it there is a pale fade"""
    ground = np.median(lab[:, :GROUND].reshape(-1, 3), 0)
    if np.linalg.norm(np.median(lab[:, -GROUND:].reshape(-1, 3), 0) - ground) > SHADED:
        raise ValueError("the picture's two edges are not the same plain ground")
    mask = np.linalg.norm(lab - ground, axis=2) > OFF_GROUND
    return ndimage.binary_fill_holes(mask) if flat else mask


def smooth(lab, mask, tall):
    """the cloth without its grain; the ground as it is"""
    blur = lambda a: ndimage.gaussian_filter(a, GRAIN * tall)
    weight = np.maximum(blur(mask.astype(float)), 1e-9)
    return np.where(mask[..., None], np.stack([blur(lab[..., k] * mask) / weight for k in range(3)], -1), lab)


def legs(picture, top, bottom, flat=False):
    """(the colours of the two legs' cloth without its grain, how much of the picture they are for the trousers' height). top, bottom: rows of the waist
    and the hem; flat as in cloth()"""
    lab = color.rgb2lab(picture)
    mask = cloth(lab, flat)
    inner = ndimage.binary_erosion(mask, iterations=EDGE)
    rows = [round(top + s * (bottom - top)) for s in LEGS]
    inner[:rows[0]] = inner[rows[1]:] = False
    pieces, count = ndimage.label(inner)
    if not count:
        raise ValueError("no trousers between the rows given")
    size = np.bincount(pieces.ravel())[1:]
    points = smooth(lab, mask, bottom - top)[np.isin(pieces, 1 + np.argsort(size)[-2:])]
    return points, len(points) / (bottom - top) ** 2


def scale(points):
    """(lightness at each rank, the middle hue of the cloth that light)"""
    light = np.percentile(points[:, 0], RANKS)
    reach = 1.5 * np.gradient(light).clip(.5)
    return light, np.array([np.median(points[np.abs(points[:, 0] - at) < d][:, 1:], 0) for at, d in zip(light, reach)])


def gentle(before, after):
    """the tones after, no further apart than STEEP allows; the middle one stays"""
    way = np.r_[0, np.cumsum(np.minimum(np.diff(after), STEEP * np.diff(before)))]
    middle = len(way) // 2
    return after[middle] + way - way[middle]


def hue(light, tones):
    return np.stack([np.interp(light, tones[0], tones[1][:, k]) for k in (0, 1)], -1)


def carried(lab, mask, tall, flat, worn):
    """lab with its cloth, where mask is, in the worn photos' tones. tall: the trousers' height in it; flat, worn: scale() of the
    same stretch of cloth in both"""
    before, tones = smooth(lab, mask, tall)[..., 0], gentle(flat[0], worn[0])
    low, high = flat[0][0], flat[0][-1]
    after = np.interp(before, flat[0], tones)      # beyond the cloth's own range it runs on to black, and as far above
    after = np.where(before < low, before * tones[0] / max(low, 1e-6), np.where(before > high, before + tones[-1] - high, after))
    foreign = np.linalg.norm(lab[..., 1:] - hue(lab[..., 0], flat), axis=-1)
    share = 1 - np.clip((foreign - DENIM[0]) / (DENIM[1] - DENIM[0]), 0, 1)[..., None]
    move = np.concatenate([(after - before)[..., None], share * (hue(after, worn) - hue(before, flat))], -1)
    pale = np.clip((100 - lab[..., :1]) / (100 - high), 0, 1)      # lighter than the cloth: ground in its shade, or metal, which goes along less
    return lab + move * pale * mask[..., None]


def toned(flats, shots):
    """the flat photos in the tones of the photos worn. flats: {side: (photo, rows of the waist and the hem)}; shots: the same of someone in them, for
    one side or both: a front has other fades than a back, so each is held against its own"""
    pairs = [(legs(flats[side][0], *flats[side][1][:2], flat=True), legs(im, *rows)) for side, (im, rows) in shots.items()]
    for (_, all_), (_, seen) in pairs:
        if seen < SEEN * all_:
            raise ValueError("part of the trousers worn has the ground's colour, or is hidden")
    flat, worn = (scale(np.concatenate([p[k][0] for p in pairs])) for k in (0, 1))
    out = {}
    for side, (im, rows) in flats.items():
        lab = color.rgb2lab(im)
        out[side] = (color.lab2rgb(carried(lab, cloth(lab, flat=True), rows[1] - rows[0], flat, worn)) * 255).round().astype(np.uint8)
    return out
