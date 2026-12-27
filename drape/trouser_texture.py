"""The shop's flat photos of a pair of trousers, laid on its panels: each point of the cloth gets its place in the picture. The panel's row is laid on the
photo's row of the same leg, from the middle line to the side seam.
  python drape/trouser_texture.py <job.npz> <pattern as drawn.json> <photos.json>      -> <job>_tex.png, <job>_uv.npz
photos.json: {"front": file, "back": file, "front_dip": pixels}, the files beside it. front_dip: how far the front band hangs down in the middle of the
photo, where the lining of the back shows above it. It may have "worn": {"front": {"file": name, "top": share, "bottom": share}, "back": ...}, one
or both: photos of someone in the same trousers, of cloth of one dye, on a plain ground, whose colours are taken. The waist and the hem are
there, as shares of the photo's height from its top.
A check is not laid row by row but along the grain (check_cloth.py, check_laid.py). The back may then be the front's own file: only the front was
photographed, and what is sewn on it is not on the back. "back_ahead": {"l": cm, "r": cm}: how much nearer the side seam the back's stripes lie.
As drawn: the photo is of the whole panel, before anything was taken in at the waist."""
import json
import os
import sys

import numpy as np
from PIL import Image

import check_cloth
import check_laid
import seam_tone
import trouser_edges
import trouser_photo
import worn_tone
from prep_panels_lib import panel_outline

WAIST = 3      # pixels: not nearer to the waist's edge in the photo; to the hem's trouser_photo.uneven
SEAM = 3      # nor to an edge at the side; twice that on the inside of a leg
OVER_CROTCH = 12      # rows
CORNER = 12      # rows from the waist down in which the photo's side is rounded: only what lies on the rounding gives way to it, not a belt loop beside it
DIP = 30, .28      # cm from the waist down in which the dip fades; the share of the width, from the side seam, that has none

LOWEST = .25      # of the trousers' height in the photo: no band hangs down further
SAME = 1      # cm: below the crotch the pattern of the photo and the cloth are the same panel
STEP = 5      # cm: compared at least that far apart on the way down, each time by the cloth's outermost points


def outline(panel):
    """the panel's edges as short lines: (where each begins, where it ends), cm"""
    lines = [np.asarray(e) for e in panel_outline(panel)]
    return np.concatenate([e[:-1] for e in lines]), np.concatenate([e[1:] for e in lines])


def widths(a, b, y):
    """the panel's outermost x on both sides at each height"""
    low, high = np.empty(len(y)), np.empty(len(y))
    for j, at in enumerate(np.clip(y, a[:, 1].min() + .02, a[:, 1].max() - .02)):
        m = (a[:, 1] - at) * (b[:, 1] - at) <= 0
        up = b[m, 1] - a[m, 1]
        flat = np.abs(up) < 1e-9
        x = a[m, 0] + np.where(flat, 0, (at - a[m, 1]) / np.where(flat, 1, up)) * (b[m, 0] - a[m, 0])
        low[j], high[j] = x.min(), x.max()
    return low, high


def rim(P, F):
    """the edges of flat triangles that only one of them has: (where each begins, where it ends)"""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    E, times = np.unique(E, axis=0, return_counts=True)
    return P[E[times == 1, 0]], P[E[times == 1, 1]]


def across(a, b, x, y, outward):
    """0 on the middle's side of the cloth, 1 at the side seam, by the cloth that is there: what a dart or a seam took away behind is missing evenly all along,
    as a belt gathers it. With the photo cut away in one place a loop over a dart was bent, and half of the one in the middle was gone (2026-12-27).
    a, b: the cloth's rim"""
    t, top, bottom = np.empty(len(y)), max(a[:, 1].max(), b[:, 1].max()), min(a[:, 1].min(), b[:, 1].min())
    for j, at in enumerate(np.clip(y, bottom + .02, top - .02)):
        m = (a[:, 1] <= at) != (b[:, 1] <= at)
        ends = np.sort(a[m, 0] + (at - a[m, 1]) / (b[m, 1] - a[m, 1]) * (b[m, 0] - a[m, 0])).reshape(-1, 2)
        t[j] = np.clip(x[j] - ends[:, 0], 0, ends[:, 1] - ends[:, 0]).sum() / max(np.ptp(ends, axis=1).sum(), .1)
    return t if outward > 0 else 1 - t


def another(UV, a, b, fork):
    """whether this cloth was not cut from this outline: under the crotch, where nothing is taken in, they end elsewhere. All in cm"""
    x, y = UV[UV[:, 1] <= fork].T
    if not len(y):
        return True
    low, high = widths(a, b, y)
    steps = max(int(np.ptp(y) / STEP), 1)      # equal ones: a thin rest at the top may hold no point of the edge
    at = np.minimum((y - y.min()) / max(np.ptp(y), 1e-9) * steps, steps - 1).astype(int)
    ends = [f(q[at == k]) for k in np.unique(at) for f, q in ((np.min, x - low), (np.max, x - high))]
    return max(np.abs(ends).max(), abs(y.min() - a[:, 1].min())) > SAME


def placed(t, y, photo, image_right, dip):
    """(column, row) in the photo of points at t across, y cm up"""
    top, bottom, crotch, sides = photo
    tall = np.ptp(y)
    row = np.clip((y.max() - y) / tall, 0, 1) * (bottom - top - WAIST - trouser_photo.uneven(bottom - top)) + WAIST
    r = row.round().astype(int)
    inner, outer = (trouser_photo.INNER_RIGHT, trouser_photo.RIGHT) if image_right else (trouser_photo.INNER_LEFT, trouser_photo.LEFT)
    middle, side, square = sides[r, inner], sides[r, outer], sides[np.maximum(r, CORNER), outer]
    way = np.sign(side - middle)
    column = (middle + 3 * SEAM * way * (r > crotch - top - OVER_CROTCH)) * (1 - t) + (square - SEAM * way) * t
    column = way * np.minimum(way * column, way * side - SEAM)
    row = row + dip * np.clip((1 - t) / (1 - DIP[1]), 0, 1) * np.clip(1 - (y.max() - y) / DIP[0], 0, 1)
    return column, row + top


def laid(job, names, pattern, photos, dip):
    """photos: (front, back), each (picture, what trouser_photo.rows says) -> (the atlas, each point's place in it from 0 to 1)"""
    top, bottom = photos[0][1][:2]
    if not 0 <= dip <= LOWEST * (bottom - top):
        raise ValueError(f"front_dip {dip}: it is from 0 to {LOWEST} of the trousers' {bottom - top} pixels")
    wide = [im.shape[1] for im, _ in photos]
    atlas = np.zeros((max(im.shape[0] for im, _ in photos), sum(wide), 3), np.uint8)
    for (im, _), at in zip(photos, (0, wide[0])):
        atlas[:im.shape[0], at:at + im.shape[1]] = im
    UV, uv = job["UV"] * 100, np.zeros((len(job["UV"]), 2))
    for k, n in enumerate(names):
        q = np.nonzero(job["pid"] == k)[0]
        back, left = "_b_" in n, n.endswith("_l")
        x, y = UV[q].T
        right = job["V"][q[x.argmax()], 0] > job["V"][q[x.argmin()], 0]      # the panel's x runs to the wearer's left, which is where V's x grows
        outward = 1 if right == left else -1
        if any("curvature" in pattern["panels"][n]["edges"][i] for i in trouser_edges.waist(pattern, n) + trouser_edges.hem(pattern, n)):
            raise ValueError(f"{n}: its waist or its hem is curved: across() takes them straight")
        a, b = outline(pattern["panels"][n])
        low, from_ = job["low"][q] * 100, trouser_edges.fork(pattern, n)
        if another(UV[q], a, b, from_):
            raise ValueError(f"the pattern of the photo is not this cloth's: {n}")
        y = y + low * np.clip((y - from_) / (y.max() - low - from_), 0, 1)      # a waist cut slanting lies level in the photo
        whole = np.c_[UV[:, 0], np.zeros(len(UV))]
        whole[q, 1] = y
        t = across(*rim(whole, job["F"][(job["pid"][job["F"]] == k).all(1)]), x, y, outward)
        column, row = placed(t, y, photos[back][1], left != back, 0 if back else dip)
        uv[q] = np.c_[(column + wide[0] * back) / sum(wide), row / len(atlas)]
    return atlas, uv


def opened(path):
    with Image.open(path) as im:
        im = im.convert("RGBA")      # a cut-out lies on white: what is under its clear parts is any colour, mostly black
        return np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB"))


def in_their_tones(photos, worn, folder):
    """photos (front, back) as laid() takes them, in the colours of those worn, the two meeting at the side seams"""
    shots = {}
    for side, w in worn.items():
        if not 0 <= w["top"] < w["bottom"] <= 1:
            raise ValueError(f"worn {side}: top and bottom are shares of the photo's height")
        im = opened(os.path.join(folder, w["file"]))
        shots[side] = im, (w["top"] * len(im), w["bottom"] * len(im))
    flats = dict(zip(("front", "back"), photos, strict=True))
    new = worn_tone.toned(flats, shots)
    return seam_tone.met([(new[side], rows) for side, (_, rows) in flats.items()])


def drawn(job, names, pattern, photos, about):
    """(picture, places, {what stands out of it: check_laid.laid()}) of the panels: laid row by row from the photos, or
    along the grain if the cloth has a check"""
    im, rows = photos[0]
    check = check_cloth.read(im, rows, (rows[1] - rows[0]) / np.ptp(job["UV"][:, 1] * 100))
    if check is None:
        return *laid(job, names, pattern, photos, about.get("front_dip", 0)), {}
    print("a check of", " x ".join(f"{n / check_cloth.FINE:.1f}" for n in check.shape[:2]), "cm (down, across)")
    atlas, uv = laid(job, names, pattern, [(check_laid.on_cloth(a), of) for a, of in photos], about.get("front_dip", 0))
    return check_laid.laid(job, names, pattern, photos, check, atlas, uv, about)


def main(job, pattern, about):
    stem, folder = job[:-4], os.path.dirname(about)
    with open(pattern, encoding="utf-8") as f, open(about, encoding="utf-8") as g:
        pattern, about = json.load(f), json.load(g)
    photos = []
    for side in ("front", "back"):
        im = opened(os.path.join(folder, about[side]))
        photos.append((im, trouser_photo.rows(im)))
    if about.get("worn"):
        photos = in_their_tones(photos, about["worn"], folder)
    with np.load(job) as J, np.load(stem + "_mesh.npz") as m:
        atlas, uv, on_top = drawn(J, [str(n) for n in m["names"]], pattern, photos, about)
    Image.fromarray(atlas).save(stem + "_tex.png")
    np.savez(stem + "_uv.npz", uv=uv, **on_top)
    print("picture", atlas.shape[:2], "places", uv.min(0).round(3), uv.max(0).round(3))


if __name__ == "__main__":
    main(*sys.argv[1:])
