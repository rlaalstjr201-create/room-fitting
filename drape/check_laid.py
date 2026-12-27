"""A check (check_cloth.py) laid bare along the grain of each panel, where the leg of the photo shows it, and where that photo, laid on the same panels by
trouser_texture.py, shows something sewn on top."""
import bisect

import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import LinearNDInterpolator

import check_cloth
import trouser_edges
import trims
import trouser_photo
from check_cloth import FINE

TALL, WIDE = (3, 50), (1.5, 18)      # cm above the hem, cm in from the side seam: where the photo's leg is looked at
ROOM = 1      # cm round each panel in the picture
DARK = range(18, 92, 2)      # of 255: the highest of these under which nothing is found on the bare legs is as dark as the check gets
DARKER = .7      # of that: a cord or a binding is darker, however bright the photo (LOG.md, 2026-12-27: the same from x.5 to x1.3)
SEEN = .15      # a leg that agrees less with the check than this does not show where it begins
GREY = 4      # of 255: red by no more than this above the blue is black, not a dark red stripe
LONG = 1.5      # cm, and cm2: a smaller dark place is where two dark stripes cross


def seam_x(UV, tri, outward, y):
    """the panel's outermost x on its side seam's side at each height"""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    a, b = UV[e[:, 0]], UV[e[:, 1]]
    out = np.empty(len(y))
    for k, at in enumerate(np.clip(y, UV[tri, 1].min() + .02, UV[tri, 1].max() - .02)):
        m = (a[:, 1] <= at) != (b[:, 1] <= at)
        out[k] = (outward * (a[m, 0] + (at - a[m, 1]) / (b[m, 1] - a[m, 1]) * (b[m, 0] - a[m, 0]))).max() * outward
    return out


def shows(im, rows, per, one, side, seam):
    """(row, column) of the repeat that lies at the hem's corner of the side seam, and how well the leg agrees with it (-1 to 1). seam(heights): cm from that
    corner, outwards from the leg, to the panel's side seam at those heights"""
    way = 1 if side == trouser_photo.LEFT else -1
    a = check_cloth.leg(im, rows, per, WIDE, TALL, side)[::3, ::3]
    up, over = np.arange(*TALL, 3 / FINE)[:len(a), None], np.arange(*WIDE, 3 / FINE)[None, :a.shape[1]]
    d = over - seam(up[:, 0])[:, None]
    flat = lambda x, cm: x - nd.uniform_filter(x, (int(cm), int(cm), 0), mode="reflect")
    a, n = flat(a, 10 * FINE / 3), one.shape[:2]
    big = flat(np.tile(one.astype(float), (3, 3, 1)), 10 * FINE)[n[0]:2 * n[0], n[1]:2 * n[1]]
    r, c = np.round(-up * FINE).astype(int), np.round(way * d * FINE).astype(int)
    lying = np.zeros(one.shape)      # the leg's cloth, all its repeats on one another: against every step of the repeat at once
    np.add.at(lying, (r % n[0], c % n[1]), a)
    agree = np.fft.irfft2((np.fft.rfft2(lying, axes=(0, 1)).conj() * np.fft.rfft2(big, axes=(0, 1))).sum(2), n) / a.size
    row, column = np.unravel_index(agree.argmax(), n)
    return row, column, agree.max() / np.sqrt((a ** 2).mean() * (big ** 2).mean())


def filled(a, on):
    """a picture whose places off `on` take the colour of the nearest that is on"""
    i = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
    return a[i[0], i[1]]


def on_cloth(im):
    """the photo without its ground: the waist bows in it, and a straight panel's edge reached beyond the cloth, white"""
    return filled(im, nd.binary_erosion(trouser_photo.cloth(trouser_photo.from_ground(im.astype(int))), iterations=2))


def from_photo(UV, atlas, uv, r, c):
    """the photo as it is laid, at (c, r) cm of the panel; beyond it, the nearest of it"""
    at = LinearNDInterpolator(UV, uv * [atlas.shape[1], atlas.shape[0]])(c, r)
    out = np.stack([nd.map_coordinates(atlas[..., k].astype(float), [np.nan_to_num(at[..., 1]), np.nan_to_num(at[..., 0])], order=1) for k in range(3)], 2)
    return filled(out, ~np.isnan(at[..., 0]))


def sewn_on(shown, dark):
    """how much of each place is a cord or a binding: darker than `dark`, not reddish, long and more upright than the stripes across"""
    shown = nd.gaussian_filter(shown, (.08 * FINE, .08 * FINE, 0))      # a speck of noise breaks no stripe
    on = nd.binary_opening((shown.max(2) < dark) & (shown[..., 0] < shown[..., 2] + GREY), np.ones((int(LONG * FINE), int(.15 * FINE))))
    lab, n = nd.label(nd.binary_closing(on, iterations=3))
    on = np.isin(lab, 1 + np.nonzero(nd.sum(on, lab, range(1, n + 1)) > LONG * FINE ** 2)[0])
    return nd.gaussian_filter(on.astype(float), .8)


def darkness(photo, tall):
    """how dark a thing sewn on the cloth of this photo must be, 0: the check is as dark. tall: cm from its waist to its hem"""
    im, rows = photo
    per = (rows[1] - rows[0]) / tall
    to = (rows[1] - rows[2]) / per - 2      # cm from the hem, under the crotch: nothing is sewn on there
    wide = np.diff(rows[3][-int(to * per):][:, :2], axis=1).min() / per
    legs = [check_cloth.leg(im, rows, per, (check_cloth.IN, wide - check_cloth.IN), (2, to), side) for side in (trouser_photo.LEFT, trouser_photo.RIGHT)]
    n = bisect.bisect_left(DARK, True, key=lambda d: any(sewn_on(bare[::-1], d).any() for bare in legs))      # the lighter, the more is found
    least = DARK[n - 1] if n else 0
    dark = DARKER * least
    if not dark:
        print("the check is as dark as a cord: what is sewn on it is not kept")
    return dark


def patch(p, UV, tri, outward, waist):
    """a pocket of about["pockets"] on its panel: its two sides, x, cm; its top and its bottom, cm under the waist; how round its corners are"""
    near = seam_x(UV, tri, outward, [waist - (p["top"] + p["low"]) / 2])[0] - outward * p["from_side"]
    return *sorted((near, near - outward * p["wide"])), p["top"], p["low"], p["round"]


def in_a_row(tapes):
    """tapes: (panel, one of trims.things()) of each -> the same as plain arrays, for a file"""
    return dict(tape_panel=[k for k, _ in tapes], tape_half=[t["half"] for _, t in tapes],
                tape_colour=np.array([t["colour"] for _, t in tapes]), tape_of=np.repeat(np.arange(len(tapes)), [len(t["path"]) for _, t in tapes]),
                tape_path=np.concatenate([t["path"] for _, t in tapes] or [np.zeros((0, 2))]))


def laid(job, names, pattern, photos, one, atlas, uv, about):
    """photos: front and back, (picture, trouser_photo.rows); one: their check; atlas, uv: the photos as trouser_texture.laid has them -> (atlas,
    uv, what trouser_trim.py needs to put on top) of the bare check. The back may be the front's own photo: then its stripes are the front's, "back_ahead"
    nearer the side seam, and nothing the photo shows is sewn on it. about["pockets"]: patch pockets read off another photo,
    cm from the side seam and under the waist; about["nap"]: gathers.nap()'s"""
    UV, pid, F, alone = job["UV"] * 100, job["pid"], job["F"], about["back"] == about["front"]
    dark = darkness(photos[0], np.ptp(UV[:, 1]))
    band, strips, out, from_, layout, tapes, pockets = pattern.get("elastic", {}).get("deep_cm", 0), [], np.zeros((len(UV), 2)), 0, [], [], []
    for k, n in enumerate(names):
        q, tri, left, back = np.nonzero(pid == k)[0], F[(pid[F] == k).all(1)], n.endswith("_l"), "_b_" in n
        right = job["V"][q[UV[q, 0].argmax()], 0] > job["V"][q[UV[q, 0].argmin()], 0]
        outward = 1 if right == left else -1
        low, high = UV[q].min(0), UV[q].max(0)
        corner = seam_x(UV, tri, outward, low[1:])[0]
        im, rows = photos[back]
        per = (rows[1] - rows[0]) / np.ptp(UV[:, 1])
        side = trouser_photo.RIGHT if left != (back and not alone) else trouser_photo.LEFT      # the back's photo has the wearer's left on its left
        r0, c0, alike = shows(im, rows, per, one, side, lambda up: outward * (seam_x(UV, tri, outward, low[1] + up) - corner))
        if alike < SEEN:
            raise ValueError(f"{n}: the photo's leg does not show where its check begins (agrees by {alike:.2f})")
        wide, tall = np.ceil((high - low + 2 * ROOM) * FINE).astype(int)
        y, x = np.mgrid[0:tall, 0:wide] / FINE
        y, x = high[1] + ROOM - y, low[0] - ROOM + x
        way = 1 if side == trouser_photo.LEFT else -1
        ahead = about.get("back_ahead", {}).get(n[-1], 0) if back and alone else 0      # cm: so much nearer the side seam than the front's
        r = np.round(r0 - (y - low[1]) * FINE).astype(int) % one.shape[0]
        c = np.round(c0 + way * (outward * (corner - x) + ahead) * FINE).astype(int) % one.shape[1]
        cloth, shown = one[r, c], from_photo(UV[q], atlas, uv[q], y, x)
        layout.append((from_, x[0, 0], y[0, 0], corner))
        pockets += [(k, *patch(p, UV, tri, outward, high[1])) for p in about.get("pockets", []) if p["panel"] == n]
        if not (back and alone):
            tapes += [(k, t) for t in trims.things(sewn_on(shown, dark) > .5, shown, FINE, (x[0, 0], y[0, 0]), UV[q], outward)]
        strips.append(cloth)
        out[q] = np.c_[UV[q, 0] - low[0] + ROOM, high[1] + ROOM - UV[q, 1]] * FINE + [from_, 0]
        from_ += wide
    tall = max(len(s) for s in strips)
    whole = np.concatenate([np.pad(s, ((0, tall - len(s)), (0, 0), (0, 0)), mode="edge") for s in strips], 1)
    on_top = dict(layout=np.array(layout, float), band=band, pocket=np.array(pockets, float).reshape(-1, 6),
                  cord="hem_cord" in pattern, nap=np.array(about.get("nap", []), float).reshape(-1, 3), **in_a_row(tapes))
    return whole.clip(0, 255).astype(np.uint8), out / [whole.shape[1], whole.shape[0]], on_top
