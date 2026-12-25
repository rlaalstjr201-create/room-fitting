"""How wide a trouser leg is in the shop's flat photo, in cm, square to the leg: make_pants.py's 밑단단면_실측 and 허벅지단면_실측.
The photo's scale is the chart's length along the side seam, where a shop lays its tape. Taken by the photo's height instead, every width came out too
small: the legs lie spread, so the garment is less high than its seam is long. With the pattern drawn a little inside as well, the check trousers were 0.6 to
1.3 cm of 28 too narrow in each leg, and the user saw it (2026-12-26). Above the fork the legs lie on one another: nothing is read there, the line is drawn on.
python drape/leg_width.py <flat photo> <length in the chart, cm> [crotch above the hem, cm = 70]"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd

GROUND = 40      # of 255: cloth differs from the ground by more
STEP = 0.25      # px along a line across the leg
OUT = 3      # px: that line starts so far outside the seam
RISE = .15      # of the garment's height: no fork lies so near the top; a dip in the waist does
LOW, EVERY = 6, 2      # cm above the hem: the first width read, and how far apart
CORNER = 1      # cm: a width that ends so near the hem's inner corner is left out
CURVED = .04    # of the hem: a leg whose lowest widths point at another hem than the whole line does is not straight
AGREE = .1      # of the hem: how far the two legs, or a width and the line, may be apart
CLEAR = 3      # cm under the fork: the last one


def garment(rgb):
    """the largest thing that is not the ground, without holes"""
    h, w = rgb.shape[:2]
    ground = np.median(rgb[[h // 12, h // 2, h - h // 12]][:, [w // 20, w - w // 20]].reshape(-1, 3), 0)
    cloth = np.abs(rgb - ground).max(2) > GROUND
    whole = nd.binary_opening(cloth, iterations=2)
    lab, n = nd.label(nd.binary_dilation(whole, iterations=2, mask=cloth))      # corners back, but not the cord's end that hangs from a hem
    if not n:
        raise ValueError("no garment on this ground")
    return nd.binary_fill_holes(lab == 1 + np.argmax(nd.sum(lab > 0, lab, range(1, n + 1))))


def side_seam(mask, way):
    """(points x, y down the outer edge from the waist's corner to the hem's, how far each is above the hem along the edge, px). way: 1 the picture's left
    leg, -1 its right"""
    ys, xs = np.nonzero(mask)
    first, last = ys[np.argmin(ys + way * xs)], ys[np.argmax(ys - way * xs)]
    y = np.arange(first, last + 1)
    x = np.array([np.nonzero(mask[r])[0][0 if way == 1 else -1] for r in y], float)
    p = np.c_[nd.gaussian_filter1d(x, 6, mode="nearest"), y]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return p, along[-1] + 1 - along      # a row is a pixel high


def inner_corner(mask, fork, way):
    """the row of a leg's hem corner at the inseam"""
    lab, _ = nd.label(mask[fork + 1:])
    ys, xs = np.nonzero(lab)
    leg = lab == lab[ys[np.argmin(xs * way)], xs[np.argmin(xs * way)]]
    ys, xs = np.nonzero(leg)
    return fork + 1 + ys[np.argmax(ys + way * xs)]


def across(mask, p, i, way):
    """(px of cloth square to the edge at its point i, until the ground; the row where it ends)"""
    j, k = max(i - 25, 0), min(i + 25, len(p) - 1)
    t = (p[k] - p[j]) / np.linalg.norm(p[k] - p[j])
    s = np.arange(-OUT, max(mask.shape), STEP)
    q = p[i] + way * s[:, None] * [t[1], -t[0]]
    on = nd.map_coordinates(mask.astype(float), [q[:, 1], q[:, 0]], order=1) > .5
    start = np.argmax(on)
    n = np.argmin(on[start:])
    return n * STEP, q[start + n, 1]


def fork_row(mask):
    """the row where the legs part: the top of the longest run of rows with two pieces of cloth. One leg may lie lower than the other, so the rows at the
    very bottom can hold a single one again. Hems that touch close the gap, and only a dip in the waist is left: that is no fork"""
    rows = np.nonzero(mask.any(1))[0]
    lab, n = nd.label([r > rows[0] + RISE * len(rows) and (np.diff(np.nonzero(row)[0]) > 3).any() for r, row in enumerate(mask)])
    if not n:
        raise ValueError("the legs lie on one another down to the hem: no width to read")
    return int(np.argmax(lab == 1 + np.argmax(np.bincount(lab)[1:])))


def read(rgb, length, crotch=70):
    """{heights above the hem, width there (the mean of both legs), hem, thigh}, cm: the line through the widths under the fork, at the hem and at the crotch"""
    mask = garment(rgb)
    fork = fork_row(mask)
    legs = []
    for way in (1, -1):
        p, up = side_seam(mask, way)
        per = up[0] / length
        high = up[np.argmin(np.abs(p[:, 1] - fork))] / per - CLEAR
        end = inner_corner(mask, fork, way) - CORNER * per
        found = {}
        for z in np.arange(LOW, high, EVERY):
            w, row = across(mask, p, int(np.argmin(np.abs(up / per - z))), way)
            if row < end:      # lower down a slanting line leaves the leg through its hem
                found[z] = w / per
        legs.append(found)
    h = np.array(sorted(set(legs[0]) & set(legs[1])))
    if len(h) < 4:
        raise ValueError("the legs lie on one another almost to the hem: no width to read")
    one, two = (np.array([leg[z] for z in h]) for leg in legs)
    w = (one + two) / 2
    slope, hem = np.polyfit(h, w, 1)
    if np.abs(one - two).max() > AGREE * hem:
        raise ValueError("the two legs do not agree: the cloth is not told from the ground")
    foot = np.polyfit(h[:5], w[:5], 1)[1]      # the hem as the lowest widths alone have it
    if abs(foot - hem) > CURVED * hem or np.abs(w - hem - slope * h).max() > AGREE * hem:
        raise ValueError("the leg is not straight (barrel, bootcut, a knee), or its edge is ragged: no one line runs from hem to thigh")
    return dict(heights=h, width=w, hem=hem, thigh=hem + slope * crotch)


if __name__ == "__main__":
    found = read(np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float), *map(float, sys.argv[2:]))
    print("cm above the hem:", *found["heights"].astype(int), "| wide:", *found["width"].round(1))
    print(f"밑단단면_실측 {found['hem']:.1f}, 허벅지단면_실측 {found['thigh']:.1f}", end=" ")
    print(f"(drawn on from what is seen up to {found['heights'][-1]:.0f} cm)")
