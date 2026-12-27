"""What stands out of a checked pair of trousers, for its page. check_laid.py lays the bare check; what the photo showed on top of it is made here, on the worn
cloth: the gathers of an elastic waist and the stitched hem as height and shade (gathers.py), cords and bindings as tapes (trims.py)."""
import numpy as np
from scipy import ndimage as nd

import cloth_pieces
import gathers
import trims
from check_cloth import FINE

BLACK = np.array([.08, .1, .14])      # a hem's cord where the photo shows no other thing sewn on


def width_worn(V, UV):
    """worn to cut width of a panel along its upper edge. V: m, UV: cm"""
    e = np.nonzero(UV[:, 1] > UV[:, 1].max() - .15)[0]
    e = e[np.argsort(UV[e, 0])]
    return np.linalg.norm(np.diff(V[e], axis=0), axis=1).sum() * 100 / np.ptp(UV[e, 0])


def relief(J, V, layout, shape, tall, pockets=()):
    """(height, cm, and shade, 0 to 1) over the whole picture. layout: for each panel its first column and the cm (x, y) of its first pixel, and its side
    seam's at the hem; pockets: (panel, *the box of gathers.patch); tall: cm of the
    waist's elastic band, 0 without one"""
    high, shade, r = np.zeros(shape), np.ones(shape), np.random.default_rng(5)
    UV, ends = J["UV"] * 100, [*layout[1:, 0].astype(int), shape[1]]
    for k, (from_, x, y, _) in enumerate(layout):
        q, at = J["pid"] == k, np.s_[:, int(from_):ends[k]]
        down, over = np.mgrid[0:shape[0], 0:ends[k] - int(from_)] / FINE
        low, top = UV[q, 1].min(), UV[q, 1].max()
        high[at], shade[at] = gathers.hem(over, y - down - low, float(J["hem"]) * 100)
        if tall:
            h, s = gathers.band(x + over, top - y + down, tall, min(width_worn(V[q], UV[q]), 1), FINE, r)
            high[at] += h
            shade[at] *= s
        for _, *box in (p for p in pockets if p[0] == k):
            h, s = gathers.patch(x + over, top - y + down, box)
            high[at] += h
            shade[at] *= s
    return high, shade


def loops(J, V, N, corner):
    """the hem's cord comes out at the side seam of each leg. corner: cm, each panel's side seam at its hem"""
    parts, fronts = [], [k for k in range(len(corner)) if not J["back"][J["pid"] == k].any()]
    for k in fronts:
        q = np.nonzero(J["pid"] == k)[0]
        UV = J["UV"][q] * 100
        near = q[np.hypot(UV[:, 0] - corner[k], UV[:, 1] - UV[:, 1].min()).argsort()[:4]]
        leg = V[J["pid"] // 2 == k // 2]
        at = V[near].mean(0)
        round_ = leg[np.abs(leg[:, 2] - at[2]) < .03, :2].mean(0)
        parts += trims.loop(at, np.r_[at[:2] - round_, 0])
    return parts


def tapes(J, V, made, high):
    """(points, triangles, their colour) of all cords and bindings in one piece (each piece more doubles the work of lamp_shade.py),
    or None. high: relief()'s"""
    UV, N, parts = J["UV"] * 100, trims.normals(V, J["F"]), []
    tops = nd.maximum_filter(high, int(gathers.PITCH * FINE)) if len(made["tape_panel"]) else None      # a tape lies on the gathers' tops
    for i, k in enumerate(made["tape_panel"]):
        q = J["pid"] == k
        out = N[q] * np.sign((N[q] * (V[q] - V[J["pid"] // 2 == k // 2].mean(0))).sum())
        from_, x, y, _ = made["layout"][k]
        at = [(y - UV[q, 1]) * FINE, from_ + (UV[q, 0] - x) * FINE]
        top = V[q] + out * nd.map_coordinates(tops, at, order=1)[:, None] / 100
        got = trims.worn(dict(path=made["tape_path"][made["tape_of"] == i], half=made["tape_half"][i]), UV[q], top, out)
        parts += [got] if got else []
    if made["cord"]:
        parts += loops(J, V, N, made["layout"][:, 3])
    if not parts:
        return None
    first = np.cumsum([0, *(len(P) for P, _ in parts)])
    P, F = np.concatenate([P for P, _ in parts]), np.concatenate([F + n for (_, F), n in zip(parts, first)])
    return P, F, made["tape_colour"].mean(0) if len(made["tape_colour"]) else BLACK


def dressed(J, V, made, tex):
    """(picture, its normal map, thickness for the outline, tapes()) of the cloth with what stands out of it"""
    high, shade = relief(J, V, made["layout"], tex.shape[:2], float(made["band"]), made["pocket"])
    shade = shade * gathers.nap(shade.shape, FINE, made["nap"])
    picture = (tex * shade[..., None]).clip(0, 255).astype(np.uint8)
    thick = nd.gaussian_filter(np.maximum(high, 0), .15 * FINE)[::4, ::4].astype(np.float32)
    return picture, cloth_pieces.bumps(nd.gaussian_filter(high, .06 * FINE), FINE), thick, tapes(J, V, made, high)
