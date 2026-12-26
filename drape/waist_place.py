"""How high a pair of trousers is worn on the body that wears it (the user's rule, 2026-12-26: never copied from the model in the shop's photo).
Pulled up, it goes no higher than its crotch seam reaches, front and back together, tight through the legs. On the way it stops at the first
place that is no rounder than the band and has a wider one under it, which holds it up: over the hip, or in the dip between the hip and a belly. Where the
body is nowhere so small, it is worn at the narrowest such place, or under the belly if that is narrower: a body that only widens from the hip to the
belly has nothing that holds a band, and its wearer belts it there. An elastic must grip up to its upper edge; a band that does not stretch stops with
whichever of its edges meets the body first, as waist_fit.py makes it.
  python drape/waist_place.py <pattern as sold.json> <body run> <out.json>      the pattern taken in to fit there (waist_fit.py)"""
import json
import sys

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

import trouser_edges
import waist_fit

STEP = .5      # cm
UNDER = 12      # cm over the crotch: under a belly. Chosen, not measured: as low as trousers are worn, so the least round
HELD = 1      # cm: a place under it must be that much rounder to hold a band up; less is how uneven a scan is


def middle(body, crotch):
    """the body along the plane between the two legs, as pieces of line (across it, up)"""
    legs = sorted(waist_fit.outlines(body, crotch - STEP), key=lambda a: np.ptp(a[:, :, 0]))[-2:]
    left, right = sorted(legs, key=lambda a: a[:, :, 0].mean())
    x = (left[:, :, 0].max() + right[:, :, 0].min()) / 2
    return trimesh.intersections.mesh_plane(body, [1, 0, 0], [x + 1e-3, 0, 0])[:, :, 1:]


def through(lines, crotch, top):
    """cm: the shortest way from the front of the band's upper edge, down between the legs and up to its back"""
    ends = []
    for z in (crotch, top):
        a, b = lines[(lines[:, :, 1].min(1) < z) & (lines[:, :, 1].max(1) >= z)].transpose(1, 0, 2)
        y = a[:, 0] + (z - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
        ends.append(np.c_[y, np.full(len(y), z)])
    P = lines.reshape(-1, 2)
    P = np.concatenate([P[(P[:, 1] > crotch) & (P[:, 1] < top)], *ends])
    return ConvexHull(P).area - np.ptp(ends[1][:, 0])


def waistband(pattern):
    """(cm round, an elastic one unstretched; how many cm of it, from the upper edge down, meet the body as one)"""
    gum = pattern.get("elastic")
    if gum and "above_cm" in gum:
        raise SystemExit("above_cm: how high trousers are worn comes from the wearer's body, not from the pattern or the shop's photo")
    return (gum["round_cm"], 0) if gum else (waist_fit.garment(pattern), waist_fit.BAND)


def place(body, band, deep, rise):
    """(cm above the ground: the band's upper edge; how round the body is there). body: waist_fit.trunk's; band, deep: waistband's; rise: the crotch seam, cm"""
    crotch = waist_fit.crotch(body)
    tops = crotch + np.arange(waist_fit.WORN[0], waist_fit.WORN[1] + STEP / 2, STEP)
    lines = middle(body, crotch)
    tops = tops[[through(lines, crotch, z) <= rise for z in tops]]
    if not len(tops) or tops[-1] < crotch + UNDER:
        raise SystemExit(f"waist_place: a crotch seam of {rise:.0f} cm does not reach {UNDER} cm over this body's crotch")
    lower = round(deep / STEP)
    tape = [waist_fit.tape(body, z) for z in np.r_[tops[0] - STEP * np.arange(lower, 0, -1), tops]]
    girth = np.array([max(tape[i:i + lower + 1]) for i in range(len(tops))])
    held = np.maximum.accumulate(girth) > girth + HELD
    fits = held & (girth <= band)
    held[np.argmax(tops >= crotch + UNDER)] = True      # only for want of a better one
    at = np.argmax(fits) if fits.any() else np.where(held, girth, np.inf).argmin()
    return tops[at], girth[at]


def fit(pattern, body):
    """in place: the trousers taken in to the body where it wears them. -> (cm over the crotch: the band's upper edge; how round the body is there; cm
    taken in, less than 0: too small by that much and nothing changed, None: an elastic holds itself)"""
    band, deep = waistband(pattern)
    z, there = place(body, band, deep, trouser_edges.rise(pattern))
    over = np.clip(z - waist_fit.crotch(body), *waist_fit.WORN)      # place's highest, 40 cm, comes back a hair over it
    return over, there, None if pattern.get("elastic") else waist_fit.fit(pattern, body, over)


def main(src, run, out):
    with open(src, encoding="utf-8") as f:
        pattern = json.load(f)
    with np.load(run + "/fitted.npz") as d:
        body = waist_fit.trunk(d["V"], d["F"], d["lab"])
    over, there, spare = fit(pattern, body)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(pattern, f, indent=1)
    said = "an elastic" if spare is None else f"{spare:.1f} cm taken in" if spare >= 0 else f"{-spare:.1f} cm too small for this body"
    print(f"worn {over + waist_fit.crotch(body):.1f} cm above the ground on bare feet, {over:.1f} over the crotch; the body is {there:.1f} round there; {said}")


if __name__ == "__main__":
    main(*sys.argv[1:])
