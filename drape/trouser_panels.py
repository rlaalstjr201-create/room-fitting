"""Trousers: pattern -> flat meshes -> the four panels stood in front of and behind the legs, as prep_tee_box.py does for a top.
Each side's front and back panel turn and shift together, unstretched, until they cover that leg: the side seam then closes outside it and the inseam between
the legs. An elastic waist ("elastic": {round_cm, deep_cm}) and a hem drawn in by a cord ("hem_cord": {drawn, deep_cm}) are cloth that wants to be narrower
than it was cut, as a knitted rib: no fold is made by hand. An elastic waist is worn
"above_cm" over the crotch; without it, where the body is as round as it is.
python drape/trouser_panels.py <pattern.json> <body run> <spacing cm> <out.npz>"""
import json
import sys

import numpy as np
from matplotlib.path import Path
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, Delaunay, cKDTree

import trouser_edges as edges
import waist_fit
from prep_panels_lib import clear_of, inside_triangles, sample_edge

CLEAR = 0.03      # m between the panels and the body
APART = 0.0035      # m: how far each leg's panels stay from the middle
ROOM = 0.02      # m wanted beside the leg
ARMS = (1, 2, 3)      # the body's labels that are not trunk or legs
START = [(s, a) for s in (0, .04) for a in (0, .08, -.04, -.08)]      # m out, rad: where the search begins


def points_along(pat, sp):
    """how many points each edge gets; edges sewn together get as many as each other"""
    count = {}
    for n, p in pat["panels"].items():
        V = np.array(p["vertices"], float)
        for i, e in enumerate(p["edges"]):
            long = np.linalg.norm(np.diff(sample_edge(V, e, 50), axis=0), axis=1).sum()
            count[n, i] = max(2, int(np.ceil(long / sp)) + 1)
    for s in pat["stitches"]:
        both = [(x["panel"], x["edge"]) for x in s]
        most = max(count[x] for x in both)
        for x in both:
            count[x] = most
    return count


def mesh(p, count, sp):
    """one panel's points (cm), triangles, and {edge: (its first point, how many)} along the outline"""
    V, rim, where = np.array(p["vertices"], float), [], {}
    ends = [e["endpoints"] for e in p["edges"]]
    if any(a[1] != b[0] for a, b in zip(ends, ends[1:] + ends[:1])):
        raise ValueError("the panel's edges do not follow one another round it")
    for i, e in enumerate(p["edges"]):
        s = sample_edge(V, e, count[i])
        where[i] = len(rim), len(s)
        rim += list(s[:-1])
    rim = np.array(rim)
    lo, hi, poly = rim.min(0), rim.max(0), Path(rim)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], sp), np.arange(lo[1], hi[1], sp * .866))
    gx = gx + (np.arange(len(gx))[:, None] % 2) * sp / 2
    G = np.c_[gx.ravel(), gy.ravel()]
    X = np.r_[rim, clear_of(G[poly.contains_points(G)], rim, sp)]
    T = inside_triangles(X, Delaunay(X).simplices, poly)
    return X, T, where, len(rim)


def meshes(pat, sp):
    """all panels: points (m), triangles, whose each point is, {(panel, edge): its points in order}"""
    count, UV, F, pid, at, n0 = points_along(pat, sp), [], [], [], {}, 0
    for k, (n, p) in enumerate(pat["panels"].items()):
        X, T, where, rim = mesh(p, [count[n, i] for i in range(len(p["edges"]))], sp)
        for i, (a, c) in where.items():
            at[n, i] = n0 + (a + np.arange(c)) % rim
        UV.append(X / 100)
        F.append(T + n0)
        pid += [k] * len(X)
        n0 += len(X)
    return np.concatenate(UV), np.concatenate(F), np.array(pid), at


def seams(pat, at, V):
    """pairs of points; of each seam the end that lies nearer in the panels' own places V meets the nearer"""
    out = []
    for s in pat["stitches"]:
        a, b = (at[x["panel"], x["edge"]] for x in s)
        A, B = V[a], V[b]
        if np.linalg.norm(A - B, axis=1).sum() > np.linalg.norm(A - B[::-1], axis=1).sum():
            b = b[::-1]
        out += [(i, j) for i, j in zip(a, b) if i != j]
    return np.unique(np.array(out), axis=0)


def gathered(UV, pid, cut, elastic=None, cord=None):
    """how much narrower each point's cloth wants to be than it was cut, 0 to 1: the elastic band `cut` metres round, and the hem on its cord"""
    out, whose = np.zeros(len(UV)), range(pid.max() + 1)
    if cord:
        low = np.array([UV[pid == k, 1].min() for k in whose])[pid]
        out[UV[:, 1] < low + cord["deep_cm"] / 100 + 1e-6] = 1 - cord["drawn"]
    if elastic:
        top = np.array([UV[pid == k, 1].max() for k in whose])[pid]
        out[UV[:, 1] > top - elastic["deep_cm"] / 100 - 1e-6] = 1 - elastic["round_cm"] / 100 / cut
    return out


def waist_height(leg, tall, band):
    """(m above the ground: the lowest place over the hip where the body is no rounder than the band, or its narrowest; the body's girth at a height)"""
    def girth(z):
        return ConvexHull(leg[np.abs(leg[:, 2] - z) < .008][:, :2]).area
    zs = np.arange(.52, .68, .005) * tall
    g = np.array([girth(z) for z in zs])
    fits = zs[(zs > zs[g.argmax()]) & (g <= band)]
    return fits.min() if len(fits) else zs[g.argmin()], girth


def worn_at(trunk, above, cut):
    """(m above the ground where an elastic waist is worn, `above` cm over the crotch, read off the shop's worn photo as waist_fit.py's height; the body's
    girth there). The elastic stretches, but no further than the cloth it is sewn to, `cut` metres round"""
    waist = waist_fit.worn(trunk, above)
    there = waist_fit.around(trunk, waist)
    if there > cut * 100:
        print(f"the waist is cut {there - cut * 100:.1f} cm too small to be worn there")
    return waist / 100, there / 100


def leg_sides(q, sg, zz):
    """how far in and out this leg reaches at each height, as seen from the front"""
    out = []
    for z in zz:
        far = np.abs(q[:, 2] - z)
        near = sg * q[np.argsort(far)[:max(12, int((far < .015).sum()))], 0]
        out.append((near.min(), near.max()))
    return np.array(out)


def turned(P, x, sg, top):
    """panels' points turned by x[1] about `top` and moved out by x[0]"""
    a = sg * x[1]
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (P - top) @ R.T + top + [sg * x[0], 0]


def over_leg(P, rims, q, sg, crotch):
    """the two panels of one leg, points P (across, up), moved and turned together to cover the leg q. rims: (inseam's points, side seam's) of each panel"""
    zz = np.arange(.12, crotch - .04, .03)
    ext, top = leg_sides(q, sg, zz), np.array([0.0, P[:, 1].max()])

    def room(W):
        c = []
        for a, b in rims:
            A, C = (W[i][W[i][:, 1].argsort()] for i in (a, b))
            c += [ext[:, 0] - sg * np.interp(zz, A[:, 1], A[:, 0]), sg * np.interp(zz, C[:, 1], C[:, 0]) - ext[:, 1]]
        return np.concatenate(c)

    def cost(x):
        W = turned(P, x, sg, top)
        over = np.clip(APART - sg * W[:, 0], 0, None).max()
        return (np.clip(ROOM - room(W), 0, None) ** 2).sum() * 1e4 + over * 1e4 + 20 * x[0] ** 2 + .5 * x[1] ** 2
    x = min((minimize(cost, s, method="Nelder-Mead") for s in START), key=lambda r: r.fun).x
    W = turned(P, x, sg, top)
    W[:, 0] += sg * max(0, -(sg * W[:, 0]).min())      # never over the middle, where the other leg's panels are
    return W, f"moved out {x[0] * 100:.1f} cm, turned {np.degrees(x[1]):.1f} deg; least room beside the leg {room(W).min() * 100:.1f} cm"


def stood(pat, UV, pid, at, leg, waist):
    """the panels' points in the room: each leg's two over that leg, the fronts CLEAR before the body and the backs CLEAR behind it"""
    names = list(pat["panels"])
    P = UV + np.array([pat["panels"][n]["translation"][:2] for n in names])[pid] / 100
    P[:, 1] += waist + .01 - P[np.isin(pid, [k for k, n in enumerate(names) if "_f_" in n]), 1].max()
    inseam = {n: edges.legs(pat, n) for n in names}
    crotch = P[at["pant_f_l", inseam["pant_f_l"][0][0]], 1].max()
    V, pos = np.zeros((len(UV), 3)), np.full(len(UV), -1)
    for side, sg in (("l", 1), ("r", -1)):
        mine = [n for n in names if n.endswith("_" + side)]
        ids = np.nonzero(np.isin(pid, [names.index(n) for n in mine]))[0]
        pos[ids] = np.arange(len(ids))
        rims = [(pos[at[n, inseam[n][0][0]]], pos[np.concatenate([at[n, i] for i in inseam[n][1]])]) for n in mine]
        W, said = over_leg(P[ids], rims, leg[sg * leg[:, 0] > 0], sg, crotch)
        V[ids[:, None], [0, 2]] = W
        print(f"{side}: {said}")
    tree = cKDTree(leg[:, [0, 2]])
    for k, n in enumerate(names):
        m = pid == k
        near = np.unique(np.concatenate(tree.query_ball_point(V[m][:, [0, 2]], .03))).astype(int)
        V[m, 1] = leg[near, 1].min() - CLEAR if "_f_" in n else leg[near, 1].max() + CLEAR
    return V


def build(pat, body, sp):
    """body: {V, F, lab}, standing. Everything the cloth solver and the later steps need, as one dict"""
    B = body["V"] - [0, 0, body["V"][:, 2].min()]
    leg = B[~np.isin(body["lab"], ARMS)]
    UV, F, pid, at = meshes(pat, sp)
    cut = 2 * sum(np.linalg.norm(np.diff(UV[at[n, i]], axis=0), axis=1).sum() for n in ("pant_f_l", "pant_b_l") for i in edges.waist(pat, n))
    gum = pat.get("elastic")
    band = gum["round_cm"] / 100 if gum else cut      # an elastic band stays where the body is as round as it is unstretched
    if gum and "above_cm" in gum:
        waist, there = worn_at(waist_fit.trunk(B, body["F"], body["lab"]), gum["above_cm"], cut)
    else:
        waist, girth = waist_height(leg, np.ptp(B[:, 2]), band)
        there = girth(waist)
    print(f"the band, {band * 100:.0f} cm, sits at {waist * 100:.0f} cm (body there {there * 100:.0f})")
    V = stood(pat, UV, pid, at, leg, waist)
    sew = seams(pat, at, V)
    gap = np.linalg.norm(V[sew[:, 0]] - V[sew[:, 1]], axis=1)
    print(f"{len(UV)} points, {len(sew)} seam pairs, gaps median {np.median(gap) * 100:.0f}, most {gap.max() * 100:.0f} cm")
    return dict(V=V, F=F, UV=UV, pid=pid, names=np.array(list(pat["panels"])), sew=sew, shrink=gathered(UV, pid, cut, gum, pat.get("hem_cord")),
                body=B, BF=body["F"], lab=body["lab"], waist=waist)


if __name__ == "__main__":
    pattern, run, spacing, out = sys.argv[1:5]
    with open(pattern, encoding="utf-8") as f:
        made = build(json.load(f), np.load(run + "/fitted.npz"), float(spacing))
    np.savez_compressed(out, **made)
