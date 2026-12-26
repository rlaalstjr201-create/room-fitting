"""Which edges of each trouser panel are its waist, its side seam and its inseam, read from the pattern's own stitches and shape, never from their numbers
(those of the jeans stood in the code: the next trousers could not be made, 2026-12-26); and which points of the cloth the waistband holds.
Panels are named ..._l or ..._r by the leg they belong to; a pattern is GarmentCode's: panels {vertices, edges} and stitches, in cm."""
import numpy as np

from prep_panels_lib import sample_edge

WAIST_NEAR = 4.0      # cm under the panel's highest point: the waist slants no more than that
LEVEL = 3.0      # it runs that many times further across than up


def corners(pattern, panel, edge):
    q = pattern["panels"][panel]
    return np.array([q["vertices"][i] for i in q["edges"][edge]["endpoints"]], float)


def waist(pattern, panel):
    """edges near the top that run across, and are sewn to nothing"""
    q = pattern["panels"][panel]
    sewn = {(x["panel"], x["edge"]) for s in pattern["stitches"] for x in s}
    top = max(v[1] for v in q["vertices"])
    out = []
    for i in range(len(q["edges"])):
        a, b = corners(pattern, panel, i)
        if (panel, i) not in sewn and min(a[1], b[1]) > top - WAIST_NEAR and abs(a[0] - b[0]) > LEVEL * abs(a[1] - b[1]):
            out.append(i)
    return out


def legs(pattern, panel):
    """(inseam edges, side seam edges). Both are sewn to the other panel of the same leg and the lowest piece of each ends at the hem; the inseam is the
    one on the side of the crotch seam, which is sewn to the other leg"""
    mine, other = [], []
    for s in pattern["stitches"]:
        for x, y in (s, s[::-1]):
            if x["panel"] == panel and y["panel"] != panel:
                (mine if y["panel"][-1] == panel[-1] else other).append(x["edge"])
    hem = min(v[1] for v in pattern["panels"][panel]["vertices"])
    low = [i for i in mine if corners(pattern, panel, i)[:, 1].min() < hem + 1e-6]
    centre = np.mean([corners(pattern, panel, i)[:, 0].mean() for i in other])
    inner = min(low, key=lambda i: abs(corners(pattern, panel, i)[:, 0].mean() - centre))
    return [inner], sorted(i for i in mine if i != inner)


def rise(pattern):
    """cm: the crotch seam from the front of the waist through the legs to its back, along the cloth: of one leg's panels, what is sewn to the other's"""
    long = 0.0
    for x, y in pattern["stitches"]:
        if x["panel"][-1] != y["panel"][-1]:
            q = pattern["panels"][x["panel"]]
            line = sample_edge(np.array(q["vertices"], float), q["edges"][x["edge"]], 50)
            long += np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    return float(long)


def held(pattern, names, UV, pid, deep=.012):
    """(whether the band holds this point of the cloth: within `deep` metres of the waist's own line, level or slanting;
    how much lower the waist is at this point's place across than at its highest). UV: the panels' points in metres, pid: whose each is"""
    out, low = np.zeros(len(UV), bool), np.zeros(len(UV))
    for k, n in enumerate(names):
        W = np.concatenate([corners(pattern, n, i) for i in waist(pattern, n)]) / 100
        W = W[np.lexsort((W[:, 1], W[:, 0]))]
        m = pid == k
        x, y = UV[m].T
        line = np.interp(x, W[:, 0], W[:, 1])
        low[m] = W[:, 1].max() - line
        out[m] = (x > W[0, 0] - .002) & (x < W[-1, 0] + .002) & (y > line - deep)
    return out, low
