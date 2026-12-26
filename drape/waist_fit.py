"""The waist of a pair of trousers made to fit whoever wears it, as a belt or a tailor would (the user's rule, 2026-12-25): how much too large it is
comes from the body, and back_waist.py takes that in behind.
A waistband is a straight strip, and a body narrows upwards from the hip: the band touches with its lower edge first. So it is made as long as the
body is round at its widest within the band's own width. On the jeans that gives 77.0 cm; 77 had been found by hand (LOG.md).
How high it is worn is counted from the body's crotch, so that it holds for any body; for the jeans it is still read off the
shop's worn photo; where trousers of a given waist stop by themselves is waist_place.py's.
Trousers too small for the body are not let out: it says how much is missing, which is what trying them on is for.
  python drape/waist_fit.py <pattern.json> <body run> <cm from the crotch up to the band's top> <out.json>"""
import json
import sys

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

import back_waist

BAND = 3        # cm: a waistband's width
ARMS = 1, 2, 3  # fitted.npz's labels of the head and the arms
STEP = .25      # cm
WORN = 5, 40    # cm above the crotch: where a waistband can be


def trunk(V, F, lab):
    """the body without its arms and head, in cm, standing on 0"""
    keep = ~np.isin(lab, ARMS)
    return trimesh.Trimesh((V - [0, 0, V[:, 2].min()]) * 100, F[keep[F].all(1)], process=False)


def outlines(body, z):
    """the outlines at one height, each as pieces of line. Followed along the skin: thighs that touch are still two"""
    lines, faces = trimesh.intersections.mesh_plane(body, [0, 0, 1], [0, 0, z + 1e-3], return_faces=True)
    beside = body.face_adjacency[np.isin(body.face_adjacency, faces).all(1)]
    return [lines[np.isin(faces, g)] for g in trimesh.graph.connected_components(beside, nodes=faces, min_len=1)]


def tape(body, z):
    """cm: a tape measure round the body at one height; not round fingertips beside it that are labelled as trunk (11 of 282 bodies, 100 cm too much)"""
    widest = max(outlines(body, z), key=lambda a: np.ptp(a[:, :, 0]))
    return float(ConvexHull(widest.reshape(-1, 3)[:, :2]).area)


def joined(body, z):
    """whether the outline at one height is the trunk, not two legs. Not asked of the middle: one leg of a body that leans reaches over it"""
    wide = sorted(np.ptp(a[:, :, 0]) for a in outlines(body, z))
    return len(wide) < 2 or wide[-2] < wide[-1] / 2


def crotch(body):
    """cm: how high the legs part: down from the hip, the last height at which the outline is still one"""
    high = body.vertices[:, 2].max() * .55
    if not joined(body, high):      # its triangles do not share their corners, or it is no standing body
        raise SystemExit("waist_fit: the trunk is not one piece")
    while joined(body, high - STEP):
        high -= STEP
        if high < STEP:
            raise SystemExit("waist_fit: the legs do not part")
    low = high - STEP
    for _ in range(8):      # a millimetre: where the waist is steep, a step up or down is half a cm of waist
        z = (low + high) / 2
        low, high = (low, z) if joined(body, z) else (z, high)
    return high


def around(body, top):
    """cm: how long a band must be whose upper edge is at this height"""
    return max(tape(body, z) for z in np.arange(top - BAND, top + STEP / 2, STEP))


def worn(body, above):
    """cm above the ground: the upper edge of a band worn so far over the crotch"""
    if not WORN[0] <= above <= WORN[1]:
        raise SystemExit(f"waist_fit: a band {above} cm above the crotch? It takes centimetres, {WORN[0]} to {WORN[1]}")
    return crotch(body) + above


def garment(pattern):
    """cm: the waist all round, darts closed"""
    return sum(np.linalg.norm(back_waist.pieces(pattern["panels"][n], side), axis=1).sum()
               for name, (back, front, fside) in back_waist.backs(pattern).items() for n, side in ((name, back), (front, fside)))


def fit(pattern, body, above):
    """in place: the waist as long as the body is round there. -> cm taken in; less than 0 is how much too small it is, and nothing is changed"""
    spare = garment(pattern) - around(body, worn(body, above))
    if spare > 0:
        back_waist.fit(pattern, spare)
    return spare


def main(src, run, above, out):
    pattern, d = json.load(open(src, encoding="utf-8")), np.load(run + "/fitted.npz")
    was = garment(pattern)
    spare = fit(pattern, trunk(d["V"], d["F"], d["lab"]), float(above))
    print(f"waist {was:.1f} cm,", f"{spare:.1f} taken in behind" if spare > 0 else f"{-spare:.1f} too small for this body")
    json.dump(pattern, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
