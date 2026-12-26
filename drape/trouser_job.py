"""A pair of trousers and the body that is to wear them, made ready for the GPU (gpu/send_trousers.py).
  python drape/trouser_job.py <pattern as sold.json> <body folder> <the same body with straight legs> <hem, cm> <out.npz>
The waist is fitted to the body (waist_place.py). Two meshes of the panels, coarse for sewing and fine for wearing, stand round the straight legs; the
body then takes its own stance, in shoes on the ground. Beside <out>.npz the fine mesh, <out>_mesh.npz, and the fitted pattern, <out>_pattern.json"""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu"))
import shoes_first
import shod_body
import trouser_edges
import waist_fit
import waist_place
from body_cross import crossings
from garment_steps import Cloth
from ground_sheet import CUT, LIFT, poses
from trouser_panels import build

COARSE, FINE = 1.5, .9      # cm between points
APART = .003      # m: nothing may touch at the start
HEM = 10      # cm: no hem is turned up further


def refused(pattern, hem):
    """why no job is made of this, or None. hem: cm"""
    if not 0 < hem <= HEM:
        return f"a hem of {hem} cm: it is more than 0 and {HEM} at the most"
    open_ = trouser_edges.loose(pattern)
    return "a seam is missing, these edges are sewn to nothing: " + ", ".join(f"{n} {i}" for n, i in open_) if open_ else None


def fitted(pattern, body):
    """the waist taken in to where it is worn on this body; m above the ground in shoes"""
    trunk = waist_fit.trunk(body["V"], body["F"], body["lab"])
    over, there, spare = waist_place.fit(pattern, trunk)
    if spare is None:
        said = "an elastic holds itself"
    else:
        said = f"the waist is taken in {spare:.1f} cm" if spare >= 0 else f"TOO SMALL: the waist lacks {-spare:.1f} cm to close there"
    print(f"worn {over:.1f} cm over the crotch, where the body is {there:.1f} cm round; {said}")
    return (over + waist_fit.crotch(trunk)) / 100 + shod_body.SOLE


def panels(pattern, made, up):
    """one mesh as the solvers take it, raised by `up` and its legs moved apart"""
    names = [str(n) for n in made["names"]]
    pid, V = made["pid"], made["V"] + [0, 0, up]
    left = np.array([n.endswith("_l") for n in names])[pid]
    over = max(0, -V[left, 0].min(), V[~left, 0].max())
    V[:, 0] += np.where(left, 1, -1) * (over + APART)
    hold, low = trouser_edges.held(pattern, names, made["UV"], pid)
    return dict(V=V, F=made["F"], UV=made["UV"], sew=made["sew"], pid=pid, sleeve=np.zeros(len(made["F"]), bool), shrink=made["shrink"],
                back=np.array(["_b_" in n for n in names])[pid], held=hold, low=low)


def carried(at, skin, go, k=6, near=1e-4):
    """how far the skin beside each point goes"""
    w, i = cKDTree(skin).query(at, k=k)
    w = 1 / (w + near) ** 2
    return (go[i] * (w / w.sum(1, keepdims=True))[:, :, None]).sum(1)


def straight_legs(P, back, skin):
    """the lifted pose with the legs still straight. back: how far each point of `skin` goes from its stance to the straight leg. The drawn-out ankles
    under the cut go with the cut's edge, and their ends stand still on the ground"""
    lifted, flat = P[0], P[1]
    go = carried(flat, skin, back)
    leg = lifted[:, 2] - flat[:, 2] > LIFT - 1e-6
    edge = np.nonzero(leg & (np.abs(flat[:, 2] - CUT) < 1e-6))[0]
    if edge.size:
        go[~leg] = go[edge][cKDTree(lifted[edge][:, :2]).query(lifted[~leg][:, :2])[1]] * [1, 1, 0]
    share = np.clip((lifted[:, 2] - .02) / .10, 0, 1)
    return lifted + go * (share * share * (3 - 2 * share))[:, None]


def openings(job):
    """the free edges of the sewn cloth: how many rings they make"""
    W = Cloth(job, "c_").Fw
    edges, count = np.unique(np.sort(np.r_[W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]], 1), axis=0, return_counts=True)
    free = edges[count == 1]
    ids, at = np.unique(free, return_inverse=True)
    at = at.reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(at)), at.T), shape=(len(ids),) * 2), False)[0]


def wrong(job):
    """why this job must not be sent, or None"""
    if openings(job) != 3:
        return f"the sewn cloth has {openings(job)} openings, and trousers have a waist and two hems"
    up, n = [0, 0, float(job["lift"])], len(job["c_V"])
    through = len(crossings(np.r_[job["c_V"] + up, job["straight"]], np.r_[job["c_F"], job["BF"] + n])[0])
    if through:
        return f"cloth or body go through each other in {through} places before the start"
    return None


def make(pattern, stance, straight, hem, worn):
    """(the job, the fine mesh). pattern: fitted. stance, straight: {V, F, lab} of one body. hem, worn: m"""
    coarse, fine, stands = build(pattern, straight, COARSE), build(pattern, straight, FINE), build(pattern, stance, COARSE)
    lab, trunk = coarse["lab"], coarse["lab"] == 0
    down = float((stands["body"] - coarse["body"])[trunk, 2].mean())      # legs astride stand lower
    back = coarse["body"] + [0, 0, down] - stands["body"]
    waist = float(coarse["waist"]) + down
    B, F, keep = shod_body.shod(stands["body"], coarse["BF"], lab, waist)
    used, at = np.unique(F, return_inverse=True)
    P, BF = poses(B[used], at.reshape(F.shape))
    P[2] = shoes_first.in_shoes(P)
    up = shod_body.SOLE + down
    job = {pre + k: v for pre, m in (("c_", coarse), ("", fine)) for k, v in panels(pattern, m, up).items()}
    legs = straight_legs(P, back[keep], stands["body"][keep] + [0, 0, shod_body.SOLE])
    job |= dict(straight=legs, body=P[2], poses=P, BF=BF, lift=LIFT, waist=waist + shod_body.SOLE, hem=np.float32(hem), worn=np.float32(worn))
    return shoes_first.add(job), fine


def main(source, stance, straight, hem, out):
    if not out.endswith(".npz"):
        raise SystemExit("a job file ends in .npz")
    with open(source, encoding="utf-8") as f:
        pattern = json.load(f)
    why = refused(pattern, float(hem))
    if why:
        raise SystemExit("trouser_job: " + why)
    with np.load(stance + "/fitted.npz") as a, np.load(straight + "/fitted.npz") as b:
        stance, straight = dict(a), dict(b)
    worn = fitted(pattern, stance)
    job, fine = make(pattern, stance, straight, float(hem) / 100, worn)
    why = wrong(job)
    if why:
        raise SystemExit("trouser_job: " + why)
    with open(out[:-4] + "_pattern.json", "w", encoding="utf-8") as f:
        json.dump(pattern, f, indent=1)
    np.savez_compressed(out[:-4] + "_mesh.npz", **fine)
    np.savez_compressed(out, **job)
    print(f"{out}: {len(job['c_V'])} coarse and {len(job['V'])} fine points, worn {worn * 100:.1f} cm above the ground")


if __name__ == "__main__":
    main(*sys.argv[1:])
