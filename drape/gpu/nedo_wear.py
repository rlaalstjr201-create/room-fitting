"""A pair of trousers put on by NeDO, from the cloth as ppf sewed it: ppf's own way of pulling them on left creases at the knee (LOG.md 2026-12-25).
python nedo_wear.py <job.npz> <sew_film.npz> <fabric.json> <out.npz> [iterations = 20]
The fabric's file may say, beside the measured values: shake [x, y, z] m, how far they are shaken once they are down; soft [m above the hem, times],
the cloth over the ankle that many times as stiff, where worn trousers have their creases; friction, against the skin."""
import json
import sys

import numpy as np

import trouser_motion as motion
from garment_steps import Cloth, refine, untangle

FADE = .02      # m: over so much to each side the soft cloth goes over into the rest
EDGE = .002      # m: this near a panel's top is the waist's upper edge


def above_hem(m):
    """m: each point's height on its own panel, and the panel's own height"""
    n = m.pid.max() + 1
    low, top = (np.array([f(m.UV[m.pid == k, 1]) for k in range(n)])[m.pid] for f in (np.min, np.max))
    return m.UV[:, 1] - low, top - low


def bending(m, soft, hem):
    """per welded point: (how many times the cloth's own bending, how many layers are sewn together there). A hem is two layers held together: twice the
    weight and pull, 8 times the bending (ppf_cloth.py two_layers, as the tees)"""
    up, _ = above_hem(m)
    stiff, layers = np.ones(m.inv.max() + 1), np.ones(m.inv.max() + 1)
    if soft:
        stiff[m.inv] = np.interp(up, [soft[0] - FADE, soft[0] + FADE], [soft[1], 1])
    np.maximum.at(layers, m.inv, 1 + (up < hem))
    return stiff * layers ** 3, layers


def sewn(J, film):
    """the fine cloth as the coarse one was sewn: (its points, itself)"""
    coarse, fine = Cloth(J, "c_"), Cloth(J, "")
    straight, BF = J["straight"].astype(float), J["BF"].astype(np.int64)
    X = untangle(coarse.weld(film[-1].astype(float)), coarse.Fw, straight, BF)
    return untangle(fine.weld(refine(X[coarse.inv], coarse, fine)), fine.Fw, straight, BF), fine


def waist(J, X, m):
    """(the points the band holds, how much higher than sewn it is worn, m). Sewing lets the waist down by 2 to 4 cm, another amount for each cut"""
    up, height = above_hem(m)
    held, edge = np.zeros(len(X), bool), np.zeros(len(X), bool)
    held[m.inv[J["held"]]] = True
    edge[m.inv[up > height - EDGE]] = True
    return held, float(J["worn"]) - (X[edge, 2].mean() - float(J["lift"]))


def main(job, film, fabric, out, iterations=20):
    import nedo_cloth      # here: it asks for a GPU, and the rest of this file does not
    with np.load(job) as z, np.load(film) as sewing, open(fabric, encoding="utf-8") as f:
        J, cloth, fab = dict(z), sewing["cloth"], json.load(f)
    X, m = sewn(J, cloth)
    shake = np.array(fab.get("shake", [0, 0, 0]), float)
    start, F, go, lifted = motion.body(J, shake)
    held, higher = waist(J, X, m)
    print(f"worn {higher * 100:.1f} cm higher than it was sewn", flush=True)
    path = motion.band(motion.with_skin(X[held], start, lifted), float(J["lift"]), higher, shake, fab.get("hoist", 0))
    stiff, layers = bending(m, fab.get("soft"), float(J["hem"]))
    r = nedo_cloth.solve("wear", X, m.Fw, m.uv, motion.END, fab, start, F, moves=go, friction=fab.get("friction", .05),
                         pin=held, pin_path=path, iterations=int(iterations), stiff=stiff, layers=layers)
    np.savez_compressed(out, V=r["X"][m.inv].astype(np.float32), body=J["poses"][2], BF=J["BF"], film=r["film"], F=m.Fw,
                        moving=r["moved"], bad=str(r["bad"]), seconds=r["seconds"])
    print("done", out, "bad:", r["bad"], flush=True)
    if r["bad"]:
        raise SystemExit(1)      # written all the same: its film shows where it went wrong


if __name__ == "__main__":
    main(*sys.argv[1:])
