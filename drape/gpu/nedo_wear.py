"""A pair of trousers put on by NeDO, from the cloth as ppf sewed it: ppf's own way of pulling them on left creases at the knee (LOG.md 2026-12-25).
python nedo_wear.py <job.npz> <sew_film.npz> <fabric.json> <out.npz> [iterations = 20]
The fabric's file may say, beside the measured values: shake [x, y, z] m, how far they are shaken once they are down; soft [m above the hem, times],
the cloth over the ankle that many times as stiff, where worn trousers have their creases; friction, against the skin; pressed, by how many degrees
the side seams and inseams were pressed flat below the crotch. A leg is sewn flat and pressed: open at rest, its seams make a round pipe of it, 4 cm
narrower at the knee than the worn one (LOG.md 2026-12-27). grip and firmer: how far its threads hold each other against bending, N m per m of fold, and how
many times stiffer they make it before they slide (nedo_energy.py)."""
import json
import sys

import numpy as np

import trouser_motion as motion
from garment_steps import Cloth, refine, untangle
from hem_layers import above_hem, bending

EDGE = .002      # m: this near a panel's top is the waist's upper edge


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


def leg_seams(m, X, back):
    """which points lie on a seam from the front to the back of one leg, below the crotch (the lowest point where the legs are sewn together); a dart,
    a yoke's and the seams in the middle are none. Pressed up to the waist the side seam stood off the body: the hip 1 cm wider (LOG.md 2026-12-27).
    X: where the sewn cloth is; back: which of its points, as cut, are the back's"""
    leg = np.array([np.sign(X[m.inv[m.pid == k], 0].mean()) for k in range(m.pid.max() + 1)])[m.pid]
    a, b = np.asarray(m.sew).T
    height = X[m.inv, 2]      # as sewn: a yoke of its own does not reach the hem
    crotch = height[a[leg[a] != leg[b]]].min(initial=np.inf)
    seam = np.zeros(len(X), bool)
    seam[m.inv[a[(back[a] != back[b]) & (height[a] < crotch)]]] = True
    return seam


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
    pressed = leg_seams(m, X, J["back"]) * np.radians(fab.get("pressed", 0))
    if fab.get("pressed") and not pressed.any():
        raise SystemExit("nedo_wear: no seam from the front to the back of a leg to press")
    r = nedo_cloth.solve("wear", X, m.Fw, m.uv, motion.END, fab, start, F, moves=go, friction=fab.get("friction", .05),
                         pin=held, pin_path=path, iterations=int(iterations), stiff=stiff, layers=layers, pressed=pressed)
    np.savez_compressed(out, V=r["X"][m.inv].astype(np.float32), body=J["poses"][2], BF=J["BF"], film=r["film"], F=m.Fw,
                        moving=r["moved"], bad=str(r["bad"]), seconds=r["seconds"])
    print("done", out, "bad:", r["bad"], flush=True)
    if r["bad"]:
        raise SystemExit(1)      # written all the same: its film shows where it went wrong


if __name__ == "__main__":
    main(*sys.argv[1:])
