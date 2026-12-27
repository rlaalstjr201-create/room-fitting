"""The first and the last step of a pair of trousers, on the GPU host. NeDO puts them on in between (nedo_wear.py).
  python ppf_trousers.py sew <job.npz> <fabric.json> <out.npz>
      the coarse panels are sewn round the straight legs, held above the ground, without gravity
  python ppf_trousers.py settle <job.npz> <fabric.json> <out.npz> <worn.npz>
      the worn cloth comes to rest with the fabric's own friction and nothing through anything. It keeps the folds it came with (jeans40, 2026-12-27)
Nothing here makes or flattens a fold. Metres."""
import json
import sys

import numpy as np

import ppf_cloth
import ppf_scene
from garment_steps import Cloth, caught, rest_on, untangle
from hem_layers import bending

SLIP = .05      # friction while it is sewn, as the tees' (ppf_garment.py)
OPEN = .008      # a seam that far apart did not close
ATREST = 5e-4      # m in half a second, on average: more is not at rest (import_result.py)
MORE = 6      # times 2 s it may rest on, 18 s of the GPU each: trousers in knit went 1.28, .71, .60 mm in half a second (LOG.md 2026-12-27)


def sewn(name, J, par):
    c = Cloth(J, "c_")
    legs, BF = J["straight"].astype(float), J["BF"].astype(np.int32)
    r = ppf_scene.solve(name + "_sew", c.V + [0, 0, float(J["lift"])], c.F, c.uv, 2.0, par, legs, BF, gravity=False, dt=4e-3, sew=c.sew, friction=SLIP)
    gap = np.linalg.norm(r["X"][c.sew[:, 0]] - r["X"][c.sew[:, 1]], axis=1)
    print(f"seams open max {gap.max() * 1000:.1f} mm, mean {gap.mean() * 1000:.1f}", flush=True)
    wrong = r["wrong"]
    if not wrong and gap.max() >= OPEN:
        wrong = "a seam is open"
    elif not wrong and len(caught(r["X"], c.sew, legs, BF)):
        wrong = "a seam has closed on the body"
    return dict(V=r["X"].astype(np.float32), cloth=r["film"], F=c.F), wrong


def settled(name, J, par, fab, worn):
    f = Cloth(J, "")
    body, BF = J["poses"][2].astype(float), J["BF"].astype(np.int32)
    stiff, layers = bending(f, fab.get("soft"), float(J["hem"]))
    runs = []

    def rest(X, seconds=2.0):
        # this solver's bending is per weight: a second layer, which doubles the weight, needs 4 times the number to bend 8 times as stiffly
        r = ppf_scene.solve(name + "_settle", X, f.Fw, f.uv, seconds, par, body, BF, times=stiff / layers, two=layers - 1)
        runs.append(r)
        if r["wrong"]:
            raise SystemExit(r["wrong"])
        return r["X"], r["moved"]

    wrong = None
    try:
        _, moving = rest_on(rest, *rest(untangle(f.weld(worn.astype(float)), f.Fw, body, BF), 3.0), at_rest=ATREST, more=MORE)
        if moving >= ATREST:
            wrong = "the cloth still moves"
    except SystemExit as e:      # no use going on; what there is so far is kept
        if not runs:
            raise
        wrong = str(e)
    end, film = runs[-1], np.concatenate([r["film"] for r in runs])
    return dict(V=end["X"][f.inv].astype(np.float32), body=body.astype(np.float32), BF=BF, fabric=json.dumps(fab), moving=end["moved"], film=film), wrong


def main(what, job, fabric, out, worn=None):
    with np.load(job) as z, open(fabric, encoding="utf-8") as f:
        J, fab = dict(z), json.load(f)
    par = ppf_cloth.params(fab)
    ppf_cloth.patched()
    print("params", par, flush=True)
    if what == "sew":
        got, wrong = sewn("trousers", J, par)
    else:
        with np.load(worn) as z:
            got, wrong = settled("trousers", J, par, fab, z["V"])
    np.savez_compressed(out, **got)      # also when it went wrong: its film shows where
    if wrong:
        raise SystemExit("ppf_trousers: " + wrong)
    print("done", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
