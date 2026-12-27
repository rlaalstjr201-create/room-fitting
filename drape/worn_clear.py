"""A pair of trousers made ready for the picture, on this PC: where the GPU left the cloth a hair inside itself, the body or the shoes as they are drawn
(it met them as a sheet of ground raised to their height) it is moved out, and nothing else is touched.
  python drape/worn_clear.py <job.npz> <worn.npz> <out.npz>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu"))
import shoe
from garment_steps import Cloth, untangle
from seam_relax import normals

FURTHER = .015      # m: cloth moved more than this was not a hair inside
AIR = .0005      # m, between the shoes and the cloth: the page smooths the cloth's seams after this


def cleared(cloth, V, *solids):
    """the points as cut, V, moved out of each other and of one solid, (points, faces), after the other; how far the furthest was moved"""
    before = after = cloth.weld(V)
    for B, F in solids:
        after = untangle(after, cloth.Fw, B, F)
    return after[cloth.inv], np.linalg.norm(after - before, axis=1).max()


def refused(J, given):
    """why the cloth in `given` is not cleared as this job's, or None"""
    if str(given.get("bad")) != "None":
        return f"they were not put on: {given['bad']}"
    if not {"V", "body", "BF"} <= set(given) or given["V"].shape != J["V"].shape or given["body"].shape != J["poses"][2].shape:
        return "this is not worn cloth, or of another job"
    if not np.isfinite(given["V"]).all():
        return "a point of the cloth is nowhere"
    if not np.allclose(given["body"], J["poses"][2], atol=1e-3):
        return "worn by another body, or in another stance, than the job's"
    return None


def main(job, worn, out):
    with np.load(job) as z, np.load(worn) as w:
        J, given = dict(z), dict(w)
    why = refused(J, given)
    if why:
        raise SystemExit(f"worn_clear: {why}")
    shoes = shoe.pair(J["poses"][2].astype(float), whole=True)
    try:
        V, moved = cleared(Cloth(J, ""), given["V"].astype(float), (given["body"].astype(float), given["BF"].astype(int)),
                           *((s["V"] + AIR * normals(s["V"], s["F"]), s["F"]) for s in (shoes["sole"], shoes["upper"])))
    except AssertionError as e:
        raise SystemExit(f"worn_clear: {e}") from e
    if moved > FURTHER:
        raise SystemExit(f"worn_clear: a point would have to be moved {moved * 1000:.0f} mm")
    np.savez_compressed(out, V=V.astype(np.float32), body=given["body"], BF=given["BF"])


if __name__ == "__main__":
    main(*sys.argv[1:])
