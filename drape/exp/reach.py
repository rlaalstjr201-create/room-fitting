"""The last movement of putting a garment on made otherwise: the arms reach forwards and hang again, instead of being lifted sideways.
Only the body moves; nothing pushes the cloth. Question (2026-12-23): does the back's cloth then fold over at the armpits, as in the worn photo?
  python drape/exp/reach.py <run> <job.npz> <out.npz> <deg forwards> [deg the collarbones go along] [share of the way up, apart] [stay: end there, this share of apart kept]      on this PC: the poses
  python reach.py wear <job.npz> <fabric> <worn.npz> <out.npz> <poses.npz> [friction]                                on the GPU host, instead of ppf_crumple.py"""
import json
import os
import shutil
import sys

import numpy as np

STEPS = 10      # poses from hanging to the furthest; lifts() goes there and back


def poses(run, job, out, deg, along="0", apart="0", stay=""):
    from scipy.spatial.transform import Rotation as R
    import pose_set as P
    from smooth_body import loop_closed
    deg, along, apart = float(deg), float(along), float(apart)
    with np.load(job, allow_pickle=True) as J:
        hang, BF, idx = J["body"][-1].astype(float), J["BF"], J["body_idx"]
    p = P.Poser(run, P.ROLL)
    elbow = p.elbow(1.0)

    def skin(part):
        down = 1 - apart * (max(np.sin(np.pi * part), float(stay) * min(1.0, 3 * part)) if stay else min(1.0, 3 * part))      # the arms leave the sides first: kept close, the arm pit shut to 0.4 mm on the cloth (2026-12-23)
        turns = {b: (0, down * a, 0) for b, a in P.SHARE.items()} | {"lowerarm01": elbow}
        turns["clavicle"] = (0, down * P.SHARE["clavicle"], P.ROLL - along * part)
        swing = R.from_rotvec([-np.radians(deg * part), 0, 0]) * R.from_rotvec([0, np.radians(down * P.SHARE["upperarm01"]), 0])
        turns["upperarm01"] = tuple(swing.as_rotvec(degrees=True))
        return p.turned(turns)[0]

    still = skin(0.0)
    with np.load(f"{run}/fitted.npz") as d:
        F = d["F"]
    x = [0.5 - 0.5 * np.cos(np.pi * i / STEPS) for i in range(STEPS + 1)]
    fine = loop_closed(np.stack([still] + [skin(k) for k in x], 1), F)[0][idx]      # smoothed as smooth_body.py does, the job's points
    A = hang + (fine[:, 1:] - fine[:, :1]).transpose(1, 0, 2)
    if not stay:
        A = np.concatenate([A, A[-2::-1]])
    off = fine[:, 0] - hang
    print(f"the job's skin differs from this one hanging by at most {100 * np.abs(off - np.median(off, 0)).max():.2f} cm")
    print("furthest point moves", round(100 * np.linalg.norm(A[STEPS] - hang, axis=1).max(), 1), "cm; ends where it began:", np.allclose(A[-1], hang))
    np.savez_compressed(out, A=A.astype(np.float32), BF=BF)


def wear(job, fabric, worn, out, file, friction="0.4"):
    import ppf_cloth as P
    import ppf_crumple as C
    own = P.params
    P.params = lambda fab: own(fab, friction=float(friction))      # 0.4 is the default there, not measured
    name = os.path.splitext(os.path.basename(out))[0] + "_reach.npz"
    shutil.copy(worn, name)
    A, up = np.load(file)["A"].astype(float), C.lifts
    C.lifts = lambda _: up(A)
    if not np.allclose(A[-1], A[0]):      # the arms end elsewhere: no going on with the job's own body
        import garment_steps
        garment_steps.rest_on = lambda solve, X, moved: (X, moved)
    C.main(job, fabric, name)
    with np.load(name) as z:
        np.savez_compressed(out, **{**z, "body": A[-1].astype(np.float32)}, reach=json.dumps(os.path.basename(file)))
    os.remove(name)


if __name__ == "__main__":
    wear(*sys.argv[2:8]) if sys.argv[1] == "wear" else poses(*sys.argv[1:8])
