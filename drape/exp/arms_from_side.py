"""Where the shop's model holds his arms, front to back, read off an oblique photo (drape/out_exp/armpos.py, 2026-12-24), and the
turns of ours that bring them there: BACK (upper arm about x) and FOREARM's forwards. Prints the misfit before and after.
  python drape/exp/arms_from_side.py runs/model182u"""
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path[:0] = ["drape"]
import pose_set as P      # noqa: E402

BELOW = np.array([32, 36, 40, 44, 48, 52, 56, 60])      # cm under the shirt's neck point
BACK_CM = np.array([3.5, 3.1, 2.6, 2.7, 2.1, 1.4, 0.9, -0.2])      # the arm's middle, back is plus, in the frame of the shirt's chest
OUTER = np.array([23.2, 23.5, 24.3, 24.5, 24.3, 23.8, 23.1, 22.8])      # its outer edge from the middle, front photo
OURS = np.array([1.8, 1.2, 0.3, -0.8, -2.0, -3.4, -4.7, -6.4])      # ours then, for the frame


class Swung(P.Poser):
    back = 0.0

    def turned(self, turns):
        if "upperarm01" in turns:
            _, y, z = turns["upperarm01"]
            turns = turns | {"upperarm01": (self.back * y / P.SHARE["upperarm01"], y, z)}
        return super().turned(turns)


def lines(p, V, top):
    arm = (p.lab == 2) | (p.lab == 3)
    out = []
    for h in BELOW:
        s = V[arm & (V[:, 0] > 0) & (np.abs(V[:, 2] - (top - h / 100)) < 0.01)] * 100
        out.append(((s[:, 1].min() + s[:, 1].max()) / 2, s[:, 0].max()))
    return np.array(out).T


def main(run):
    p = Swung(run, P.ROLL)

    def at(back, forwards, outwards=1.0):
        p.back, P.FOREARM = back, (outwards, forwards)
        return p.posed(1.0, p.elbow(1.0))
    V = at(0.0, 22.0)
    top = min(np.linspace(1.35, 1.6, 101), key=lambda z: np.abs(lines(p, V, z)[0] - OURS - np.median(lines(p, V, z)[0] - OURS)).sum())
    shift = np.median(lines(p, V, top)[0] - OURS)
    print(f"neck point at {top:.3f} m, frame off by {shift:.1f} cm; ours now", lines(p, V, top).round(1).tolist())

    def miss(q):
        V = at(*q)
        y, x = lines(p, V, top)
        return np.r_[y - shift - BACK_CM, x - OUTER, 5 * max(0.0, 100 * (P.ROOM - p.room(V)))]      # the hands not in the hips
    r = min((least_squares(miss, s, diff_step=0.1, max_nfev=8) for s in ((3.0, 15.0, 4.0), (1.0, 18.0, 6.0))), key=lambda r: r.cost)
    m = miss(r.x)
    print("BACK, forwards, outwards", r.x.round(1), "misfit cm: front to back", m[:8].round(1), "outer edge", m[8:16].round(1))
    V = at(*r.x)
    print(f"room to the hips {1000 * p.room(V):.0f} mm, beside the trunk {1000 * p.beside(V, p.pit()):.0f} mm "
          f"(asked {1000 * P.ROOM:.0f}); elbow's fold {p.fold(1.0, p.elbow(1.0)):.0f} deg")


if __name__ == "__main__":
    main(*sys.argv[1:])
