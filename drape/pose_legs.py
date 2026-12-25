"""Stand a fitted Anny body, its legs not posed before, as the shop's model stands: the knees apart, the feet together, the toes a little out.
Usage: python drape/pose_legs.py <run_dir> <out_run_dir> <knee_gap_cm> <ankle_gap_cm> <toes_out_deg>
Gaps are between the middles of the two knees and of the two ankles, read in the shop's photo (Anny's own ankles are ~34 cm
apart). The upper leg turns until the knees are where asked, the lower leg turns back in until the ankles are, and the foot
turns until the toes are, its sole kept as level as it was. The other leg is the mirror image. Everything above is the fitted body.
Writes <out_run_dir>/fitted.npz (V, F, lab) and copies fit_params2.json, so pose_body.py can lower the arms after.
"""
import json
import os
import shutil
import sys

import anny
import numpy as np
import roma
import torch
from scipy.optimize import least_squares

BONES = "upperleg01", "lowerleg01", "foot"
MIRROR = np.array([1.0, -1.0, -1.0])      # a turn of a left bone -> the same turn of the right one, in Anny's own frames
# the search starts from a stance near the wanted one (knees 22.5, ankles 13.6 cm apart on a woman of 160 cm):
# from straight legs it once ended with the ankles 32 cm apart
START = np.radians([-1.7, .9, -1.3, .6, 12.8, -15.2, 0, -15.2, 30.9])
KNEE, ANKLE = .27, .05      # of the body's height
CELL, TOUCH = .01, .001      # m


class Legs:
    def __init__(self, lab, params):
        self.model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
        self.bones = list(self.model.bone_labels)
        with torch.no_grad():
            self.body = self.model(pose_parameters=torch.eye(4).repeat(1, len(self.bones), 1, 1),
                                   phenotype_kwargs=self.settings(self.model.phenotype_labels, params["phenotypes"]),
                                   local_changes_kwargs=self.settings(self.model.local_change_labels, params.get("local_changes", {})))
        self.trunk, self.legs = lab == 0, np.isin(lab, [4, 5])
        self.rest = self.body["rest_vertices"][0].numpy().astype(float)
        R = self.rest
        up = R[:, 2] - R[:, 2].min()
        side = R[:, 0] - R[self.trunk, 0].mean()
        ring = lambda z, s: np.nonzero((abs(up - z * np.ptp(up)) < .012) & (np.sign(side) == s) & (abs(side) < .3))[0]
        self.knees, self.ankles = ([ring(z, s) for s in (-1, 1)] for z in (KNEE, ANKLE))      # the same skin, whatever the pose
        self.sides = [np.nonzero(self.legs & (np.sign(side) == s))[0] for s in (-1, 1)]      # whose leg it is, wherever it ends up
        self.soles = [np.nonzero((up < .03) & (np.sign(side) == s))[0] for s in (-1, 1)]

    @staticmethod
    def settings(labels, given):
        """a name Anny does not know stops here"""
        t = torch.zeros(1, len(labels))
        for k, v in given.items():
            t[0, list(labels).index(k)] = v
        return t

    def turned(self, turns):
        """the skin with these bones turned; the body itself is worked out once, which is nine tenths of the time"""
        pose = torch.eye(4).repeat(1, len(self.bones), 1, 1)
        for bone, v in turns.items():
            pose[0, self.bones.index(bone), :3, :3] = roma.rotvec_to_rotmat(torch.tensor(v, dtype=torch.float32))
        with torch.no_grad():
            bones, _ = self.model.get_bone_transforms(pose, self.body["rest_bone_poses"])
            return self.model.get_skinned_vertices(self.body["rest_vertices"], bones)[0].numpy().astype(float)

    def pose(self, x):
        """x: the left leg's three rotation vectors, one after another"""
        turns = {}
        for bone, v in zip(BONES, np.reshape(x, (3, 3))):
            turns[bone + ".L"], turns[bone + ".R"] = v, v * MIRROR
        return self.turned(turns)

    @staticmethod
    def gap(V, rings):
        return (V[rings[1], 0].mean() - V[rings[0], 0].mean()) * 100

    def toes(self, V, i):
        """how far the long axis of a sole points outward, degrees from straight ahead (-y)"""
        P = V[self.soles[i], :2]
        a = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
        a = a if a[1] < 0 else -a
        return (-1, 1)[i] * np.degrees(np.arctan2(a[0], -a[1]))

    def tilt(self, V):
        P = V[self.soles[1]]
        n = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
        return (n * np.sign(n[2]))[:2]

    def stand(self, knee, ankle, toes):
        level = self.tilt(self.rest)
        ahead = lambda V, ring: V[ring[1], 1].mean()

        def off(x):
            """also: neither the knee nor the ankle goes forward, and no more turning than is needed"""
            V = self.pose(x)
            return np.r_[self.gap(V, self.knees) - knee, self.gap(V, self.ankles) - ankle, (self.toes(V, 1) - toes) / 5, (self.tilt(V) - level) * 20,
                         [50 * (ahead(V, r) - ahead(self.rest, r)) for r in (self.knees, self.ankles)], x * .5]
        V = self.pose(least_squares(off, START, diff_step=1e-2, x_scale=.1, max_nfev=40).x)
        return V

    def check(self, V, knee, ankle, toes):
        """the body that will be written, not the search's own"""
        got = self.gap(V, self.knees), self.gap(V, self.ankles), self.toes(V, 1)
        said = "knees %.1f, ankles %.1f cm apart, toes %.1f deg out" % got
        if abs(got[0] - knee) > 1 or abs(got[1] - ankle) > 1 or abs(got[2] - toes) > 4:
            raise SystemExit("this stance was not reached (or the legs of the body given were posed before): " + said)
        if self.between(V) < -TOUCH:
            raise SystemExit(f"the legs go {-self.between(V) * 1000:.0f} mm into each other: " + said)
        return said

    def between(self, V):
        """room between the legs where it is least, metres; below 0 they go into each other. Compared cell by cell of height
        and depth, since a foot turned out reaches past the other's side without touching it"""
        right, left = (V[i] for i in self.sides)
        cell = lambda P: (np.floor(P[:, 2] / CELL) * 1000 + np.floor(P[:, 1] / CELL)).astype(int)
        R, L = cell(right), cell(left)
        return min((left[L == c, 0].min() - right[R == c, 0].max() for c in np.intersect1d(R, L)), default=np.inf)

    def placed(self, V):
        """the trunk over the middle, the soles on the floor"""
        return V - np.r_[V[self.trunk, :2].mean(0), V[:, 2].min()]

    def before(self, V):
        """the model's own body that a fitted one was made from: its rest, or that with no joint turned, whose skin lies up to 3 cm off it"""
        far = lambda B: np.linalg.norm((self.placed(V) - B)[self.legs], axis=1).mean()
        return min((self.placed(self.rest), self.placed(self.turned({}))), key=far)


def main(run, out, *stance):
    if os.path.exists(out) and os.path.samefile(run, out):
        raise SystemExit("the new run needs a folder of its own")
    knee, ankle, toes = map(float, stance)
    d = np.load(f"{run}/fitted.npz")
    with open(f"{run}/fit_params2.json") as f:
        legs = Legs(d["lab"], json.load(f))
    own = legs.before(d["V"])
    V = d["V"] + legs.placed(legs.stand(knee, ankle, toes)) - own
    print(legs.check(V, knee, ankle, toes))
    os.makedirs(out, exist_ok=True)
    np.savez(f"{out}/fitted.npz", V=V, F=d["F"], lab=d["lab"])
    for f in ("fit_params2.json", "proxy.json"):
        if os.path.exists(f"{run}/{f}"):
            shutil.copy(f"{run}/{f}", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
