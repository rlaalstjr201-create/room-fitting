"""shoe.py on random pairs of solid feet standing side by side, one ahead, or wide apart and turned out (test_ground_sheet.py's legs).
  (1) each shoe lies along its foot, toe forward: as long, as wide and as thick in the sole as was read off the photo, on the ground and not under it
  (2) "free", its instep is as high as the photo's; laid under cloth, it stays under the solid shoe the cloth met
  (3) upper and laces look up, the sole's rim looks out
Planted faults that must fail: FAULT=back (heel and toe swapped), FAULT=wide (half the width), FAULT=under (standing through the cloth),
FAULT=face (looking inward), FAULT=lace
(every other lace looking inward), FAULT=slid, float, square, flat (heel, laces,
ends or upper misplaced), FAULT=near (feet further out than 30 cm cut off). Run: python drape/test_shoe.py <seed>"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")      # test_ground_sheet plants its own when it finds one
import ground_sheet as G
import shoe
from test_ground_sheet import legs

FAULTS = {"back": ("a if a[1] < 0 else -a", "a if a[1] > 0 else -a"), "wide": ("HALF * rounded(S)", "HALF / 2 * rounded(S)"),
          "under": ("if not free:", "if free:"), "face": ("F = F[:, ::-1]", "F = F"),
          "lace": ("F.append(f + c)", "F.append(f[:, ::(-1) ** len(F)] + c)"),
          "slid": (".min() + .002", ".min() + .06"), "float": (") + .001]", ") + .05]"),
          "square": ("w = Foot(solid), HALF * rounded(S)", "w = Foot(solid), HALF"), "flat": ("np.clip(z, None, np.maximum(under, SOLE[k]))", "SOLE[k]"),
          "waist": ("HALF * rounded(S)", "np.full(61, .0535) * rounded(S)"),
          "near": ("np.sign(B[:, 0]) == s", "(np.sign(B[:, 0]) == s) & (np.abs(B[:, 0]) < .3)")}
if FAULT:
    text = pathlib.Path(shoe.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), shoe.__file__, "exec"), shoe.__dict__)


def main(seed):
    for stance in ("", "ahead", "wide"):
        check(G.poses(*legs(seed, stance))[0][2])
    print(f"seed {seed}: ok")


def check(B):
    free, laid = shoe.pair(B, free=True), shoe.pair(B)
    for side in (1, -1):
        solid = B[(B[:, 0] * side > 0) & (B[:, 2] > .004) & (B[:, 2] < .17)]
        U, L = free["upper"]["V"], free["sole"]["V"]
        U, L = U[U[:, 0] * side > 0], L[L[:, 0] * side > 0]
        a = np.linalg.svd(U[:, :2] - U[:, :2].mean(0), full_matrices=False)[2]
        a = a * -np.sign(a[0, 1])
        long, wide = np.ptp(U[:, :2] @ a[0]), np.ptp(U[:, :2] @ a[1])
        assert abs(long - .27) < .006 and abs(wide - .107) < .006, f"the shoe is {long * 100:.1f} by {wide * 100:.1f} cm"
        way = np.linalg.svd(solid[:, :2] - solid[:, :2].mean(0), full_matrices=False)[2][0]
        assert abs(way @ a[0]) > .99, "the shoe does not lie along the foot"
        s = (U[:, :2] - U[:, :2].mean(0)) @ a[0]
        assert U[s < 0, 2].max() > .11 and U[s > .06, 2].max() < .09, "the instep is not behind the toes"
        behind = (solid[:, :2] @ a[0]).min() - (L[:, :2] @ a[0]).min()
        assert abs(behind) < .01, f"the shoe's heel is {behind * 100:.1f} cm behind the foot's"
        t = (L[:, :2] @ a[0]) - (L[:, :2] @ a[0]).min()
        assert np.ptp(L[t < .012, :2] @ a[1]) < .08 and np.ptp(L[t > t.max() - .012, :2] @ a[1]) < .09, "heel and toe are not round"
        waist = np.ptp(L[np.abs(t / t.max() - .35) < .03, :2] @ a[1])
        assert waist < .085, f"the shoe is {waist * 100:.1f} cm wide at its waist: as wide as at the ball"
        C = free["laces"]["V"]
        C = C[C[:, 0] * side > 0]
        d = np.linalg.norm(C[:, None, :2] - U[None, :, :2], axis=2).argmin(1)
        along = (((C[:, :2] - U[:, :2].mean(0)) @ a[0]).mean() - s.min()) / np.ptp(s)
        assert abs(C[:, 2] - U[d, 2]).max() < .008 and .45 < along < .75, "the laces do not lie on the instep"
        assert 0 < L[:, 2].min() < .003 and abs(L[:, 2].max() - .038) < .002, "the sole is not on the ground, or not as thick"
    low = B[(B[:, 2] > .05) & (B[:, 2] < .17)]
    V = laid["upper"]["V"].reshape(2, 61, 41, 3)[:, 5:30, 8:33].reshape(-1, 3)
    d = np.linalg.norm(V[:, None, :2] - low[None, :, :2], axis=2)
    k = d.argmin(1)
    near = d.min(1) < .004
    bare = free["upper"]["V"].reshape(2, 61, 41, 3)[:, 5:30, 8:33].reshape(-1, 3)
    assert np.median(np.minimum(bare[near, 2], low[k[near], 2]) - V[near, 2]) < .015, "the picture's shoe is pressed flat"
    assert near.sum() > 20 and (V[near, 2] <= low[k[near], 2] + 1e-9).all(), "the picture's shoe stands through the cloth"
    for name in ("upper", "sole", "laces"):
        X, F = free[name]["V"], free[name]["F"]
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        c, flat = X[F].mean(1), np.abs(n[:, 2]) < .2 * np.linalg.norm(n, axis=1)
        if name == "sole":
            mid = np.where(c[:, :1] > 0, X[X[:, 0] > 0].mean(0), X[X[:, 0] < 0].mean(0))
            assert (((c - mid)[flat, :2] * n[flat, :2]).sum(1) > 0).mean() > .95, "the sole's rim looks inward"
        elif name == "laces":
            ring = X[(np.arange(len(X)) // 9)[F[:, 0]] * 9 + np.arange(8)[:, None]].mean(0)      # the middle of the cord where the face begins
            assert (((X[F[:, 0]] - ring) * n).sum(1) > 0).all(), "the laces look inward"
        else:
            assert (n[:, 2] > -1e-12).mean() > .95, "the upper looks down"


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
