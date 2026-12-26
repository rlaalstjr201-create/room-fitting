"""trouser_job.py on random trousers and a made-up body in two stances: straight, and with its legs astride and so standing lower.
  (1) the straight legs are the straight body's own skin, as high as the lifted body stands, and still on the ground at their ends
  (2) the body that wears them is the body in its stance, in shoes; so is the last of the poses
  (3) both cloths have the pattern's lengths, left and right 2 * APART apart, the backs marked as backs, and the numbers the GPU's steps ask for
  (4) a cloth with a seam missing and one that stands in the body are not sent; a pattern with a seam left out and a hem that
      cannot be are refused before anything is made; an elastic waist is none too small
  (5) the command writes the job, its mesh and the pattern with the waist it was worn at, for bare feet and in shoes alike
Planted faults that must fail: FAULT=stay (the legs not straightened), lower (the lower stance forgotten), slide (the ankles' ends moved), touch (left and
right not moved apart), front (backs not marked), open (openings not counted), into (standing in the body not seen), bare (the shoes forgotten), any
(any hem taken), torn (a seam left out not seen), gum (an elastic compared with 0)
Run: python drape/test_trouser_job.py <seed>"""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import test_ground_sheet as feet
import test_shod_body as shoes
import test_trouser_edges as made
import trouser_job as T

FAULTS = {"stay": ("return lifted + go", "return lifted + 0 * go"), "lower": ("up = shod_body.SOLE + down", "up = shod_body.SOLE"),
          "slide": ("(lifted[:, 2] - .02) / .10, 0, 1)", "(lifted[:, 2] + .2) / .10, 0, 1)"), "touch": ("* (over + APART)", "* over"),
          "front": ('"_b_" in n', '"_x_" in n'), "band": ("held=hold, low=low", "held=~hold, low=low * 0"),
          "open": ("if openings(job) != 3:", "if False:"), "into": ("    if through:", "    if False:"),
          "any": ("if not 0 < hem <= HEM:", "if False:"), "torn": ("open_ = trouser_edges.loose(pattern)", "open_ = []"),
          "gum": ("if spare is None:", "if False:"),
          "bare": ("/ 100 + shod_body.SOLE", "/ 100")}
if FAULT:
    text = pathlib.Path(T.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), T.__file__, "exec"), T.__dict__)
HIP = .9      # m: where the made-up legs end


def body(seed, r):
    """two stances of one skin: {V, F, lab}. The legs of test_ground_sheet.py under a trunk that narrows upwards"""
    L, F = feet.legs(seed)
    a, z = np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(HIP + .01, 1.7, 40)
    wide = np.interp(z, [HIP, 1, 1.12, 1.7], [.17, .17, .13, .12])
    rings = np.stack([wide[:, None] * np.cos(a), .7 * wide[:, None] * np.sin(a), np.repeat(z[:, None], 48, 1)], 2).reshape(-1, 3)
    i = np.arange(40 * 48).reshape(40, 48)
    p, q, s, t = i[:-1].ravel(), np.roll(i[:-1], -1, 1).ravel(), np.roll(i[1:], -1, 1).ravel(), i[1:].ravel()
    arm, box = shoes.slab(1., 1.3, .6)
    V = np.r_[L, rings, arm]
    lab = np.r_[np.where(L[:, 0] > 0, 4, 5), np.zeros(len(rings), int), np.repeat([2, 3], 4)]
    straight = dict(V=V, F=np.r_[F, np.c_[p, q, s] + len(L), np.c_[p, s, t] + len(L), box + len(L) + len(rings)], lab=lab)
    astride, down = V.copy(), r.uniform(.01, .03)
    leg = lab > 3
    share = np.clip((HIP - V[leg, 2]) / (HIP - .2), 0, 1)
    astride[leg, 0] += np.sign(V[leg, 0]) * share * r.uniform(.02, .06)
    astride[leg, 2] -= down * np.clip((V[leg, 2] - .2) / (HIP - .2), 0, 1)
    astride[~leg, 2] -= down
    return straight, dict(straight, V=astride), down


def trousers(r):
    pat, number = made.trousers(r, loop=True, least=30)
    for n, q in pat["panels"].items():
        x = np.array(q["vertices"])[:, 0]
        q["translation"] = [1 - x.min() if n[-1] == "l" else -1 - x.max(), 0, 0]
    return pat, number


def nearest(P, Q):
    return np.linalg.norm(P[:, None] - Q[None], axis=2).min(1)


def legs_and_body(case, J, straight, astride, down):
    L, S = (b["V"] - [0, 0, b["V"][:, 2].min()] for b in (straight, astride))
    skin = (L[:, 2] > .3) & (L[:, 2] < HIP)
    want = L[skin] + [0, 0, J["lift"] + T.shod_body.SOLE - down]
    high = J["straight"][:, 2] > J["lift"] + .25
    assert nearest(want, J["straight"][high]).max() < .002, (case, "the straight legs are not the straight body's", nearest(want, J["straight"][high]).max())
    ground = J["poses"][0][:, 2] < 1e-6
    assert np.allclose(J["straight"][ground], J["poses"][0][ground]), (case, "the ankles' ends slid over the ground")
    assert nearest(S[skin] + [0, 0, T.shod_body.SOLE], J["body"]).max() < 1e-6 and (J["body"] == J["poses"][2]).all(), (case, "another body wears them")


def cloths(case, J, fine, down):
    assert {"hem", "worn", "lift", "shod", "toe", "BF", "waist"} <= set(J) and np.isclose(J["hem"], .02) and np.isclose(J["worn"], .97), (case, "numbers")
    names = [str(n) for n in fine["names"]]
    for pre in ("c_", ""):
        V, F, UV, pid = (J[pre + k] for k in ("V", "F", "UV", "pid"))
        assert (J[pre + "back"] == np.array(["pant_b" in n for n in names])[pid]).all(), (case, pre, "the backs")
        assert np.allclose(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1), np.linalg.norm(UV[F[:, 0]] - UV[F[:, 1]], axis=1)), (case, pre, "stretched")
        up = np.array([UV[pid == k, 1].max() for k in range(4)])[pid] - UV[:, 1]
        assert (J[pre + "held"] == (up - J[pre + "low"] < .012 + 1e-9)).mean() > .99 and J[pre + "held"].any(), (case, pre, "what the band holds")
    raised = J["V"][:, 2] - fine["V"][:, 2]
    same = np.allclose(raised, J["waist"] - fine["waist"]) and np.allclose(raised, T.shod_body.SOLE - down, atol=.004)
    assert same, (case, "the cloth waits at another height")
    assert abs(J["V"][:, 2].min() - J["c_V"][:, 2].min()) < .001, (case, "the coarse cloth waits elsewhere")
    assert len(J["V"]) > 2 * len(J["c_V"]) and len(J["V"]) == len(fine["V"]), (case, "the fine mesh")


def apart(case, r, pat, fine):
    """panels that stand over the middle come clear of each other"""
    left = np.array([str(n)[-1] == "l" for n in fine["names"]])[fine["pid"]]
    V = fine["V"].copy()
    V[:, 0] += np.where(left, -1, 1) * (V[left, 0].min() + r.uniform(.001, .03))
    X = T.panels(pat, dict(fine, V=V), .02)["V"]
    assert X[left, 0].min() - X[~left, 0].max() > 2 * T.APART - 1e-9, (case, "left and right touch")


def not_sent(case, J):
    assert T.wrong(J) is None, (case, T.wrong(J))
    X = J["c_V"][J["c_sew"]]
    seam = J["c_pid"][J["c_sew"]]
    one = (np.sort(seam, 1) == np.sort(seam, 1)[0]).all(1)
    assert "openings" in str(T.wrong(dict(J, c_sew=J["c_sew"][~one]))), (case, "a seam is missing and it would be sent", len(X))
    V = J["c_V"].copy()
    V[:, 1] *= .1      # flat against the middle: into the legs
    assert "go through" in str(T.wrong(dict(J, c_V=V))), (case, "it stands in the body and would be sent")


def not_made(case, r, pat, astride):
    assert T.refused(pat, 1.5) is None, (case, T.refused(pat, 1.5))
    for hem in (0, -1.5, 150, float("nan")):
        assert "hem" in str(T.refused(pat, hem)), (case, "a hem was taken", hem)
    gone = int(r.integers(len(pat["stitches"])))
    less = dict(pat, stitches=pat["stitches"][:gone] + pat["stitches"][gone + 1:])
    assert "seam" in str(T.refused(less, 1.5)), (case, "a seam is missing", gone)
    with tempfile.TemporaryDirectory() as d:
        pathlib.Path(d, "p.json").write_text(json.dumps(less), encoding="utf-8")
        try:
            T.main(d + "/p.json", d, d, "1.5", d + "/j.npz")
        except SystemExit as e:
            assert "seam" in str(e), (case, e)
        else:
            raise AssertionError((case, "made with a seam missing"))
    with mock.patch.object(T.waist_place, "fit", lambda p, trunk: (20, 80, None)):
        assert T.fitted(pat, astride) > .2, (case, "an elastic waist")


def command(case, pat, straight, astride):
    """made is only played here: what main fits, hands over and writes"""
    given = []

    def play(pattern, *rest):
        given.append((json.dumps(pattern), *rest))
        return dict(c_V=np.zeros((1, 3)), V=np.zeros((2, 3))), dict(V=np.ones((2, 3)))
    with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "make", play), mock.patch.object(T, "wrong", lambda J: None):
        for n, b in (("a", astride), ("s", straight)):
            os.mkdir(f"{d}/{n}")
            np.savez(f"{d}/{n}/fitted.npz", **b)
        pathlib.Path(d, "p.json").write_text(json.dumps(pat), encoding="utf-8")
        with mock.patch.object(T.waist_place, "fit", lambda p, trunk: (p.update(fitted=1), (20, 80, 3))[1]):
            T.main(d + "/p.json", d + "/a", d + "/s", "1.5", d + "/j.npz")
        assert json.loads(given[0][0])["fitted"] == 1 and json.loads(pathlib.Path(d, "j_pattern.json").read_text(encoding="utf-8"))["fitted"] == 1, case
        with np.load(d + "/j_mesh.npz") as z, np.load(d + "/j.npz") as j:
            assert z["V"].all() and len(j["V"]) == 2, (case, "the files")
    assert np.allclose(given[0][1]["V"], astride["V"]) and np.allclose(given[0][2]["V"], straight["V"]) and np.isclose(given[0][3], .015), (case, "handed over")
    trunk = T.waist_fit.trunk(astride["V"], astride["F"], astride["lab"])
    assert np.isclose(given[0][4], .2 + T.waist_fit.crotch(trunk) / 100 + T.shod_body.SOLE), (case, "worn at another height", given[0][4])


def check(seed, r):
    straight, astride, down = body(seed, r)
    pat, _ = trousers(r)
    not_made(seed, r, pat, astride)
    command(seed, pat, straight, astride)
    J, fine = T.make(pat, astride, straight, .02, .97)
    legs_and_body(seed, J, straight, astride, down)
    cloths(seed, J, fine, down)
    apart(seed, r, pat, fine)
    not_sent(seed, J)


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n in range(1):
        with contextlib.redirect_stdout(io.StringIO()):
            check((start, n), np.random.default_rng((start, n)))
    print("ok trousers made ready for a body in two stances")
