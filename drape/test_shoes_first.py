"""shoes_first.py on random legs and feet (test_ground_sheet.py's), side by side, one ahead,
and wide apart and turned out.
  (1) with the photo's shoes on, the ground is nowhere lower than before, and the legs have not moved
  (2) "shod": the legs wait lifted while the shoes stand under them just as high over the ground's flat part as in the last pose; the ankle's outline above
      the hem's height is the lifted one, so that nothing stands through the waiting cloth
  (3) "toe": only the front falls, never below the ground or above where it stood, and the instep falls away steeply enough for a hem to slide forward
  (4) adding both to a job twice is the same as once, and a job without them gets both
Planted faults that must fail: FAULT=flat (the shoes not yet there), FAULT=wide (as wide as the heel all the way up), FAULT=level (the front not dropped),
FAULT=deep (dropped through the ground), FAULT=forget (a job that has "shod" goes without "toe"),
FAULT=height, photo, steep, anew (a pose off its
definition), FAULT=unsaved, half (the command line), FAULT=one (one line in front of both ankles, though one foot is ahead).
Run: python drape/test_shoes_first.py <seed>"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")      # test_ground_sheet plants its own when it finds one
import ground_sheet as G
import shoe
import shoes_first as S
from test_ground_sheet import legs

FAULTS = {"laid": ("shoe.pair(shod, free=True)", "shoe.pair(shod)"),
          "flat": ("+= (shod - flat)[low, 2]", "+= 0"), "wide": ("* (1 - w) + lifted[at, :2] * w", "* 0 + lifted[at, :2]"),
          "level": ("STEEP = -.0316, .6", "STEEP = -.0316, 0"), "deep": (".15 * stand[m, 2])", "-1)"),
          "height": ("out[low, 2] += (shod - flat)[low, 2]", "out[low, 2] = shod[low, 2]"), "photo": ("np.maximum(was, tall)", "(was + .03)"),
          "steep": ("STEEP = -.0316, .6", "STEEP = -.0316, 3"), "anew": ('if "shod" not in J', "if True"),
          "unsaved": ("        np.savez_compressed(sys.argv[1], **add(job))\n", ""), "half": ('{"shod", "toe"} <=', '{"shod"} <='),
          "one": ("np.where(side, flat[edge & side, 1].mean(), flat[edge & ~side, 1].mean())", "flat[edge, 1].mean()"),
          "forget": ('if "toe" not in J:', 'if len(J) < 2:')}
if FAULT:
    text = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), S.__file__, "exec"), S.__dict__)


def command(job):
    """the command line: the file gets what is missing and keeps the rest; a name numpy would change is refused"""
    with tempfile.TemporaryDirectory() as d:
        code = pathlib.Path(S.__file__).read_text(encoding="utf-8")
        script, file = pathlib.Path(d) / "shoes_first.py", pathlib.Path(d) / "job.npz"
        script.write_text(code.replace(*FAULTS[FAULT]) if FAULT else code, encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.dirname(os.path.abspath(S.__file__)), *sys.path])}
        for gone in (("shod", "toe"), ("toe",), ()):
            np.savez_compressed(file, **{k: v for k, v in job.items() if k not in gone})
            subprocess.run([sys.executable, "-W", "ignore", str(script), str(file)], env=env, check=True, capture_output=True)
            with np.load(file) as got:
                assert set(got.files) == set(job) and all(np.array_equal(got[k], job[k]) for k in job), f"the command loses something, without {gone}"
        shutil.copy(file, pathlib.Path(d) / "job")
        bare = [sys.executable, str(script), str(pathlib.Path(d) / "job")]
        assert subprocess.run(bare, env=env, capture_output=True).returncode, "a name without .npz passes"


def main(seed):
    fell = [check(*G.poses(*legs(seed, stance))) for stance in ("", "ahead", "wide")]
    print(f"seed {seed}: ok, fronts fall by up to", *(f"{x * 100:.1f}" for x in fell), "cm")


def check(P, F):
    """how far the front falls"""
    shod = S.in_shoes(P)
    assert (shod[:, 2] >= P[2][:, 2] - 1e-9).all() and (shod[:, 2] > P[2][:, 2] + .01).sum() > 20, "the shoes are not on"
    U = shoe.pair(shod, free=True)["upper"]["V"].reshape(2, 61, 41, 3)[:, 32:55, 10:31].reshape(-1, 3)      # the shoes' fronts, away from their edges
    at = (np.linalg.norm(shod[:, None, :2] - U[None, :, :2], axis=2) + 9 * (np.abs(P[1][:, None, 2]) > 1e-9)).argmin(0)
    off = np.quantile(np.abs(shod[at, 2] - U[:, 2]), .8)
    assert off < .008, f"the ground is {off * 100:.1f} cm off the photo's shoe"
    low = P[1][:, 2] < G.CUT - 1e-9
    tall = np.max([G.height(P[2][low, :2], x["V"], x["F"]) for x in shoe.pair(P[2], free=True).values()], 0)
    rose = (shod - P[1])[low, 2] - (1 - P[1][low, 2] / G.CUT) * tall
    assert rose.min() > -.002, f"the ground stays {-rose.min() * 100:.1f} cm under the photo's shoe"
    leg = ~low
    assert np.array_equal(shod[leg], P[2][leg]), "the legs moved"
    P = np.stack([P[0], P[1], shod])
    stand = S.standing(P)
    assert np.allclose(stand[leg], P[0][leg]), "the legs do not wait lifted"
    under = P[1][:, 2] < G.CUT - 1e-9
    assert np.allclose((stand - P[0])[under, 2], (shod - P[1])[under, 2]), "the ankle over the standing shoe has another height"
    ground = np.abs(P[1][:, 2]) < 1e-9
    assert np.allclose(stand[ground, 2], shod[ground, 2]) and stand[ground, 2].max() > .09, "the shoes do not stand there yet"
    tube = np.nonzero((P[1][:, 2] < G.CUT - 1e-9) & (stand[:, 2] > S.UNDER + 1e-6))[0]
    ring = P[0][np.abs(P[1][:, 2] - G.CUT) < 1e-9][:, :2]
    out = np.linalg.norm(stand[tube, None, :2] - ring[None], axis=2).min(1)
    assert len(tube) > 20 and out.max() < 1e-6, f"above the hem the ankle is {out.max() * 100:.1f} cm wider than the leg"
    toe = S.toes_down(P, stand)
    fell = stand[:, 2] - toe[:, 2]
    assert np.array_equal(toe[:, :2], stand[:, :2]) and (fell >= 0).all() and (toe[:, 2] >= 0).all(), "the toe goes up or into the ground"
    most = []
    for side in (1, -1):
        edge = np.abs(P[1][:, 2] - G.CUT) < 1e-9
        back = stand[:, 1] - P[1][edge & (P[1][:, 0] * side > 0), 1].mean()      # behind the middle of this side's ankle
        mine = stand[:, 0] * side > 0
        assert (fell[mine & (back >= S.FROM)] == 0).all(), "the heel moved"
        should = np.where(under & (back < -.0316), np.minimum(.6 * (-.0316 - back), .85 * stand[:, 2]), 0)
        assert np.allclose(fell[mine], should[mine]), "the front does not fall away as steeply as it should"
        top = mine & ground & (stand[:, 2] > .07) & (back < -.065)
        assert top.sum() > 5 and (fell[top] > .015).all(), "the front has not dropped"
        most.append(fell[mine].max())
    assert abs(most[0] - most[1]) < .012, f"one foot's front falls {most[0] * 100:.1f} cm, the other's {most[1] * 100:.1f}"
    J = {"poses": P.astype(np.float32), "BF": F}
    once = S.add(dict(J))
    half = S.add({**J, "shod": once["shod"]})
    twice = S.add(dict(once))
    assert set(once) == set(half) == {"poses", "BF", "shod", "toe"}, "a job went without one of the two poses"
    mark = once["shod"] + np.float32(.001)
    assert np.array_equal(S.add({**J, "shod": mark})["shod"], mark), "a pose that was there was made anew"
    command(once)
    assert all(np.array_equal(once[k], twice[k]) and np.array_equal(once[k], half[k]) for k in once)
    return fell.max()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
