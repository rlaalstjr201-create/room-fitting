"""pose_legs.py: python drape/test_pose_legs.py [seed]     a made-up body, stood twice at random gaps and toes through main() and read back:
(1) the knees, the ankles and the toes are where asked, measured here by another road (the skin at a height, the heel and the tip of the foot);
(2) on both sides: the foot stands on the floor as level as it was, knee and ankle are as far forward as in the model's rest (5 mm);
(3) above the hips nothing moves, and the same body given as the model's rest comes out the same;
    the triangles and parts are the body's own, the settings are copied;
(4) refused, with nothing written: a stance no legs can take, feet or thighs in each other, legs that
    were posed before, a setting Anny does not know, the run's own folder.
(5) runs/model160 stood as the first jeans' model is runs/model160bow5, to half a millimetre.
Each of FAULTS planted in the file's own text must be caught: half of them with an even seed, half with an odd one."""
import json
import os
import pathlib
import shutil
import sys
import tempfile
import types

import numpy as np

import pose_legs

RUNS = pathlib.Path(pose_legs.__file__).parent.parent / "runs"
FAULTS = (("[1.0, -1.0, -1.0]", "[1.0, 1.0, -1.0]"), ("- ankle, (self", "- knee, (self"), ("(-1, 1)[i] * np.degrees", "(1, -1)[i] * np.degrees"),
          ("(self.tilt(V) - level) * 20", "(self.tilt(V) - level) * 0"), ("50 * (ahead", "0 * (ahead"), ("- own\n", "- legs.placed(legs.rest)\n"),
          ("legs.placed(legs.stand(knee, ankle, toes))", "legs.stand(knee, ankle, toes)"), ('raise SystemExit("this', 'print("this'),
          ("list(labels).index(k)] = v", "(list(labels) + [k]).index(k) % len(labels)] = v"), ('("fit_params2.json", "proxy.json")', '("fit_params2.json",)'),
          ('d["V"] + legs.placed(legs.stand(knee, ankle, toes)) - own', "legs.placed(legs.stand(knee, ankle, toes))"),
          ('params.get("local_changes", {})', "{}"),
          ("- toes) > 4", "- toes) > 400"), ("x * .5", "x * 0"), ("level = self.tilt(self.rest)", "level = np.zeros(2)"), (".27, .05", ".30, .05"),
          ("legs.check(V,", 'legs.check(V - d["V"] + own,'), ("self.between(V) < -TOUCH", "False"),
          ("nonzero(self.legs &", "nonzero((up < .06) &"), ("os.path.samefile(run, out)", "run == out"))


def body(folder):
    """a body with its settings, as model_body.py leaves them; no joint turned"""
    ph = dict(gender=1.0, african=0.0, asian=1.0, caucasian=0.0, age=2 / 3, cupsize=.5, firmness=.5, muscle=.3, proportions=.5, weight=.35, height=.4)
    lc = {"hip-scale-horiz-incr": 1.0}
    ref = np.load(RUNS / "model176a/fitted.npz")
    legs = pose_legs.Legs(ref["lab"], {"phenotypes": ph, "local_changes": lc})
    R = legs.rest
    H = np.ptp(R[:, 2])
    bump = .012 * np.exp(-((R[:, 2] - R[:, 2].min() - .7 * H) / .04) ** 2)[:, None] * [0, -1, 0]      # what the fit found and the model has not: at the belly
    folder.mkdir()
    np.savez(folder / "fitted.npz", V=legs.placed(legs.turned({})) + bump, F=ref["F"], lab=ref["lab"])
    (folder / "fit_params2.json").write_text(json.dumps({"phenotypes": ph, "local_changes": lc}))
    (folder / "proxy.json").write_text("{}")
    (folder.parent / "rest").mkdir()
    np.savez(folder.parent / "rest/fitted.npz", V=legs.placed(legs.rest) + bump, F=ref["F"], lab=ref["lab"])
    (folder.parent / "rest/fit_params2.json").write_text(json.dumps({"phenotypes": ph, "local_changes": lc}))
    return legs


def broken(folder, out, asked, before):
    """what is wrong with the body in out"""
    a, b = (np.load(f / "fitted.npz") for f in (folder, out))
    A, V, m = a["V"], b["V"], b["lab"] == 0
    knee, ankle, toes = asked
    H, wrong = np.ptp(A[:, 2]), []
    skin = {z: [np.nonzero((abs(A[:, 2] - z * H) < .008) & (np.sign(A[:, 0]) == s) & (abs(A[:, 0]) < .3))[0] for s in (-1, 1)] for z in (.05, .27)}
    middle = lambda P, i: (P[i].min(0) + P[i].max(0)) / 2
    for z, want in ((.27, knee), (.05, ankle)):
        got = (middle(V, skin[z][1]) - middle(V, skin[z][0]))[0] * 100
        wrong += [f"gap at {z}: {got:.1f}, asked {want:.1f}"] if abs(got - want) > 1.5 else []
        rest = before.rest[:, 1] - before.turned({})[m, 1].mean()
        forward = max(abs(V[i, 1].mean() - rest[i].mean()) for i in skin[z])
        wrong += [f"leg went {forward * 100:.1f} cm forward or back at {z}"] if forward > .005 else []
    for s in (-1, 1):
        foot = np.nonzero((A[:, 2] < .03) & (np.sign(A[:, 0]) == s))[0]
        tip, heel = foot[A[foot, 1].argmin()], foot[A[foot, 1].argmax()]
        swing = [s * np.degrees(np.arctan2(*(P[tip] - P[heel])[:2] * [1, -1])) for P in (A, V)]
        own = before.toes(A, (s + 1) // 2)
        wrong += [f"toes turned {swing[1] - swing[0]:.1f}, asked {toes - own:.1f}"] if abs(swing[1] - swing[0] - (toes - own)) > 5 else []
        wrong += [f"sole off the floor or tilted: {np.ptp(V[foot, 2]) * 1000:.0f} mm"] if np.ptp(V[foot, 2]) > np.ptp(A[foot, 2]) + .012 else []
        wrong += ["a foot in the air"] if V[foot, 2].min() > .004 else []
    top = A[:, 2] > .62 * H
    moved = np.linalg.norm((V - A)[top] - (V - A)[top].mean(0), axis=1).max()
    wrong += [f"moved {moved * 1000:.1f} mm above the hips"] if moved > .001 else []
    wrong += ["not over the middle or not on the floor"] if np.abs((V - A)[m, :2].mean(0)).max() > .001 or abs(V[:, 2].min()) > .001 else []
    wrong += ["other triangles or parts"] if not ((a["F"] == b["F"]).all() and (a["lab"] == b["lab"]).all()) else []
    wrong += ["the settings were not copied"] if not all((out / f).exists() for f in ("fit_params2.json", "proxy.json")) else []
    return wrong


def refuses(call, out):
    try:
        call()
    except (SystemExit, ValueError):
        return not out.exists()
    return False


def check(m, tmp, legs, asked, name):
    out = tmp / name
    try:
        m.main(str(tmp / "body"), str(out), *asked)
    except SystemExit as e:
        return [str(e)]
    wrong = broken(tmp / "body", out, asked, legs)
    if wrong:
        return wrong
    m.main(str(tmp / "rest"), str(tmp / (name + "r")), *asked)
    a, b = (np.load(p / "fitted.npz")["V"] for p in (out, tmp / (name + "r")))
    twice = np.linalg.norm(a - b, axis=1).max() * 1000
    if twice > .5:
        return [f"the model's rest stood the same way is {twice:.1f} mm off"]
    m.main(str(RUNS / "model160"), str(tmp / (name + "j")), 24.5, 8.3, 9)
    a, b = (np.load(p / "fitted.npz")["V"] for p in (tmp / (name + "j"), RUNS / "model160bow5"))
    off = np.linalg.norm(a - b, axis=1).max() * 1000
    return [f"the first jeans' body comes out {off:.1f} mm off"] if off > .5 else []


def refusals(m, tmp, name):
    odd = tmp / f"odd_{name}"
    odd.mkdir()
    p = json.loads((tmp / "body/fit_params2.json").read_text())
    first = pose_legs.anny.Anny(phenotypes="all").phenotype_labels[0]
    p["phenotypes"]["hieght"] = p["phenotypes"][first]      # taken for the first one it would change nothing
    (odd / "fit_params2.json").write_text(json.dumps(p))
    (odd / "fitted.npz").write_bytes((tmp / "body/fitted.npz").read_bytes())
    out = tmp / f"no_{name}"
    body, stood = tmp / "body", tmp / "sound0"
    for why, run, asked in (("knees 90 cm apart", body, (90, 5, 9)), ("toes 100 deg out", body, (27, 20, 100)), ("feet in each other", body, (22, 2, 9)),
                            ("thighs in each other", body, (8, 14, 9)),
                            ("an unknown setting", odd, (24, 9, 9)), ("legs posed before", stood, (24, 9, 9))):
        if not refuses(lambda: m.main(str(run), str(out), *asked), out):
            return [why + ": not refused"]
    before = (body / "fitted.npz").read_bytes()
    try:
        m.main(str(body), str(body / ".." / "body"), 24, 9, 9)
    except (SystemExit, shutil.Error):
        pass
    return [] if (body / "fitted.npz").read_bytes() == before else ["the run was written over"]


def main(seed):
    rng = np.random.default_rng(seed)
    text = pathlib.Path(pose_legs.__file__).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        legs = body(tmp / "body")
        for n in range(2):
            asked = rng.uniform(20, 27), rng.uniform(8, 16), rng.uniform(4, 16)
            wrong = check(pose_legs, tmp, legs, asked, f"sound{n}")
            print("asked", np.round(asked, 1), wrong or "ok", flush=True)
            assert not wrong
        assert not refusals(pose_legs, tmp, "sound")
        for i, (old, new) in list(enumerate(FAULTS))[seed % 2::2]:
            assert text.count(old) == 1, old
            m = types.ModuleType("planted")
            m.__file__ = pose_legs.__file__
            exec(compile(text.replace(old, new), "planted", "exec"), m.__dict__)
            wrong = check(m, tmp, legs, (24.0, 9.0, 12.0), f"f{i}") or refusals(m, tmp, f"f{i}")
            print("planted", new[:40], "->", wrong[:1] or "NOT CAUGHT", flush=True)
            assert wrong, new
    print("ok")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
