"""nedo_wear.py without a GPU, on two made-up panels sewn at one side: what it hands to the solver.
  (1) hem_layers.py: the hem's points count two layers and bend 8 times as stiffly, a seam's point as its stiffer side; over the ankle the cloth is as
      soft as asked, whatever height the panel is drawn at
  (2) the waist is worn as high as the job says, wherever sewing left it, and only the band's points are held
  (3) main gives the solver that cloth, that band and that friction, and writes down where the solver left it, unwelded
Planted faults that must fail: FAULT=once (the hem 2 times as stiff), all (soft cloth all over), drawn (heights not from the panel's own hem), floor
(the lifted ground forgotten), loose (nothing held), welded (written welded), crossed (stiff and layers exchanged), few (one iteration), quiet (what went
wrong not written), lying (the body saved is not the one worn), first (the film's first picture taken for the sewn cloth), rough (another friction),
still (the hoist forgotten), stands (the body not shaken), coarse (the sewn cloth's welded points taken for its
own). python drape/gpu/test_nedo_wear.py <seed>"""
import json
import os
import pathlib
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
FAULT = os.environ.pop("FAULT", "")
import hem_layers
import nedo_wear as W

if FAULT:
    a, b = {"once": ("layers ** 3", "layers"), "all": ("[soft[1], 1]", "[soft[1], soft[1]]"),
            "drawn": ("return m.UV[:, 1] - low, top - low", "return m.UV[:, 1], top"),
            "floor": (' - float(J["lift"]))', ")"), "loose": ("] = True\n    edge", "] = False\n    edge"), "still": (', fab.get("hoist", 0))', ")"),
            "stands": ("motion.body(J, shake)", "motion.body(J, 0 * shake)"), "coarse": ("X[coarse.inv]", "X"),
            "crossed": ("stiff=stiff, layers=layers", "stiff=layers, layers=stiff"), "few": ("iterations=int(iterations)", "iterations=1"),
            "quiet": ('bad=str(r["bad"])', "bad=None"), "lying": ('J["poses"][2]', 'J["poses"][1]'), "first": ("film[-1]", "film[0]"),
            "rough": ('"friction", .05', '"friction", .5'), "welded": ('r["X"][m.inv]', 'r["X"]')}[FAULT]
    module = hem_layers if FAULT in ("once", "all", "drawn") else W
    text = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), module.__file__, "exec"), module.__dict__)
    W.above_hem, W.bending = hem_layers.above_hem, hem_layers.bending


def cloth(r):
    """two panels of 5 by 101 points, drawn at two heights, the last column of the first sewn to the first of the second"""
    x, y = np.meshgrid(np.arange(5) * .01, np.linspace(0, 1, 101), indexing="ij")
    one = np.c_[x.ravel(), y.ravel()]
    UV = np.r_[one + [0, r.uniform(-1, 1)], one + [1, r.uniform(-1, 1)]]
    n = len(one)
    inv = np.arange(2 * n)
    inv[n:n + 101] = np.arange(n - 101, n)
    inv = np.unique(inv, return_inverse=True)[1]
    return types.SimpleNamespace(UV=UV, pid=np.repeat([0, 1], n), inv=inv, up=np.r_[one, one][:, 1], Fw=np.array([[0, 1, 2]]), uv=np.zeros((1, 3, 2)))


def check(seed, r):
    m = cloth(r)
    points, hem = m.inv.max() + 1, r.uniform(.012, .04)
    height = np.zeros(points)
    height[m.inv] = m.up
    soft = [r.uniform(.1, .4), r.uniform(.05, .5)]
    stiff, layers = W.bending(m, soft, hem)
    assert (layers == np.where(height < hem - 1e-9, 2, 1)).all(), (seed, "layers")
    want = np.where(height < soft[0] - .02, soft[1], np.where(height > soft[0] + .02, 1, np.nan)) * layers ** 3
    far = np.isfinite(want)
    assert np.allclose(stiff[far], want[far]), (seed, "bending")
    assert np.allclose(W.bending(m, None, hem)[0], layers ** 3), (seed, "bending without soft cloth")
    lift, fell, worn = r.uniform(.8, 1.1), r.uniform(0, .05), r.uniform(.8, 1.1)
    X = np.c_[r.normal(size=(points, 2)), height - fell + lift]
    J = dict(held=m.up > .97, lift=lift, worn=worn)
    held, higher = W.waist(J, X, m)
    assert abs(X[height > .9999, 2].mean() - lift + higher - worn) < 1e-9, (seed, "worn at another height")
    assert (held == (height > .97)).all(), (seed, "held")
    whole(seed, r, m, X, dict(J, hem=hem, body=0, BF=np.zeros((1, 3), int), poses=np.arange(3.)[:, None, None] + np.zeros((3, 4, 3))), soft)


def whole(seed, r, m, X, J, soft):
    """main with the parts before and after it played"""
    given, end = {}, r.normal(size=X.shape)

    def solve(tag, V, F, uv, seconds, fab, body, BF, **k):
        given.update(k, V=V, seconds=seconds, uv=uv, F=F, body=body)
        return dict(X=end, film=np.zeros((2, 3)), moved=0., bad="torn", seconds=1)

    fab = dict(soft=soft, shake=r.uniform(-.03, .03, 3).tolist(), hoist=.05, friction=.07)
    fab = {k: v for k, v in fab.items() if r.random() < .7}      # each of them may be left out
    shake, soft = fab.get("shake", [0, 0, 0]), fab.get("soft")
    real, sys.modules["nedo_cloth"] = (W.sewn, W.motion.body), types.SimpleNamespace(solve=solve)
    body = r.normal(size=(50, 3))
    W.sewn, W.motion.body = lambda *a: (X, m), lambda job, s: (body, given.update(body_shake=s), ["moves"], body + [0, 0, .01])
    try:
        with tempfile.TemporaryDirectory() as d:
            np.savez(d + "/job.npz", **J)
            np.savez(d + "/film.npz", cloth=np.zeros((1, 2, 3)))
            pathlib.Path(d, "fab.json").write_text(json.dumps(fab), encoding="utf-8")
            try:
                W.main(d + "/job.npz", d + "/film.npz", d + "/fab.json", d + "/out.npz")
            except SystemExit as e:
                assert e.code == 1
            else:
                raise AssertionError((seed, "a torn cloth passed for a good one"))
            with np.load(d + "/out.npz") as z:
                assert z["V"].shape == (len(m.UV), 3) and np.allclose(z["V"], end[m.inv], atol=1e-6), (seed, "written otherwise")
                assert str(z["bad"]) == "torn" and (z["body"] == 2).all() and (z["F"] == m.Fw).all(), (seed, "what went wrong, or the body worn")
    finally:
        W.sewn, W.motion.body = real
        del sys.modules["nedo_cloth"]
    assert np.allclose(given["body_shake"], shake), (seed, "the body is not shaken as the band is")
    stiff, layers = W.bending(m, soft, J["hem"])
    assert (given["stiff"] == stiff).all() and (given["layers"] == layers).all() and given["iterations"] == 20, (seed, "stiffness, layers or iterations")
    assert given["uv"] is m.uv and given["F"] is m.Fw and given["body"] is body, (seed, "another cloth or body")
    when = W.motion.SHAKEN[0] + .13
    calm = given["pin_path"](W.motion.SHAKEN[0])
    low = given["pin_path"](W.motion.DOWN[1])[0]
    assert np.allclose(low - calm[0], [0, 0, -fab.get("hoist", 0)]), (seed, "the hoist")
    assert np.allclose(given["pin_path"](when) - calm, np.array(shake) * W.motion.swing(when)), (seed, "the band is not shaken")
    assert given["friction"] == fab.get("friction", .05) and given["seconds"] == W.motion.END
    assert given["V"] is X and given["moves"] == ["moves"] and given["pin"].sum() == (J["held"][:505].sum() + J["held"][606:].sum())
    down = given["pin_path"](given["seconds"])[0]
    assert np.allclose(down, [0, 0, .01 - J["lift"] + W.waist(J, X, m)[1]]), (seed, "the band goes to", down)


def laid(seed, r):
    """the fine cloth is laid on the film's last picture"""
    real = W.Cloth, W.untangle, W.refine
    W.Cloth = lambda J, pre: types.SimpleNamespace(pre=pre, weld=lambda X: X, inv=np.array([4, 2, 0, 1, 3, 2]), Fw=None)
    W.untangle, W.refine = lambda X, *a: X, lambda X, a, b: X + (a.pre == "c_" and b.pre == "")
    film = r.normal(size=(3, 5, 3))
    X, m = W.sewn(dict(straight=np.zeros(1), BF=np.zeros(1)), film)
    W.Cloth, W.untangle, W.refine = real
    assert m.pre == "" and np.allclose(X, film[-1][[4, 2, 0, 1, 3, 2]] + 1), (seed, "not the sewn cloth, made fine")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for k in range(20):
        check((seed, k), np.random.default_rng((seed, k)))
        laid((seed, k), np.random.default_rng((seed, k)))
    print("ok 20 pairs of panels")
