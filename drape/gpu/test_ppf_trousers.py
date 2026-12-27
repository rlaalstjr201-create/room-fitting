"""ppf_trousers.py and ppf_scene.py on random strips of cloth, with the solver itself (frontend.App) only played: it keeps what it is told, holds its points in
an order of its own, and ends as the case wants.
  (1) what the solver blends point by point is the bending and the weight that were asked for, also where all of them are the same
  (2) sewn: slippery, weightless, seam to seam, above the ground, round the straight legs; the film ends where the cloth does
  (3) settled: heavy, with the fabric's friction, on the body as it stands in shoes; the hem weighs double and bends 8 times as stiffly in all, the
      ankle's cloth is soft; the worn cloth starts it, and it goes on while it still moves
  (4) nothing wrong ends as done: a seam left open, one closed on the body, a run cut short, points that are no numbers, cloth that never rests, a solver
      that gives nothing back; what there is of it is written all the same
Planted faults that must fail: see FAULTS. The solver itself is held against the textbook by ppf_tests.py. python drape/gpu/test_ppf_trousers.py <seed>"""
import json
import os
import pathlib
import sys
import tempfile
import types
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.modules["frontend"] = types.SimpleNamespace(App=None)
FAULT = os.environ.pop("FAULT", "")
import ppf_scene as S
import ppf_trousers as T

FAULTS = {
    "blend": (S, "(times - low)", "(high - times)"),
    "heavy": (S, "two, 2 * par", "two, par"),
    "same": (S, '    for k in ("bend"', '    if high <= low:\n        return\n    for k in ("bend"'),
    "mine": (S, "float)[mine]\n    moved", "float)\n    moved"),
    "pin": (S, "    other.pin()\n", ""),
    "flat": (S, "    cloth.set_uv(list(uv.astype(np.float32)))\n", ""),
    "plain": (S, "        stiffer(cloth, par, times, two)\n", "        pass\n"),
    "float": (S, "-ppf_cloth.G if gravity else 0.", "0."),
    "stitch": (S, '    cloth.stitch("seam")\n', ""),
    "loose": (S, "[1., 1., 0., 0.]", "[1., 0., 0., 0.]"),
    "early": (S, "last < frames - 1", "False"),
    "nan": (S, "not np.isfinite(X).all()", "False"),
    "step": (S, '.set("dt", dt)', ""),
    "rush": (S, 'given.set("inactive-momentum")', "pass"),
    "ends": (S, " + [X])", ")"),
    "eight": (T, "stiff / layers", "stiff"),
    "open": (T, "gap.max() >= OPEN", "False"),
    "wide": (T, "OPEN = .008", "OPEN = .019"),
    "leg": (T, 'len(caught(r["X"], c.sew, legs, BF))', "False"),
    "low": (T, 'float(J["lift"])', "0"),
    "grip": (T, ", friction=SLIP", ""),
    "bare": (T, 'J["poses"][2]', 'J["poses"][0]'),
    "once": (T, "if moving >= ATREST", "if False"),
    "hasty": (T, "MORE = 6", "MORE = 5"),
    "endless": (T, "MORE = 6", "MORE = 7"),
    "key": (T, 'cloth=r["film"]', 'film=r["film"]'),
    "lost": (T, "        if not runs:\n            raise\n", "        raise\n"),
    "film": (T, "    np.savez_compressed(out, **got)", "    if not wrong:\n        np.savez_compressed(out, **got)"),
}
if FAULT:
    module, a, b = FAULTS[FAULT]
    text = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), module.__file__, "exec"), module.__dict__)
FAB = dict(Ew=200, Ef=200, Eb=90, Bw=1e-5, Bf=1e-5, rho=.3, soft=[.3, .5])


class Settings(dict):
    def set(self, key, value=True):
        self[key] = value
        return self


class Thing:
    """a cloth or a body of the solver that remembers what it was told"""
    def __init__(self):
        self.param, self.points, self.uv, self.seams, self.still = Settings(), {}, None, [], False
        self.set_uv, self.stitch = lambda uv: setattr(self, "uv", uv), self.seams.append

    def pin(self):
        self.still = True

    def set_param_spatial(self, key, weight, value):
        assert weight.min() >= 0 and weight.max() <= 1, (key, "outside the blend")
        self.points[key] = (weight, value)

    def at(self, key):
        weight, value = self.points.get(key, (0, 0))
        return self.param[key] * (1 - weight) + value * weight


class Played:
    """App and all it hands out, in one. ends(V, sewn pairs or None, frames) -> the pictures by frame, or None"""
    runs = []

    def __init__(self, ends):
        self.ends, self.tri, self.things, self.param, self.pairs = ends, {}, {}, Settings(), None
        self.asset = types.SimpleNamespace(add=self)
        self.scene = self.session = self.get = self
        self.stitch = lambda name, how: setattr(self, "pairs", how)
        Played.runs.append(self)

    def tri_(self, name, V, F):
        self.tri[name] = (np.array(V, float), F)

    def add(self, name):
        return self.things.setdefault(name, Thing())

    def create(self, *_):
        return self

    def build(self):
        n, m = (len(self.tri[k][0]) for k in ("cloth", "body"))
        order = np.random.default_rng(n).permutation(n + m)
        self._map_by_name = {"cloth": order[:n], "body": order[n:]}
        return self

    def start(self, blocking):
        assert blocking
        self.film = self.ends(self.tri["cloth"][0], self.pairs and self.pairs[0][:, :2], self.param["frames"])

    def vertex(self, frame=None):
        if self.film is None:
            return None
        frame = max(self.film) if frame is None else frame
        out = np.full((sum(map(len, self._map_by_name.values())), 3), 77.)
        out[self._map_by_name["cloth"]] = self.film[frame]
        return out, frame


class Adds:
    """asset.add and scene.add are two things under one name"""
    def __init__(self, app):
        self.tri, self.stitch = app.tri_, lambda name, how: setattr(app, "pairs", how)


def played(ends):
    def create(_):
        app = Played(ends)
        app.asset = types.SimpleNamespace(add=Adds(app))
        return app
    Played.runs = []
    return mock.patch.object(S, "App", types.SimpleNamespace(create=create))


def blended(seed, r):
    n = int(r.integers(2, 60))
    par = {k: float(r.choice([0, r.uniform(1, 9)])) for k in ("bend", "bend-warp", "bend-weft")} | {"density": r.uniform(.1, .5)}
    two = (r.random(n) < .3) * 1.
    times = r.uniform(.1, 9, n) if r.random() < .7 else np.full(n, r.uniform(.1, 9))
    c = Thing()
    c.param.update(par)
    S.stiffer(c, par, times, two)
    for k in ("bend", "bend-warp", "bend-weft"):
        assert np.allclose(c.at(k), par[k] * times), (seed, k, "is not what was asked for")
    assert np.allclose(c.at("density"), par["density"] * (1 + two)), (seed, "the weight")


def job(r, body):
    """a strip of two columns, sewn from two panels of one column of squares; body: three points"""
    y = np.linspace(0, 1, 41)
    one = np.concatenate([np.c_[np.full(41, x), y] for x in (0, .025)])
    a = np.arange(40)
    F = np.r_[np.c_[a, a + 41, a + 42], np.c_[a, a + 42, a + 1]]
    UV = np.r_[one, one + [1, r.uniform(-1, 1)]]
    V = np.c_[np.r_[one[:, 0], one[:, 0] + .025], np.zeros(164), np.tile(one[:, 1], 2)]
    J = dict(V=V, F=np.r_[F, F + 82], UV=UV, sew=np.c_[np.arange(41, 82), np.arange(82, 123)], pid=np.repeat([0, 1], 82), sleeve=np.zeros(160, int),
             shrink=np.zeros(164), back=np.zeros(164, bool))
    J |= {"c_" + k: v for k, v in J.items()}
    poses = np.stack([body + [9, 0, 0], body + [18, 0, 0], body + [27, 0, 0]])
    return dict(J, straight=body, poses=poses, BF=np.array([[0, 1, 2]]), lift=.9, hem=.06)


def pictures(V, X, frames, last):
    """from V to X, there from frame 20 on, creeping 1 mm a frame before that"""
    return {k: X + [0, 0, .001 * max(20 - k, 0)] if k else V for k in range(last + 1)}


def sewing(seed, r, d, fate):
    body = np.array([[.02, .004, 1.395], [.03, .004, 1.395], [.025, .004, 1.41]]) if fate == "leg" else np.array([[5., 5, 0], [6, 5, 0], [5, 6, 0]])

    def ends(V, pairs, frames):
        X = V.copy()
        X[pairs[:, 1]] = X[pairs[:, 0]] + [0, {"open": .009, "leg": .007}.get(fate, 0), 0]
        if fate == "nan":
            X[0] = np.nan      # not at the seam
        return None if fate == "nothing" else pictures(V, X, frames, frames // 2 if fate == "short" else frames - int(r.integers(2)))
    np.savez(d + "/job.npz", **job(r, body))
    with played(ends):
        ended = run(["sew", d + "/job.npz", d + "/fab.json", d + "/sew.npz"])
    assert (ended is None) == (fate == "good"), (seed, "sewn:", fate, ended)
    if fate == "nothing":
        return
    app, = Played.runs
    cloth, other, J = app.things["cloth"], app.things["body"], job(r, body)
    assert np.isclose(app.tri["cloth"][0][:, 2].min(), .9) and np.allclose(app.tri["body"][0], body) and other.still, (seed, "sewn where?")
    assert app.param["gravity"] == [0, 0, 0] and cloth.param["friction"] == other.param["friction"] == T.SLIP, (seed, "sewn how?")
    assert app.param["dt"] == 4e-3 and app.param.get("inactive-momentum"), (seed, "in what steps?")
    assert cloth.seams == ["seam"] and (app.pairs[0][:, :2] == J["c_sew"]).all() and (app.pairs[1] == [1, 1, 0, 0]).all(), (seed, "the seam")
    shape = np.asarray(cloth.uv)
    F = app.tri["cloth"][1]
    long = [np.linalg.norm(np.diff(P[:, [0, 1]], axis=1), axis=2) for P in (shape, app.tri["cloth"][0][F])]
    assert np.allclose(long[0], long[1], atol=1e-5), (seed, "another cut")
    with np.load(d + "/sew.npz") as z:
        assert np.allclose(z["cloth"][-1], z["V"], equal_nan=True) and np.allclose(z["cloth"][0], app.tri["cloth"][0], atol=1e-6), (seed, "the film")
        assert abs(z["V"]).max() < 5 or fate == "nan", (seed, "the body's points taken for the cloth's")


def settling(seed, r, d, fate):
    J = job(r, np.array([[5., 5, 0], [6, 5, 0], [5, 6, 0]]))
    worn = J["V"] + [0, .3, 0]
    np.savez(d + "/job.npz", **J)
    np.savez(d + "/worn.npz", V=worn)
    calm = 9 if fate == "restless" else int(r.integers(3, 8))      # the rest in which it stands still: the seventh is the last

    def ends(V, pairs, frames):
        turn = len(Played.runs)
        film = pictures(V, V, frames, frames // 2 if fate == "short" and turn == 2 else frames)
        if turn < calm:
            film = {k: P + [0, 0, .001 * (max(film) - k)] for k, P in film.items()}      # to V in the end
        if fate == "nan" and turn == 2:
            film[frames] = V * np.nan
        return None if fate == "nothing" and turn == 2 else film
    with played(ends):
        ended = run(["settle", d + "/job.npz", d + "/fab.json", d + "/settle.npz", d + "/worn.npz"])
    assert (ended is None) == (fate not in ("short", "nan", "nothing", "restless")), (seed, "settled:", fate, ended)
    went = len(Played.runs)
    assert went == (2 if fate in ("short", "nan", "nothing") else min(calm, 7)), (seed, fate, "went on", went, "times")
    with np.load(d + "/settle.npz") as z:
        assert fate == "nan" or np.allclose(z["V"], worn, atol=1e-6), (seed, "it ends elsewhere")
        assert np.allclose(z["film"][-1], app_end(z, J), atol=1e-6, equal_nan=True) and np.allclose(z["body"], J["poses"][2]), (seed, "the film or the body")
    given(seed, Played.runs[0], J)


def app_end(z, J):
    """the welded points of what was written"""
    m = T.Cloth(J, "")
    out = np.zeros((m.inv.max() + 1, 3))
    out[m.inv] = z["V"]
    return out


def given(seed, app, J):
    cloth, par = app.things["cloth"], T.ppf_cloth.params(FAB)
    assert np.allclose(app.param["gravity"], [0, 0, -T.ppf_cloth.G]) and cloth.param["friction"] == par["friction"], (seed, "settled how?")
    assert app.param["dt"] == 1e-2 and "inactive-momentum" not in app.param, (seed, "in what steps?")
    assert np.allclose(app.tri["body"][0], J["poses"][2]) and app.things["body"].still and app.pairs is None, (seed, "settled on what?")
    up = app.tri["cloth"][0][:, 2]
    hem, low, high = up < .055, (up > .07) & (up < .27), up > .33
    assert np.allclose(cloth.at("density"), par["density"] * (1 + hem)), (seed, "the hem's weight")
    for k in ("bend", "bend-warp", "bend-weft"):
        if par[k] > 0:
            times = cloth.at(k) / par[k]      # per weight: 8 times .5 in all is 2 on twice the weight
            assert np.allclose(times[hem], 2) and np.allclose(times[low], .5) and np.allclose(times[high], 1), (seed, "the hem or the soft cloth")


def run(argv):
    pathlib.Path(argv[3]).unlink(missing_ok=True)      # the case before must not stand in for this one
    try:
        with open(os.devnull, "w") as quiet, mock.patch.object(sys, "stdout", quiet):
            T.main(*argv)
    except SystemExit as e:
        return e
    return None


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    T.ppf_cloth.patched = lambda: None
    for n in range(40):
        blended((start, n), np.random.default_rng((start, n)))
    with tempfile.TemporaryDirectory() as folder:
        pathlib.Path(folder, "fab.json").write_text(json.dumps(FAB), encoding="utf-8")
        for n, ending in enumerate(["good", "open", "leg", "short", "nan", "nothing", "good", "restless"]):
            sewing((start, n), np.random.default_rng((start, 100 + n)), folder, ending) if ending != "restless" else None
            settling((start, n), np.random.default_rng((start, 200 + n)), folder, ending)
    print("ok 8 strips sewn and brought to rest, or not")
