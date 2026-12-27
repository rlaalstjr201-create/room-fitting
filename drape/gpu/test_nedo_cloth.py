"""nedo_cloth.run, the steps of a run, with NeDO only played (its solver moves every point as told, on the processor).
  (1) every step is given once, with the body where it is before and after it and the band where its path has it
  (2) how far the cloth still goes is counted from just half a second before the end; the film has five pictures a second
  (3) a cloth that is no number any more is reported, whenever it happens
  (4) NeDO's model of the cloth gets, hinge by hinge, our weight, rest angle and grip, by the plain area where layers are sewn together
Planted faults that must fail: FAULT=still (the last body not kept), end (only looked at with the film), whole (counted from the start), held (the path
not followed), poster (each picture the first one), layers (the grip by the
layers' area), loose (no grip told). NeDO itself, and our fabric in it, are held against the textbook on a GPU.
python drape/gpu/test_nedo_cloth.py <seed>"""
import os
import pathlib
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
FAULT = os.environ.pop("FAULT", "")
import nedo_energy

FAULTS = {"still": ("                last = now\n", "                pass\n"), "end": (" or b == n) and not", ") and not"),
          "whole": ("            if b == n - tail:\n", "            if False:\n"),
            "poster": ("film.append(state.positions.clone())", "film.append(x)"), "layers": ("shared, area, fab)", "shared, thick, fab)"),
          "loose": ("shared, area, fab)", "shared, area, {})"), "held": ("held is None or pin_path is None", "True")} 

def played():
    """nedo_cloth.py with stand-ins for all that it takes from NeDO"""
    names = {"collision.topology": ["mesh_topology", "morton_mesh_permutation"], "config": ["inference_weights", "load_checkpoint", "load_config"],
             "model": ["ModelBuilder"], "nn.network": ["LearnedOptimizer"], "solver.solver": ["Solver"], "state": []}
    for name, has in names.items():
        sys.modules["nedo." + name] = types.SimpleNamespace(**dict.fromkeys(has))
    sys.modules["nedo.state"].State = lambda x, v: types.SimpleNamespace(positions=x, frame=0)
    sys.modules["nedo.state"].Control = lambda *a: a
    text = pathlib.Path(HERE, "nedo_cloth.py").read_text(encoding="utf-8").replace('torch.device("cuda")', 'torch.device("cpu")')
    if FAULT:
        assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
        text = text.replace(*FAULTS[FAULT])
    m = types.ModuleType("nedo_cloth")
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(d + "/nedo/energy")
        source = "@wp.func\ndef stretching():\n    pass\n\n\n@wp.func\ndef normal_derivative():\n    pass\n"
        source += "".join(theirs * times for theirs, _, times in nedo_energy.RESTS)
        pathlib.Path(d, "nedo/energy/kernels.py").write_text(source, encoding="utf-8")
        os.environ["NEDO"] = d
        exec(compile(text, "nedo_cloth.py", "exec"), m.__dict__)
    return m


def check(seed, r, m, seconds, breaks):
    n = round(seconds * 300)
    fails = int(r.integers(1, n + 1)) if breaks else n + 1
    given = []

    class Solver:
        def step_many(self, state, controls):
            for c in controls:
                state.frame += 1
                given.append(c)
                go = float("nan") if state.frame >= fails else .001
                state.positions = state.positions + go

    held = torch.zeros((2, 3))
    X, moved, film, bad = m.run(Solver(), torch.zeros((4, 3)), held, lambda t: round(t * 300), lambda t: np.array([0, 0, t]), seconds)
    if breaks:
        assert bad, (seed, "no number any more at step", fails, "of", n, "and nothing said")
        return
    assert bad is None and [c[:2] for c in given] == [(k, k + 1) for k in range(n)], (seed, "the body's steps", len(given), "of", n)
    band = np.array([c[2][0, 1] for c in given])      # up is y in there
    assert np.allclose(band, np.arange(1, n + 1) / 300, atol=1e-5), (seed, "the band's way")
    assert abs(moved - min(n, 150) * .001 * 3 ** .5) < 1e-4, (seed, "still moving", moved, "in", seconds, "s")
    assert np.allclose([f[0, 0] for f in film], .06 * np.arange(n // 60 + 1), atol=1e-4), (seed, "pictures", len(film))


def told(seed, r, m):
    """a square of cloth, half of it layered"""
    n = 5
    X = np.c_[np.stack(np.meshgrid(np.arange(n), np.arange(n)), 2).reshape(-1, 2) * .008, np.zeros(n * n)] + r.normal(0, .0008, (n * n, 1)) * [1, 1, 0]
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    F = np.r_[np.c_[a, a + 1, a + n + 1], np.c_[a, a + n + 1, a + n]]
    at = {}
    for k, t in enumerate(F):
        for i in range(3):
            at.setdefault(tuple(sorted((t[i], t[(i + 1) % 3]))), []).append(k)
    shared, pairs = (np.array(q) for q in zip(*((e, t) for e, t in at.items() if len(t) == 2)))
    fab = dict(Ew=500, Ef=400, Eb=90, Bw=7e-5, Bf=5e-5, rho=.4, grip=r.uniform(.001, .006), firmer=r.uniform(1, 5))
    stiff, layers, pressed = 1 + 7. * (X[:, 1] < .012), 1 + (X[:, 1] < .012), 1.2 * (np.abs(X[:, 0] - .016) < .003)
    cloth = types.SimpleNamespace(bending_indices=torch.as_tensor(np.c_[shared * 0, shared]))
    m.ModelBuilder = lambda *a, **k: types.SimpleNamespace(build=lambda *a, **k: cloth)
    m.mesh_topology = lambda f: (torch.zeros(1), torch.as_tensor(pairs), torch.as_tensor(shared))
    cfg = types.SimpleNamespace(material=None, physics=None, solver=types.SimpleNamespace(filter_rings=1))
    got = m.model(torch.as_tensor(X), torch.as_tensor(F), X[F][:, :, :2], fab, cfg, None, stiff, layers, pressed).bending_weight.numpy()
    E, uv = nedo_energy, X[F][:, :, :2]
    area = E.rest(uv, F)[1]
    want = np.c_[E.hinges(uv, F, pairs, shared, area, 6e-5, stiff), E.rests(F, pairs, shared, pressed), E.grips(uv, F, pairs, shared, area, fab)]
    assert got.shape == want.shape and np.allclose(got, want, rtol=1e-5), (seed, "NeDO is told otherwise")
    assert np.ptp(want, 0)[:3].min() > 0, (seed, "nothing to tell apart")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    module = played()
    for k in range(30):
        r = np.random.default_rng((seed, k))
        told((seed, k), np.random.default_rng((seed, 100 + k)), module)
        check((seed, k), r, module, [8.0, 1.03, .3][k % 3] if k < 6 else r.uniform(.1, 3), k % 2)
    print("ok 30 runs, step by step")
