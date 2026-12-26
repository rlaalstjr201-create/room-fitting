"""nedo_cloth.run, the steps of a run, with NeDO only played (its solver moves every point as told, on the processor).
  (1) every step is given once, with the body where it is before and after it and the band where its path has it
  (2) how far the cloth still goes is counted from just half a second before the end; the film has five pictures a second
  (3) a cloth that is no number any more is reported, whenever it happens
Planted faults that must fail: FAULT=still (the last body not kept), end (only looked at with the film), whole (counted from the start), held (the path
not followed), poster (each picture the first one). NeDO itself, and our fabric in it, are held against the textbook on a GPU.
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
            "poster": ("film.append(state.positions.clone())", "film.append(x)"), "held": ("held is None or pin_path is None", "True")} 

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


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    module = played()
    for k in range(30):
        r = np.random.default_rng((seed, k))
        check((seed, k), r, module, [8.0, 1.03, .3][k % 3] if k < 6 else r.uniform(.1, 3), k % 2)
    print("ok 30 runs, step by step")
