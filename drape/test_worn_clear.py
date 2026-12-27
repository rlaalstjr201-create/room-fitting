"""worn_clear.py on a sheet of two sewn panels hung between a body and a shoe, with dents pushed a little into them.
  (1) nothing goes through anything afterwards or comes within .4 mm of the shoes, sides that were sewn stay together, and cloth away
      from the dents is where it was
  (2) what could not be put on or is nowhere, another body's or another cut's, and what would have to be moved far, is refused and nothing is written
Planted faults that must fail: FAULT=left (nothing moved), shoeless (not looked at), soleless (the sole not), close (no air at the shoes), lifted (the shoes
of another moment), plain (the laces left out), torn (each panel on its own), bad (what went wrong not looked at), nan (nor cloth that is nowhere), aside (nor
whose body it is), cut (nor whose cloth), far (moved any distance). python drape/test_worn_clear.py <seed>
"""
import contextlib
import io
import os
import pathlib
import sys
import tempfile
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import worn_clear as W
from body_cross import crossings
from garment_steps import Cloth

FAULTS = {"left": ("untangle(after, cloth.Fw, B, F)", "after"), "bad": ('if str(given.get("bad")) != "None":', "if False:"),
          "shoeless": ("in solids:", "in solids[:1]:"),
          "soleless": ('(shoes["sole"], shoes["upper"])', '(shoes["upper"],)'), "close": ("AIR *", "0 *"),
          "lifted": ('shoe.pair(J["poses"][2]', 'shoe.pair(J["poses"][0]'), "plain": ("whole=True", "whole=False"),
          "torn": ("return after[cloth.inv],", "return V + (after - before)[cloth.inv] * (cloth.pid > 0)[:, None],"),
          "nan": ('if not np.isfinite(given["V"]).all():', "if False:"), "aside": ("atol=1e-3", "atol=1"),
          "cut": ('given["V"].shape != J["V"].shape or', ""), "far": ("if moved > FURTHER:", "if False:")}
if FAULT:
    text = pathlib.Path(W.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), W.__file__, "exec"), W.__dict__)
N, STEP = 21, .01


def grid(n, m):
    i = np.arange(n * m).reshape(n, m)
    a, b, c, d = (x.ravel() for x in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    x, y = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    return np.c_[x.ravel(), y.ravel()] * STEP, np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def job():
    UV, F = grid(N, N)
    n, i = len(UV), np.arange(N)
    return dict(V=np.zeros((2 * n, 3)), F=np.r_[F, F + n], UV=np.r_[UV, UV + [1, 0]], sew=np.c_[(N - 1) * N + i, n + i], pid=np.repeat([0, 1], n),
                sleeve=np.zeros(2 * len(F), bool), shrink=np.zeros(2 * n), back=np.zeros(2 * n, bool))


def hung(r, deep):
    """(where the panels hang; the walls beside them, a body and a shoe): the two cross,
    as a shoe stands out from the leg in it, and some spots go `deep` through the one that stands out there"""
    UV, _ = grid(N, N)
    flat = np.r_[UV, UV + [(N - 1) * STEP, 0]]
    V = np.c_[flat[:, 0], np.full(len(flat), -.003), flat[:, 1]]
    dents = r.uniform([.04, .04], [.36, .16], (r.integers(1, 4), 2))
    dents[0, 0] = .2      # one of them on the seam
    for at in dents:
        V[:, 1] += (.003 + deep + .002 * abs(at[0] - .2) / .2) * np.exp(-((flat - at) ** 2).sum(1) / .012 ** 2)
    wall, F = grid(24, 13)
    wall = np.c_[wall[:, 0] * 2 - .03, np.zeros(len(wall)), wall[:, 1] * 2 - .02]
    return V, dict(V=wall, F=F), dict(V=wall + wall[:, :1] * [0, -.01, 0] + [0, .002, 0], F=F), np.linalg.norm(flat[:, None] - dents, axis=2).min(1)


def check(seed, d):
    r = np.random.default_rng(seed)
    V, body, shoe, far = hung(r, r.uniform(.0008, .003))
    J = dict(job(), poses=body["V"] + np.array([2, 1, 0.])[:, None, None])
    np.savez(d + "/job.npz", **J)
    out = pathlib.Path(d, "out.npz")
    sole = dict(V=body["V"] - body["V"][:, 2:] * [0, .012, 0] + [0, .0005, 0], F=body["F"])

    def pair(B, whole=False):
        assert whole and np.allclose(B, body["V"]), (seed, "not the shoes as the cloth stands on them")
        return dict(sole=sole, upper=shoe)
    for bad, deep in (("None", None), ("torn", None), ("None", .03), ("nowhere", None), ("aside", None), ("another", None)):
        out.unlink(missing_ok=True)
        given = V if deep is None else hung(np.random.default_rng(seed), deep)[0]
        said = dict(bad=bad) if bad == "torn" or bad == "None" and seed[1] % 2 else {}      # the solver's settling leaves no "bad"
        given = given * np.where(np.arange(len(given)) == 7, np.nan, 1)[:, None] if bad == "nowhere" else given[bad == "another":]
        np.savez(d + "/worn.npz", V=given, body=body["V"] + .03 * (bad == "aside"), BF=body["F"], **said)
        why = None
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(W.shoe, "pair", pair):
            try:
                W.main(d + "/job.npz", d + "/worn.npz", str(out))
            except SystemExit as e:
                why = str(e)
        if bad != "None" or deep:
            assert why and not out.exists(), (seed, bad, deep, "was taken")
            continue
        assert why is None, (seed, why)
        with np.load(out) as z:
            got = z["V"].astype(float)
        c = Cloth(J, "")
        assert np.allclose(got[J["sew"][:, 0]], got[J["sew"][:, 1]]), (seed, "the seam came open")
        X = c.weld(got)
        for what, w in dict(body=body, sole=sole, shoe=shoe).items():
            nearer = w["V"] - [0, .0004 * (what != "body"), 0]      # there is air at the shoes
            assert not len(crossings(np.r_[X, nearer], np.r_[c.Fw, w["F"] + len(X)])[0]), (seed, "still through something", what)
        assert np.allclose(got[far > .08], V[far > .08], atol=1e-6), (seed, "cloth far from the dents was moved")
        met = [len(crossings(np.r_[c.weld(V), w["V"]], np.r_[c.Fw, w["F"] + len(X)])[0]) for w in (body, shoe)]
        assert sum(met), (seed, "the test's own cloth went through nothing")


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with tempfile.TemporaryDirectory() as folder:
        for k in range(6):
            check((start, k), folder)
    print("ok 6 sheets")
