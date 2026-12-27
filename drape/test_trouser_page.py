"""trouser_page.py with the shoes and the page itself only played, on random numbers.
  (1) the foot is drawn in towards its own ankle below 24 cm and nothing above it moves; the other foot does not matter
  (2) what export_viewer.py is given lies where it is told, without a drive's colon, and is the worn cloth, not the job's; the picture's rows count from below
  (3) the seams are drawn as the solver bent them
  (4) a page that was not made is an error with what was said
Planted faults that must fail: FAULT=out (the foot drawn outwards), flat (rows counted from above), job (the cloth as it was sewn), drive (whole paths), quiet
(no error), bare (the body not raised by its soles), wavy (the seams smoothed again). Run: python drape/test_trouser_page.py <seed>"""
import contextlib
import io
import os
import pathlib
import sys
import tempfile
import types
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import trouser_page as T

FAULTS = {"out": ("(ankle - B[m, :2])", "(B[m, :2] - ankle)"), "flat": ("* [1, -1] + [0, 1]", ""), "job": ('V=w["V"].astype(float)', 'V=J["V"].astype(float)'),
          "drive": ("os.path.relpath(p, ROOT)", "str(p)"),
          "wavy": ('SEAM_RELAX="0"', 'SEAM_RELAX="1"'), "quiet": ("if done.returncode:", "if False:"), "bare": ("SOLE - d[", "0 - d[")}
if FAULT:
    text = pathlib.Path(T.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), T.__file__, "exec"), T.__dict__)


def feet(seed, r):
    n = 4000
    B = np.c_[r.choice([-1, 1], n) * r.uniform(.02, .2, n), r.uniform(-.1, .15, n), r.uniform(0, .6, n)]
    C = T.foot_inside(B)
    low = B[:, 2] < .24
    assert np.array_equal(C[~low], B[~low]) and np.array_equal(C[:, 2], B[:, 2]), (seed, "moved above the ankle, or up or down")
    for side in (1, -1):
        m = side * B[:, 0] > 0
        ankle = B[m & (np.abs(B[:, 2] - .2) < .02), :2].mean(0)
        far = [np.linalg.norm(P[m & (B[:, 2] < .09), :2] - ankle, axis=1) for P in (B, C)]
        assert np.allclose(far[1], .2 * far[0]), (seed, "the foot is not drawn in")


def ball():
    import trimesh
    s = trimesh.creation.icosphere(4)
    return s.vertices * [.2, .1, .8] + [0, 0, 5], np.asarray(s.faces)


def page(seed, r, d):
    V, F = ball()
    n = len(V)
    worn, uv = r.random((n, 3)), r.random((n, 2))
    (d / "body").mkdir(exist_ok=True)
    np.savez(d / "body" / "fitted.npz", V=V, F=F, lab=np.zeros(n, int))
    np.savez(d / "j.npz", V=V, F=F, UV=uv, pid=np.zeros(n, int), sew=np.zeros((0, 2), int), poses=np.zeros((3, 4, 3)))
    np.savez(d / "j_mesh.npz", names=np.array(["a"]))
    np.savez(d / "j_uv.npz", uv=uv, thick=worn)
    np.savez(d / "w.npz", V=worn)
    code, seen = int(r.integers(2)), []

    def play(line, cwd, env, **_):
        assert env["SEAM_RELAX"] == "0" and env["SMOOTH"] == "1", (seed, "the pressed seams are smoothed, or nothing is")
        assert env["EDGE_MM"] == str(T.EDGE_MM) and env["HANDED"] == "on", (seed, "the edge's thickness, or what was set outside")
        given = [str(a) for a in line[2:]]
        cloth, name, look = given[2].split(":", 2)
        tex, places = look.removeprefix("tex=").split(";")
        with np.load(cwd / cloth) as a, np.load(cwd / places) as b, np.load(cwd / given[1]) as c:
            assert np.allclose(a["V"], worn) and np.allclose(b["uv"], np.c_[uv[:, 0], 1 - uv[:, 1]]) and "thick" in b.files, (seed, "the cloth or its picture")
            assert np.isclose(c["V"][:n, 2].min(), T.SOLE, atol=.01) and len(c["V"]) == len(c["lab"]) > n and c["V"][:, 2].min() > 0, (seed, "the body")
        assert (cwd / tex).resolve() == (d / "j_tex.png").resolve() and len(given) == 6, (seed, given)
        assert all((cwd / g.split(":")[0]).exists() for g in given[3:]), (seed, "a shoe is missing")
        seen.append(1)
        return types.SimpleNamespace(returncode=code, stdout="what went wrong", stderr="")
    shoes = {k: dict(V=V, F=F) for k in ("upper", "sole", "laces")}
    ended = None
    outside = mock.patch.dict(os.environ, SEAM_RELAX="1", HANDED="on")
    with outside, mock.patch.object(T.shoe, "pair", lambda B: shoes), mock.patch.object(T.subprocess, "run", play), contextlib.redirect_stdout(io.StringIO()):
        try:
            T.main(*(str(d / f) for f in ("j.npz", "w.npz", "body", "out.html")))
        except SystemExit as e:
            ended = str(e)
    assert seen and (ended is None) == (code == 0) and (ended is None or "what went wrong" in ended), (seed, "how it ended", code, ended)


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with tempfile.TemporaryDirectory(dir=T.ROOT / "drape") as folder:
        for k in range(8):
            feet((start, k), np.random.default_rng((start, k)))
            page((start, k), np.random.default_rng((start, k)), pathlib.Path(folder))
    print("ok 8 pages")
