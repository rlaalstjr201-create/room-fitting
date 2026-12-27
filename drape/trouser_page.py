"""A worn pair of trousers as a page: the body with its arms down, its feet in shoes, the cloth with its picture on.
  python drape/trouser_page.py <job.npz> <worn.npz> <body with its arms down> <page.html>      <job>_mesh.npz, _tex.png and _uv.npz lie beside the job"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import shoe
import trouser_trim
from shod_body import SOLE
from smooth_body import loop_closed

ROOT = Path(__file__).resolve().parent.parent
EDGE_MM = 3      # a folded edge is so thick
LOOKS = {"upper": "shoes:0.075,0.034,0.024", "sole": "sole:0.035,0.022,0.016", "laces": "laces:0.03,0.02,0.015"}      # brown leather


def foot_inside(B):
    """the bare foot drawn in, so that nothing of it comes through its shoe: only for the picture"""
    B, up = B.copy(), B[:, 2].copy()
    for side in (1, -1):
        leg = side * B[:, 0] > 0
        m = leg & (up < .24)
        ankle = B[leg & (np.abs(up - .20) < .02), :2].mean(0)
        share = np.clip((.24 - up[m]) / .05, 0, 1) * .45 + np.clip((.13 - up[m]) / .03, 0, 1) * .35
        B[m, :2] += share[:, None] * (ankle - B[m, :2])
    return B


def body(folder):
    """standing on its soles, its skin made finer as the tops' bodies are"""
    with np.load(os.path.join(folder, "fitted.npz")) as d:
        V, F, lab = d["V"] + [0, 0, SOLE - d["V"][:, 2].min()], d["F"].astype(int), d["lab"]
    V, F, ends = loop_closed(foot_inside(V), F)
    return dict(V=V, F=F, lab=np.r_[lab, lab[ends[:, 0]]])


def parts(job, worn, folder, to):
    """writes what export_viewer.py reads -> its arguments"""
    stem = job[:-4]
    with np.load(job) as J, np.load(stem + "_mesh.npz") as m, np.load(worn) as w, np.load(stem + "_uv.npz") as t:
        np.savez(to / "cloth.npz", V=w["V"].astype(float), F=J["F"], UV=J["UV"], pid=J["pid"], names=m["names"], sew=J["sew"])
        places, tex, tapes = dict(t, uv=t["uv"] * [1, -1] + [0, 1]), stem + "_tex.png", None      # a page counts a picture's rows from below
        if "layout" in t:
            V, tex = w["V"].astype(float), to / "tex.png"
            with Image.open(stem + "_tex.png") as im:
                picture, bumps, places["thick"], tapes = trouser_trim.dressed(J, V, t, np.asarray(im.convert("RGB")).astype(float))
            Image.fromarray(picture).save(tex)
            Image.fromarray(bumps).save(to / "tex_n.png", compress_level=1)
        np.savez(to / "uv.npz", **places)
        shoes = shoe.pair(J["poses"][2].astype(float))
    np.savez(to / "body.npz", **body(folder))
    for k, x in shoes.items():
        np.savez(to / f"{k}.npz", **x)
    files = {k: to / f"{k}.npz" for k in ("body", "cloth", "uv", *shoes)} | {"tex": tex, "tapes": to / "tapes.npz"}
    at = {k: os.path.relpath(p, ROOT).replace("\\", "/") for k, p in files.items()}
    more = []
    if tapes:
        np.savez(to / "tapes.npz", V=tapes[0], F=tapes[1])
        more = [f"{at['tapes']}:tapes:" + ",".join(f"{c:.4f}" for c in tapes[2] ** 2.2)]
    return [at["body"], f"{at['cloth']}:trousers:tex={at['tex']};{at['uv']}", *(f"{at[k]}:{LOOKS[k]}" for k in shoes), *more]


def main(job, worn, folder, page):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(job)) as d:      # not elsewhere: export_viewer.py takes the colon of a drive for its own
        given = parts(job, worn, folder, Path(d))
        env = dict(os.environ, SMOOTH="1", SEAM_RELAX="0", EDGE_MM=str(EDGE_MM))      # the solver bent its seams: smoothed again, a pressed one is wavy
        done = subprocess.run([sys.executable, "drape/export_viewer.py", page, *given], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit("trouser_page: no page was made\n" + (done.stdout + done.stderr)[-1500:])
    print("page", page)


if __name__ == "__main__":
    main(*(os.path.abspath(a) for a in sys.argv[1:]))
