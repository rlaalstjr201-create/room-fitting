"""One run of the contact solver (ppf) with a cloth and a body in it, on the GPU host."""
import time

import numpy as np

import ppf_cloth
from frontend import App

FPS = 30
FILMED = 6      # each so many frames a picture is kept


def stiffer(cloth, par, times, two):
    """bending and weight point by point: `times` the fabric's bending; the points of `two` weigh double. The solver blends from one value to one other"""
    if two.any():
        cloth.set_param_spatial("density", two, 2 * par["density"])
    low, high = times.min(), times.max()
    for k in ("bend", "bend-warp", "bend-weft"):
        if par[k] > 0:
            cloth.param.set(k, low * par[k])
            if high > low:
                cloth.set_param_spatial(k, (times - low) / (high - low), high * par[k])


def seam(app, cloth, pairs):
    """each pair of points is drawn together"""
    four = np.c_[pairs[:, 0], pairs[:, 1], pairs[:, 1], pairs[:, 1]].astype(np.int64)
    app.asset.add.stitch("seam", (four, np.tile([1., 1., 0., 0.], (len(pairs), 1))))
    cloth.stitch("seam")


def solve(name, V, F, uv, seconds, par, body, BF, gravity=True, dt=1e-2, sew=None, friction=None, times=None, two=None):
    """the cloth V (points), F with each triangle's own flat shape uv (faces, 3, 2), beside a body that stands still
    -> dict(X: where it ends, moved: m, the mean over the last half second, film: five pictures a second and the end, wrong: why it is no result, or None)"""
    friction = par["friction"] if friction is None else friction
    app = App.create(f"{name}_{int(time.time())}")
    app.asset.add.tri("cloth", V, F.astype(np.int32))
    app.asset.add.tri("body", body, BF)
    scene = app.scene.create()
    cloth = scene.add("cloth")
    if sew is not None:
        seam(app, cloth, sew)
    cloth.set_uv(list(uv.astype(np.float32)))
    for k, v in par.items():
        cloth.param.set(k, friction if k == "friction" else v)
    if times is not None:
        stiffer(cloth, par, times, two)
    other = scene.add("body")
    other.param.set("friction", friction)
    other.pin()
    scene = scene.build()
    session, frames = app.session.create(scene), int(seconds * FPS)
    given = session.param.set("frames", frames).set("fps", FPS).set("dt", dt).set("gravity", [0., 0., -ppf_cloth.G if gravity else 0.])
    if not gravity:
        given.set("inactive-momentum")
    return read(name, session, frames, np.asarray(scene._map_by_name["cloth"]))


def read(name, session, frames, mine):
    """runs it and takes our points out of what it wrote"""
    began, run = time.time(), session.build()
    run.start(blocking=True)
    got = run.get.vertex()
    if got is None:
        raise SystemExit(f"{name}: the solver gave nothing back")
    last = got[1]

    def at(frame):
        return np.asarray(run.get.vertex(frame)[0], float)[mine]

    X = np.asarray(got[0], float)[mine]
    moved = float(np.linalg.norm(X - at(max(last - FPS // 2, 0)), axis=1).mean())
    print(f"{name}: {len(X)} points, {time.time() - began:.0f} s, frame {last} of {frames}, moved in the last 0.5 s: mean {moved * 1000:.2f} mm", flush=True)
    film = np.stack([at(k) for k in range(0, last, FILMED)] + [X]).astype(np.float32)
    wrong = None
    if not np.isfinite(X).all():
        wrong = "a point is no number any more"
    elif last < frames - 1:
        wrong = "stopped early"
    return dict(X=X, moved=moved, film=film, wrong=wrong)
