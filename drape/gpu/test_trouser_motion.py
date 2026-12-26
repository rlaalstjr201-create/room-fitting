"""trouser_motion.py on made-up bodies: two tubes for legs over a square of ground, in poses of random height.
  (1) the moves follow each other without a gap or a jump, start from the lifted stance and end in the worn one; no step is longer than a tenth of its way
  (2) while the trousers come down the shoes' fronts stay dropped, and the body has gone all the way by then
  (3) the ground is closed under itself and the legs' openings are left; no point of the body is moved by that
  (4) the held band ends as far down as asked, never goes back up but for the shaking, and is moved with a skin that only slides by just that slide
Planted faults that must fail: FAULT=late (the band comes down after the body), high (worn `higher` twice), jump (the shake starts at its widest), flat
(the shoes' fronts up at once), open (no ground), near (the skin's way taken from one point and doubled), calm (the body not shaken), apart (the band
shaken the other way), above (the ground closed from above), even (all six skin points count alike), pinch (openings that share a
point let through), pulled (not let down by the hoist first), slack (not pulled up again), stiff (the shoes' fronts
rise at one speed). python drape/gpu/test_trouser_motion.py <seed>"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import trouser_motion as M

if FAULT:
    a, b = {"late": ("    a, b = DOWN\n    when, how", "    a, b = TOES\n    when, how"),
            "high": ("(higher - hoist - lift)", "(2 * higher - hoist - lift)"),
            "jump": ("np.sin(4 * np.pi * (when - when[0]))", "np.cos(4 * np.pi * (when - when[0]))"),
            "flat": ("steps(lifted, toe - lifted, SHOES, 10), *steps(toe, worn", "steps(lifted, shod - lifted, SHOES, 10), *steps(shod, worn"),
            "open": ("return np.r_[F, fan], np", "return F, np"),
            "pulled": ("(higher - hoist - lift)", "(higher - lift)"), "slack": (" + up]", "]"), "calm": ("worn + shake * swing(t), s", "worn, s"),
            "apart": ("+ shake * swing(t)\n    return", "- shake * swing(t)\n    return"),
            "above": ("- [0, 0, .5]", "+ [0, 0, .5]"), "even": ("w = 1 / (w + 1e-3) ** 2", "w = np.ones_like(w)"),
            "stiff": ("(1 - ease((i + 1) / STEPS))", "(1 - (i + 1) / STEPS)"), "pinch": ("if len(ahead) < len(rim):", "if False:"),
            "near": ("(H - L)[i] *", "2 * (H - L)[i] *")}[FAULT]
    text = pathlib.Path(M.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), M.__file__, "exec"), M.__dict__)


def grid(n):
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    return np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def job(r):
    """legs that are open tubes, a square of ground, and the poses a job carries"""
    around, levels = 12, 6
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, around, endpoint=False), np.linspace(.05, .9, levels), indexing="ij")
    tube = np.stack([.05 * np.cos(a), .05 * np.sin(a), z], -1).reshape(-1, 3)
    i = np.arange(around * levels).reshape(around, levels)
    j = np.roll(i, -1, 0)
    side = np.concatenate([np.c_[i[:, :-1].ravel(), j[:, :-1].ravel(), j[:, 1:].ravel()], np.c_[i[:, :-1].ravel(), j[:, 1:].ravel(), i[:, 1:].ravel()]])
    n = 7
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, n)] * 2, indexing="ij"), -1).reshape(-1, 2)
    down = np.r_[tube + [.1, 0, 0], tube - [.1, 0, 0], np.c_[g, 0 * g[:, 0]]]
    F = np.r_[side, side + len(tube), grid(n) + 2 * len(tube)]
    leg = np.arange(len(down)) < 2 * len(tube)
    low = leg & (down[:, 2] < .3)
    lift = r.uniform(.8, 1.1)
    worn = down + low[:, None] * r.uniform(0, .02, 3)
    lifted = down + leg[:, None] * [0, 0, lift]
    shod = lifted + low[:, None] * (worn - down)
    toe = shod - low[:, None] * [0, 0, r.uniform(.01, .04)]
    return dict(BF=F, poses=np.stack([lifted, down, worn]), straight=lifted + leg[:, None] * r.normal(0, .01, 3), shod=shod, toe=toe, lift=lift), leg


def moves(seed, r):
    J, leg = job(r)
    shake = r.uniform(-.04, .04, 3)
    start, F, go, lifted = M.body(J, shake)
    n = len(J["poses"][0])
    assert np.allclose(start[:n], J["straight"]) and np.allclose(go[0][0][:n], J["poses"][0]), (seed, "another start")
    pose, t = start, 0
    for X, a, b in go:
        assert a > t - 1e-9 and b > a, (seed, "one move before the last is over", a, b)
        assert np.abs(X - pose).max() < .12 * max(1, J["lift"]), (seed, "a jump of", np.abs(X - pose).max(), "m at", a)
        pose, t = X, b
    assert np.allclose(pose[:n], J["poses"][2], atol=1e-9) and t < M.END - 1, (seed, "not in its stance at the end")
    still = [X for X, a, b in go if M.DOWN[1] - 1e-9 <= b <= M.DOWN[1] + 1e-9][0]
    assert np.allclose(still[:n], J["poses"][2] + J["toe"] - J["shod"]), (seed, "the shoes' fronts are not down while the trousers come")
    calm = [X for X, a, b in go if M.DOWN[1] + .5 < b < M.SHAKEN[0]]
    assert len(calm) > 3 and all(np.allclose(X[:n][~leg], J["poses"][2][~leg]) for X in calm), (seed, "the ground went")
    toes = np.array([np.abs(X[:n] - J["poses"][2]).max() for X, a, b in go if M.TOES[0] < b <= M.TOES[1] + 1e-9]) / np.abs(J["toe"] - J["shod"]).max()
    assert np.allclose(toes, .5 + .5 * np.cos(np.pi * np.arange(1, 21) / 20)), (seed, "the shoes' fronts do not rise slowly at both ends")
    at, far = r.uniform(*M.SHAKEN), M.band(np.zeros((1, 3)), J["lift"], 0, shake)
    s, t = next((X, b) for X, a, b in go if a <= at <= b)[0], next(b for X, a, b in go if a <= at <= b)
    assert np.allclose(s[:n] - J["poses"][2], far(t)[0] + [0, 0, J["lift"]]), (seed, "body and band are not shaken together")
    assert np.abs([far(t)[0, 0] for t in np.linspace(*M.SHAKEN, 99)]).max() > .5 * abs(shake[0]), (seed, "hardly shaken")
    assert start[n:, 2].max() < -.4 and np.allclose(lifted[:n], J["poses"][0]), (seed, "the ground is not closed from below")
    left = M.loops(F)
    assert len(left) == 4 and all(leg[q].all() for q in left), (seed, "openings", [len(q) for q in left])
    off = np.abs(M.swing(np.linspace(0, M.END, 4000)))
    assert off[0] == off[-1] == 0 and np.abs(np.diff(off)).max() < .04 and .5 < off.max() <= 1, (seed, "the shaking", off.max())


def held(seed, r):
    lift, higher = r.uniform(.8, 1.1), r.uniform(-.03, .05)
    skin = r.normal(size=(200, 3))
    slide = r.normal(0, .02, 3)
    X = skin[:9] + .001
    go = M.with_skin(X, skin, skin + slide)
    assert np.allclose(go, slide), (seed, "the skin went", slide, "and the band", go[0])
    rough = r.normal(0, .01, skin.shape)
    near = M.with_skin(skin[:9] + 1e-6, skin, skin + rough)
    assert np.abs(near - rough[:9]).max() < 1e-3, (seed, "the band does not go with the skin it lies on")
    path = M.band(go, lift, higher, np.zeros(3))
    at = np.array([path(t)[0] for t in np.linspace(0, M.END, 400)])
    assert np.allclose(at[0], 0) and np.allclose(at[-1], slide + [0, 0, higher - lift]), (seed, "the band ends at", at[-1])
    assert np.diff(at[30:, 2]).max() < 1e-9, (seed, "the band is pulled up again")
    hoist = r.uniform(.01, .06)
    first = M.band(go, lift, higher, np.zeros(3), hoist)
    assert np.allclose(first(M.DOWN[1]), path(M.DOWN[1]) - [0, 0, hoist]) and np.allclose(first(M.PULLED[1]), path(M.END)), (seed, "the hoist")
    for part in np.linspace(0, 1, 21):      # with the body, not before or after it: at every twentieth of the way
        t = M.DOWN[0] + part * (M.DOWN[1] - M.DOWN[0])
        body = lift * M.ease(part)
        assert abs(path(t)[0, 2] - slide[2] + body * (lift - higher) / lift) < 1e-9, (seed, "the band is not where the body is at", t)


def pinched():
    """two triangles that touch in one point: which opening is which cannot be told"""
    try:
        M.loops(np.array([[0, 1, 2], [0, 3, 4]]))
    except SystemExit:
        return
    raise AssertionError("two openings that share a point were let through")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    pinched()
    for k in range(40):
        moves((seed, k), np.random.default_rng((seed, k)))
        held((seed, k), np.random.default_rng((seed, 50 + k)))
    print("ok 40 bodies got into their trousers")
