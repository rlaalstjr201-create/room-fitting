"""shod_body.py on random legs with feet (test_ground_sheet.py draws them), with an arm and a head beside them.
  (1) the arm and what is more than OVER above the waist are gone, every other triangle is still there
  (2) over the shoe the skin is the body's own, SOLE higher; the foot is WIDER longer and wider and stands 1 mm over the ground
  (3) toes that go through each other come out as one shape, and the skin nowhere goes through itself; what cannot be mended is refused
  (4) a fingertip that carries the trunk's label is gone with the arm
  (5) a body with an arm that is not marked is refused, whatever its head and its toes are marked as
Planted faults that must fail: FAULT=arm (kept), sole (not raised), wide (not widened), sunk (not drawn down), toes (left as they are),
quiet, hands (not refused), head (the head's mark taken for an arm's), low (the toes' marks), tips (loose pieces
kept)
Run: python drape/test_shod_body.py <seed>"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import shod_body as S
import test_ground_sheet as made
from body_cross import crossings

FAULTS = {"arm": ("~np.isin(lab, ARMS) & ", ""), "sole": ("down, z) + SOLE", "down, z)"), "wide": ("WIDER / (high - low)", "0"),
          "sunk": ("np.where(z < ANKLE, down, z)", "z"), "toes": ("soled(widened(one_toe(B, F), keep), keep)", "soled(widened(B, keep), keep)"),
          "tips": ("> PIECE * keep.sum()", "> 0"), "hands": ("if not all((B[lab == k, 2] > waist).any() for k in HANDS):", "if False:"),
          "head": ("HANDS = 2, 3", "HANDS = 1,"),
          "low": ("(B[lab == k, 2] > waist).any()", "(lab == k).any()"), "quiet": ("    if n:", "    if False:")}
if FAULT:
    text = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), S.__file__, "exec"), S.__dict__)


def slab(low, high, at):
    """a closed box of 8 points: a stand-in for an arm or a head"""
    P = np.array([[x, y, z] for x in (-.03, .03) for y in (-.03, .03) for z in (low, high)]) + [at, 0, 0]
    return P, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def tube(low, high, at, rings):
    """a closed square tube of so many rings of four: an arm of as many points as a real one has beside the legs"""
    ring = np.array([[-.03, -.03], [.03, -.03], [.03, .03], [-.03, .03]]) + [at, 0]
    P = np.concatenate([np.c_[ring, np.full(4, z)] for z in np.linspace(low, high, rings)])
    k, i = np.repeat(np.arange(rings - 1), 4) * 4, np.tile(np.arange(4), rings - 1)
    a, b = k + i, k + (i + 1) % 4
    top = 4 * rings - 4
    return P, np.r_[np.c_[a, b, b + 4], np.c_[a, b + 4, a + 4], [[0, 2, 1], [0, 3, 2], [top, top + 1, top + 2], [top, top + 2, top + 3]]]


def body(seed):
    """(points, triangles, labels, how many points the legs have)"""
    V, F = made.legs(seed)
    n = len(V)
    arm, long = tube(.02, .8, .6, max(n // 40, 4))      # its fingertips lower than the shoe's upper
    head, box = slab(.92, 1.1, 0)
    marks = np.r_[np.full(n, 4), np.tile([2, 2, 3, 3], len(arm) // 4), np.zeros(8, int)]
    return np.r_[V, arm, head], np.r_[F, long + n, box + n + len(arm)], marks, n


def check(seed, r):
    V, F, lab, n = body(seed)
    waist = .77      # OVER above it the legs end, and the head begins
    P, T, keep = S.shod(V.copy(), F, lab, waist)
    assert len(T) == (F < n).all(1).sum() and T.max() < n and not keep[n:].any(), (seed, "the arm or the head is still there")
    high = V[:n, 2] > S.UPPER[0]
    assert np.allclose(P[:n][high], V[:n][high] + [0, 0, S.SOLE], atol=1e-12), (seed, "over the shoe it is not the body's own skin")
    assert np.isclose(P[:n, 2].min(), .001), (seed, "it does not stand on the ground")
    plain = S.one_toe(V, S.without_arms(V, F, lab, waist)[1])
    for side in (1, -1):
        foot = (side * V[:n, 0] > 0) & (V[:n, 2] < S.FOOT)
        more = np.ptp(P[:n][foot, :2], axis=0) - np.ptp(plain[:n][foot, :2], axis=0)
        assert np.allclose(more, S.WIDER, atol=.003), (seed, "as thick as no shoe", more)


def toes(seed, r):
    """a few points at the tip pushed into each other; far too deep ones"""
    V, F, lab, n = body(seed)
    low = np.nonzero(V[:n, 2] < .03)[0]
    tip = low[np.argsort(V[low, 1])[:12]]
    V[tip] += r.uniform(-.012, .012, (12, 3)) * [1, 1, .3]
    kept = S.without_arms(V, F, lab, .77)[1]
    if not len(crossings(V, kept)[0]):
        return 0
    P, T, _ = S.shod(V, F, lab, .77)
    assert not len(crossings(P, T)[0]), (seed, "the toes still go through each other")
    return 1


def unmarked(seed):
    V, F, lab, n = body(seed)
    toe, head = np.arange(len(V)) == V[:n, 2].argmin(), np.arange(len(V)) >= len(V) - 8
    for gone in (2, 3):
        marks = np.where(lab == gone, 4, lab)
        for what, bad in {"nothing": marks, "the head": np.where(head, 1, marks), "a toe": np.where(toe, gone, marks)}.items():
            try:
                S.shod(V, F, bad, .77)
            except SystemExit as e:
                assert "arms" in str(e), (seed, what, e)
                continue
            raise AssertionError((seed, gone, what, "is marked, an arm is not, and it was let through"))


def fingertips(seed):
    V, F, lab, n = body(seed)
    tip, box = slab(.3, .33, .7)
    P, T, keep = S.shod(np.r_[V, tip], np.r_[F, box + len(V)], np.r_[lab, np.zeros(8, int)], .77)
    assert not keep[n:].any() and T.max() < n, (seed, "a fingertip is still there")


def refused(seed):
    V, F, lab, n = body(seed)
    shin = np.nonzero(np.abs(V[:n, 2] - .3) < .06)[0]
    V[shin[0]] += [.4, 0, 0]      # a spike through both legs, where nothing is smoothed
    V[shin[0], 0] *= -1
    try:
        S.shod(V, F, lab, .77)
    except SystemExit:
        return
    raise AssertionError((seed, "a body that goes through itself was let through"))


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    mended = 0
    for k in range(3):
        check((start, k), np.random.default_rng((start, k)))
        mended += toes((start, k), np.random.default_rng((start, 50 + k)))
    refused((start, 0))
    unmarked((start, 0))
    fingertips((start, 0))
    assert mended, "no toes went through each other: nothing was tried"
    print(f"ok 3 pairs of feet in shoes, {mended} with their toes through each other")
