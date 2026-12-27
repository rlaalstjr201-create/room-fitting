"""NeDO with our cloth, on the GPU, against physics neither of them made: how far a hanging strip stretches (rho g L^2 / 2E, along the thread and at
45 degrees, within 15 %), how far a held strip droops (Peirce's cantilever, within 6 degrees), how far one whose threads grip each other and slide (its
own balance of moments, within 2.5 degrees), and at what angle a strip stands that was pressed over a line across it (as pressed, less what its own weight
opens it by, within 6 degrees). The first two limits are ppf_tests.py's.
Planted faults that must fail: FAULT=bend (4 times too stiff to bend), FAULT=stretch (1.5 times too stiff to stretch), FAULT=rest (the pressed line
rests open), FAULT=slack (no thread grips), FAULT=stuck (none ever slides).
python nedo_tests.py [seed]"""
import os
import sys

import numpy as np

import nedo_cloth
import nedo_energy as energy

G = 9.81
FAULT = os.environ.get("FAULT", "")
SECONDS = 3.0
WRONG = 9      # exit code: it ran and an answer is off. Python itself ends in 1 when it crashes


def strip(long, wide, h):
    """points (along, across) of a strip and its triangles, the diagonals turned about"""
    n, m = round(long / h) + 1, round(wide / h) + 1
    X = np.stack(np.meshgrid(np.linspace(0, long, n), np.linspace(0, wide, m), indexing="ij"), 2).reshape(-1, 2)
    i = np.arange(n * m).reshape(n, m)
    F = []
    for a in range(n - 1):
        for b in range(m - 1):
            p, q, r, s = i[a, b], i[a + 1, b], i[a + 1, b + 1], i[a, b + 1]
            F += [(p, q, r), (p, r, s)] if (a + b) % 2 else [(p, q, s), (q, r, s)]
    return X, np.array(F)


def say(what, got, want, limit):
    if not np.isfinite(got):
        raise SystemExit(f"  {what}: no number came out: that is no answer")
    good = abs(got - want) <= limit
    print(f"  {what}: {got:.2f}, textbook {want:.2f}, limit {limit:.2f}  {'ok' if good else 'WRONG'}", flush=True)
    return good


def hanging(r):
    """held at its upper edge: along the thread, and cut at 45 degrees"""
    Ew, long, h, wide = r.uniform(70, 240), r.uniform(.2, .3), r.uniform(.008, .012), .12
    Eb = r.uniform(.55, .9) * Ew
    rho = .03 * 2 * Eb / (G * long)      # 3 % along the bias
    fab = dict(Ew=Ew, Ef=Ew, Eb=Eb, Bw=1e-6, Bf=1e-6, rho=rho)
    good = True
    for way, turn, E in (("thread", 0, Ew), ("bias", np.pi / 4, Eb)):
        X, F = strip(long, wide, h)
        uv = X @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        end = nedo_cloth.solve("hanging, " + way, np.c_[X[:, 1], 0 * X[:, 0], -X[:, 0]], F, uv[F], SECONDS, fab, pin=X[:, 0] < 1e-9, damping=4.0)["X"]
        low = (X[:, 0] > long - 1e-9) & (np.abs(X[:, 1] - wide / 2) < .03)
        want = 100 * rho * G * long / (2 * E)
        good &= say(f"{way}, E {E:.0f} N/m: longer by %", 100 * (-end[low, 2].mean() / long - 1), want, .15 * want)
    return good


def droop(long, c):
    """degrees below the level: tan(a) / cos(a / 2) = l^3 / 8 c^3"""
    a = np.radians(np.linspace(.2, 89, 2000))
    return np.degrees(a[np.argmin(np.abs(np.tan(a) / np.cos(a / 2) - long ** 3 / (8 * c ** 3)))])


def gripped(long, B, rho, grip, firmer):
    """degrees below the level of a held strip whose moment is B k + grip tanh(k firmer B / grip) at a curve k: at each place it carries what hangs beyond"""
    s, curves = np.linspace(0, long, 400), np.linspace(0, 40 / long, 20000)
    moments, step, down = B * curves + grip * np.tanh(curves * firmer * B / grip), s[1], np.zeros(400)
    for _ in range(400):
        carried = rho * G * np.cumsum(((long - s) * np.cos(down))[::-1])[::-1] * step
        down = .8 * down + .2 * np.cumsum(np.interp(carried, moments, curves)) * step
    return np.degrees(np.arctan2(np.sin(down).sum(), np.cos(down).sum()))


def drooping(r, c, rho, grip=0, firmer=0):
    """held level at one end"""
    long = c * r.uniform(1.4, 2.3)
    h, B = long / 14, rho * G * c ** 3
    X, F = strip(long + 6 * h, .04, h)
    fab = dict(Ew=150, Ef=150, Eb=110, rho=rho, Bw=B, Bf=B, grip=grip, firmer=firmer)
    end = nedo_cloth.solve("drooping", np.c_[X, 0 * X[:, 0]], F, X[F], SECONDS, fab, pin=X[:, 0] < 6 * h + 1e-9, damping=4.0)["X"]
    tip = end[X[:, 0] > X[:, 0].max() - 1e-9].mean(0)
    want = gripped(long, B, rho, grip, firmer) if grip else droop(long, c)      # a mesh holds about 3/4 of its grip: at seed 0 15.2, not 13.0
    return say(f"B {B:.1e} N m, grip {grip:.4f} N: droop, degrees", np.degrees(np.arctan2(-tip[2], tip[0] - 6 * h)), want, 2.5 if grip else 6)


def folded(r):
    """held level up to the line, pressed downward over it; so stiff and light that its weight moves it by 3 degrees or less"""
    h, fold = r.uniform(.006, .009), r.uniform(.6, 1.6)
    line, long = 6 * h, 12 * h
    B, rho, free = 3e-4, .1, long - line
    X, F = strip(long, .04, h)
    fab = dict(Ew=150, Ef=150, Eb=110, rho=rho, Bw=B, Bf=B)
    pressed = fold * (np.abs(X[:, 0] - line) < h / 2)
    end = nedo_cloth.solve("folded", np.c_[X, 0 * X[:, 0]], F, X[F], SECONDS, fab, pin=X[:, 0] < line + 1e-9, damping=4.0, pressed=pressed)["X"]
    tip, near = (end[np.abs(X[:, 0] - x) < h / 2].mean(0) for x in (long, line))
    way = tip - near
    sag = rho * G * free ** 3 / 8 / B * np.cos(fold)      # a cantilever's own droop, seen from its root
    return say("pressed over a line: degrees below the level", np.degrees(np.arctan2(-way[2], way[0])), np.degrees(fold + sag), 6)


def main(seed):
    r = np.random.default_rng(seed)
    if FAULT == "rest":
        energy.rests = lambda F, pairs, *a: np.zeros(len(pairs))
    elif FAULT == "slack":
        energy.grips = lambda uv, F, pairs, *a: np.tile([1., 0.], (len(pairs), 1))
    elif FAULT == "stuck":
        real = energy.grips
        energy.grips = lambda *a: real(*a) * [1000, 1]
    elif FAULT:
        real, (stretch, bend) = energy.fabric, {"bend": (1, 4), "stretch": (1.5, 1)}[FAULT]
        energy.fabric = lambda f: tuple(np.array(real(f)) * [stretch, stretch, bend, 1])
    good = [hanging(r), hanging(r), drooping(r, .0137, .174), drooping(r, r.uniform(.012, .03), r.uniform(.14, .3)), folded(r),
            drooping(r, r.uniform(.022, .03), r.uniform(.25, .45), r.uniform(.0008, .0014), r.uniform(2, 4))]
    print("TEXTBOOK", "PASS" if all(good) else "FAIL")
    return 0 if all(good) else WRONG


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
