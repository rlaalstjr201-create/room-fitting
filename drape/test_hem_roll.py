"""hem_roll.py on random trousers of four panels, leaning and waving, tapered or flared, a third of their hems cut on a slant.
  (1) hems over which the cloth sags by up to 1.7 cm, as over a shoe, read 0, and so does a leg lying on the floor
  (2) one whose hem is rolled up inside by 2.7 to 12 cm over some of a panel's width reads that share of it, names the worst panel and a point on it
  (3) how it stands, is turned and in what order its points come changes nothing; a shirt's panels are not judged
Planted faults that must fail: FAULT=any (every panel judged), first (the first panel's told, not the worst), left (only left legs), least (the
least rolled point told), touchy (any sag a roll), blunt (only rolls of 6 cm), corner (only the panel's lowest 3 mm taken for the hem), near (the cloth
looked at no further than 2 cm up). Run: python drape/test_hem_roll.py <seed>"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hem_roll as H

FAULT = os.environ.get("FAULT", "")
if FAULT:
    swap = {
        "any": ('"pant" not in name or not len(on)', "not len(on)"),
        "first": ("share > worst[0]", "share > 0 and not worst[1]"),
        "left": ('"pant" not in name', 'not name.endswith("_l")'),
        "least": ("roll.argmax()", "roll.argmin()"),
        "touchy": ("DEEP = .02 ", "DEEP = 0 "),
        "blunt": ("DEEP = .02 ", "DEEP = .06 "),
        "corner": ("+ SLANT))", "+ .003))"),
        "near": (".151, .005)", ".021, .005)"),
    }[FAULT]
    text = pathlib.Path(H.__file__).read_text(encoding="utf-8")
    assert text.count(swap[0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*swap), H.__file__, "exec"), H.__dict__)

NAMES = ["pant_f_l", "pant_b_l", "pant_f_r", "pant_b_r"]


def panel(r, up, a, b):
    """one half of a leg, its hem level or slanting and folded up by `up` m between the shares a and b of its width -> V, UV"""
    wide, high, step = r.uniform(.2, .3), r.uniform(.5, .9), .008
    x, y = (c.ravel() for c in np.meshgrid(np.arange(0, wide, step), np.arange(0, high, step)))
    lean, wave, folds, turn = r.uniform(-.1, .1, 2), r.uniform(0, .008), r.integers(2, 5), r.uniform(0, 6)
    up = np.where((x / wide >= a) & (x / wide <= b), up, 0)
    z = np.where(y < up, 2 * up - y, y)
    out = wide / np.pi - .004 * (y < up) + wave * np.sin(2 * np.pi * folds * y / .3) * (y < .3)
    slant = r.choice([0, 0, r.uniform(-.4, .4)]) * x
    V = np.c_[out * np.cos(np.pi * x / wide + turn) + lean[0] * z, out * np.sin(np.pi * x / wide + turn) + lean[1] * z, z + slant]
    taper = 1 - r.uniform(-.1, .2) * (1 - y / high)
    return V, np.c_[(x - wide / 2) * taper, y + slant]


def trousers(r, folds):
    parts = [panel(r, *f) for f in folds]
    return np.concatenate([v for v, _ in parts]), np.concatenate([u for _, u in parts]), np.repeat(range(len(parts)), [len(v) for v, _ in parts])


def check(seed, r):
    sags = [(float(r.uniform(0, .017)), *np.sort(r.uniform(0, 1, 2))) for _ in NAMES]      # a hem rests on the shoe, the cloth hangs a little past it
    V, UV, pid = trousers(r, sags)
    assert H.rolled(V, UV, pid, NAMES) == (0.0, "", None), (seed, "a sound hem", H.rolled(V, UV, pid, NAMES))
    floor = np.maximum(V[:, 2], np.where(V[:, 2] < .09, r.uniform(0, .002, len(V)), -9))
    assert H.rolled(np.c_[V[:, :2], np.where(V[:, 2] < .09, floor, V[:, 2])], UV, pid, NAMES)[0] == 0, (seed, "cloth lying on the floor")
    k, long = int(r.integers(4)), float(r.uniform(.45, 1))
    a = float(r.uniform(0, 1 - long))
    folds = [(float(r.uniform(.027, .12)), 0., float(r.uniform(.1, .35))) for _ in NAMES]
    folds[k] = float(r.uniform(.027, .12)), a, a + long
    V, UV, pid = trousers(r, folds)
    share, name, at = H.rolled(V, UV, pid, NAMES)
    assert name == NAMES[k] and abs(share - 100 * long) < 9, (seed, "rolled", long, NAMES[k], "read", share, name)
    on = pid == k
    assert on[at] and UV[at, 1] < UV[on & (np.abs(UV[:, 0] - UV[at, 0]) < .012), 1].min() + .012, (seed, "the point told is not on that hem")
    assert a - .06 < (UV[at, 0] - UV[on, 0].min()) / np.ptp(UV[on, 0]) < a + long + .06, (seed, "the point told is not on the roll")
    assert H.rolled(V, UV, pid, ["left_ftorso", "left_btorso", "right_ftorso", "right_btorso"])[0] == 0, (seed, "a shirt judged")
    t, o = r.uniform(0, 6), r.permutation(len(V))
    turn = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    again = H.rolled((V @ turn.T + r.normal(size=3))[o], (UV + [.3, 1.2])[o], pid[o], NAMES)
    assert again[1] == name and abs(again[0] - share) < 1e-6, (seed, "moved and turned", again[:2], (share, name))


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n in range(300):
        check((seed, n), np.random.default_rng((seed, n)))
    print("ok 300 pairs of trousers")
