"""worn_tone.py on drawn photos: legs with fades of another hue than the dye and with grain, and the same cloth through another grading.
  (1) the cloth gets the tones it has in the photos worn, lightness and hue, whatever the photos' sizes and wherever the legs stand in them; with one
      side worn it is held against that side alone
  (2) the grain is as strong as it was, and the ground stays light
  (3) thread of another colour keeps its hue and goes along in lightness
  (4) a shirt above, shoes below and the ground beside the legs change nothing
  (5) even cloth stays even: a lamp's shading in the photo worn is no fade
  (6) refused: no trousers between the rows of either photo, a leg at the picture's left edge, cloth that is partly of the
      ground's colour, a ground lit from one side
  (7) the ground in the cloth's shade gets no lighter line around the cloth
  (8) a fade in the flat photo as pale as the ground goes along with the rest
Planted faults that must fail: FAULT=grey (the hue left as it was), brass (every colour taken for cloth), shirt (all from the waist to the hem taken),
worn (nothing carried), one (one hue for every
lightness), none, hidden (these not refused), grain (each point carried by itself), steep (any slope), pooled (one side worn held
against both), fringe (the ground blurred into the cloth), shaded (the ground's other side
not looked at), hole (a pale fade taken for the ground), rim (the shaded ground beside the cloth
made as much lighter as the cloth). python drape/test_worn_tone.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from scipy import ndimage
from skimage import color

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import worn_tone as W

FAULTS = {"grey": ("share * (hue(after, worn) - hue(before, flat))", "0 * share * (hue(after, worn) - hue(before, flat))"),
          "brass": ("DENIM = 6, 12", "DENIM = 600, 1200"), "shirt": ("LEGS = .30, .88", "LEGS = 0, 1"), "worn": ("(after - before)[", "(0 * before)["),
          "none": ("    if not count:", "    if False:"), "one": ("reach = 1.5 *", "reach = 150 *"), "hidden": ("SEEN * all_", "0"),
          "grain": ("GRAIN = .015", "GRAIN = 1e-9"), "shaded": ("> SHADED:", "> 1e9:"), "hole": ("if flat else mask", "if False else mask"),
          "steep": ("STEEP = 2.5", "STEEP = 1e9"), "rim": ("move * pale *", "move *"),
          "pooled": ("for side, (im, rows) in shots.items()]",
          "for side in flats for im, rows in [next(iter(shots.values()))]]"),
          "fringe": ("(mask.astype(float))", "(1. + 0 * mask)")}
if FAULT:
    text = pathlib.Path(W.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), W.__file__, "exec"), W.__dict__)
HALF = 20      # columns of a leg to both sides of its middle


def grading(r):
    """a shop's: lightness bent and hue moved, more in the light cloth than in the dark"""
    lift, bend, move, fade = r.uniform(2, 8), r.uniform(1, 1.3), r.uniform(-4, 4, 2), r.choice([-1, 1], 2) * r.uniform(.2, .25, 2)
    return lambda lab: np.concatenate([lab[..., :1] * bend + lift, lab[..., 1:] + move + fade * lab[..., :1]], -1)


def dyed(light, hue):
    return np.stack([light, hue[0] + .08 * light, hue[1] + .35 * light], -1)


def fades(r, middle, deep):
    """the light of two legs' cloth, soft light and dark"""
    soft = ndimage.gaussian_filter(r.normal(size=(2, 400, 60)), (0, 14, 14))
    return np.clip(middle + deep * soft / soft.std(), 10, 70)


def photo(r, light, colours, dressed, grain=3., left=30):
    """(the picture, the rows of the waist and the hem, its Lab without grain, where the legs are). light: fades(); colours: from that to its Lab"""
    tall, wide = r.integers(420, 520), 240
    top, bottom = r.integers(30, 50), tall - r.integers(20, 40)
    lab = np.full((tall, wide, 3), [94., 0, 1])
    legs = np.zeros((tall, wide), bool)
    bare = np.zeros((tall, wide))
    for leg, x in zip(light, (left, left + 2 * HALF + r.integers(25, 50)), strict=True):
        broad = 2 * HALF + r.integers(0, 20)
        legs[top:bottom, x:x + broad] = True
        bare[top:bottom, x:x + broad] = leg[np.linspace(0, 399, bottom - top).round().astype(int)][:, np.linspace(0, 59, broad).round().astype(int)]
    bare = colours(bare)
    lab[legs] = bare[legs]
    lab[..., 0] += legs * r.normal(0, grain, legs.shape)
    if dressed:
        lab[:round(top + .2 * (bottom - top)), 25:200] = [20, 30, 20]      # a red shirt over the waist
        lab[round(bottom - .08 * (bottom - top)):bottom + 10, 25:200] = [8, 0, 0]      # shoes
    return (color.lab2rgb(lab) * 255).round().astype(np.uint8), (top, bottom), bare, legs


def check(seed):
    r = np.random.default_rng(seed)
    hue, grade = (r.uniform(-3, 3), r.uniform(-38, -28)), grading(r)
    plain, theirs = (lambda light: dyed(light, hue)), (lambda light: grade(dyed(light, hue)))
    light = dict(front=fades(r, 36, 8), back=fades(r, 28, 8))      # a front has more light places
    drawn = {s: photo(r, light[s], plain, False) for s in light}
    x, y = 60, 200      # brass: a small rivet
    drawn["front"][0][y:y + 6, x:x + 6] = (color.lab2rgb(np.array([[[45., 20, 45]]])) * 255).round()
    flats = {s: d[:2] for s, d in drawn.items()}
    sides = [["front", "back"], ["front"], ["back"]][r.integers(3)]
    got = W.toned(flats, {s: photo(r, light[s], theirs, True)[:2] for s in sides})
    offs, slopes, rims = [], [], []
    for s, (im, _, bare, legs) in drawn.items():
        inner = ndimage.binary_erosion(legs, iterations=8)
        inner[y - 10:y + 16, x - 10:x + 16] = False
        new, was = color.rgb2lab(got[s]), color.rgb2lab(im)
        known = inner & (np.abs(bare[..., 0] - 32) < 8)
        off = np.abs(np.median((new - grade(was))[known], axis=0))
        offs.append(off)
        assert off.max() < 4.5, (seed, sides, s, "not the tones worn", off)
        light_, dark = (np.median((new - grade(was))[inner & q], axis=0) for q in (bare[..., 0] > 38, bare[..., 0] < 26))
        slopes.append(np.abs(light_ - dark)[1:].max())
        fine = [(a[..., 0] - ndimage.gaussian_filter(a[..., 0], 1.5))[inner].std() for a in (new, was)]
        assert .85 < fine[0] / fine[1] < 1.1, (seed, s, "the grain", fine)
        rim = legs & ~ndimage.binary_erosion(legs, iterations=1)
        rims.append(np.abs(np.median((new - grade(was))[rim & (np.abs(bare[..., 0] - 32) < 8)], axis=0)))
        assert (new[~legs][:, 0] > 90).all(), (seed, s, "the ground")
    now = color.rgb2lab(got["front"])[y + 2:y + 4, x + 2:x + 4].reshape(-1, 3)
    assert np.abs(now[:, 1:] - [20, 45]).max() < 5 and (now[:, 0] > 46).all(), (seed, "the rivet", now)
    return offs, slopes, rims


def even(seed):
    r = np.random.default_rng(seed)
    dark, lit = (lambda light: dyed(light, (0, -4))), (lambda light: dyed(light + 5, (0, -4)))
    flats = {s: photo(r, fades(r, 20, .3), dark, False, .5)[:3] for s in ("front", "back")}
    shot = photo(r, fades(r, 20, 4), lit, True, .5)[:2]
    got = W.toned({s: f[:2] for s, f in flats.items()}, {"front": shot})
    new, want = color.rgb2lab(got["back"])[150:300, 45:60, 0], np.median(W.legs(shot[0], *shot[1])[0][:, 0])
    assert abs(np.median(new) - want) < 2 and np.ptp(ndimage.gaussian_filter(new, 3)) < 6, (seed, "even cloth", np.median(new), want, np.ptp(new))


def pale(seed):
    r = np.random.default_rng(seed)
    wash, darker = (lambda light: dyed(light, (0, -30))), (lambda light: dyed(light, (0, -30)) - [12, 0, 0])
    light = fades(r, 60, 5)
    light[:, 200:260, 16:44] = 88      # as pale as the ground, shut in by cloth
    flat = photo(r, light, wash, False, .5)
    got = W.toned({"front": flat[:2]}, {"front": photo(r, light, darker, True, .5)[:2]})["front"]
    spot = ndimage.binary_erosion(np.abs(flat[2][..., 0] - 88) < .1, iterations=3)
    was, now = (np.median(color.rgb2lab(a)[spot][:, 0]) for a in (flat[0], got))
    assert spot.sum() > 50 and now < was - 6, (seed, "the pale fade", was, now)


def shade(seed):
    r = np.random.default_rng(seed)
    blue, lit = (lambda light: dyed(light, (0, -30))), (lambda light: dyed(light + 12, (0, -30)))
    light = fades(r, 34, 6)
    im, rows, _, legs = photo(r, light, blue, False)
    rim = ndimage.binary_dilation(legs, iterations=3) & ~legs
    im = im.copy()
    im[rim] = (color.lab2rgb(np.array([[[76., 0, -4]]])) * 255).round()
    got = W.toned({"front": (im, rows)}, {"front": photo(r, light, lit, True)[:2]})["front"]
    now = color.rgb2lab(got)[..., 0]
    assert now[rim].max() < 84, (seed, "a line of light around the cloth", now[rim].max())
    more = np.median((now - color.rgb2lab(im)[..., 0])[ndimage.binary_erosion(legs, iterations=6)])
    assert abs(more - 12) < 3, (seed, "the cloth", more)


def refused(seed):
    r = np.random.default_rng(seed)
    blue = lambda light: dyed(light, (0, -30))
    light = fades(r, 34, 8)
    flats = {"front": photo(r, light, blue, False)[:2]}
    im, rows = photo(r, light, blue, True)[:2]
    pale = im.copy()
    pale[:, 85:] = im[5, 2]      # one leg and half of the other are of the ground's colour
    pale[len(im) // 2:, 30:] = im[5, 2]
    empty = np.full_like(im, 240)
    lit = (im * np.linspace(.6, 1, im.shape[1])[None, :, None]).astype(np.uint8)
    try:
        W.toned({"front": (empty, rows)}, {"front": (empty, rows)})
    except ValueError as e:
        assert "no trousers" in str(e), (seed, e)
    else:
        raise AssertionError((seed, "an empty flat photo was not refused"))
    for what, shot, says in (("nothing there", empty, "no trousers"), ("a leg at the edge", photo(r, light, blue, True, left=4)[0], "two edges"),
                             ("cloth like the ground", pale, "ground's colour"), ("a ground lit from one side", lit, "two edges")):
        try:
            W.toned(flats, {"front": (shot, rows)})
        except ValueError as e:
            assert says in str(e), (seed, what, e)
        else:
            raise AssertionError((seed, what, "was not refused"))


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    made = []
    for n in range(8):
        made.append(check((start, n)))
        even((start, n))
        refused((start, n))
        pale((start, n))
        shade((start, n))
    off, slope, rim = (np.median(np.concatenate([m[k] for m in made]), axis=0) for k in range(3))      # one case has its luck, eight have not
    assert off.max() < 2, ("not the tones worn", off)
    assert rim.max() < 1.5, ("the cloth's edge", rim)
    assert slope < 2.5, ("light and dark cloth do not each get their own hue", slope)
    print("ok 8 gradings", off.round(2), round(float(slope), 2), rim.round(2))
