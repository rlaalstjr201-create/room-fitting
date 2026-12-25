"""leg_width.py on drawn trousers: two straight legs of a known width that widen upwards, lying spread by a random angle, on a ground of a random colour.
  (1) every width is right to 2.5 px (.3 to .5 cm; a blurred edge counts as cloth) and .15 cm on average, whatever the angle and the photo's size,
      with the hem square to the side seam or level, and though a cord hangs from each hem
  (2) nothing is read at or above the fork; legs that lie on one another down to the hem are refused, an empty picture, and
      one with a
      side of a leg lost in the ground, hems that touch under a waist that
      dips, and a curved leg
Planted faults that must fail: FAULT=height (the scale by the photo's height, as it was), FAULT=level (the width along the row, not square to the leg),
FAULT=fork (read on above the fork), FAULT=cord (the hanging cord taken for the seam),
FAULT=hem (a width that leaves through the hem kept), FAULT=trust (widths that do not agree returned),
FAULT=dip (a dip in the waist taken for the fork), FAULT=curve (a curved leg read as a straight one).
Run: python drape/test_leg_width.py <seed>"""
import os
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leg_width as L

FAULTS = {"height": ("per = up[0] / length", "per = np.ptp(np.nonzero(mask.any(1))[0]) / length"),
          "level": ("t = (p[k] - p[j]) / np.linalg.norm(p[k] - p[j])", "t = np.array([0, 1.0])"),
          "hem": ("if row < end:", "if True:"), "dip": ("r > rows[0] + RISE * len(rows) and ", ""), "curve": ("> CURVED * hem", "> 99 * hem"),
          "trust": ("one - two).max() > AGREE", "one - two).max() > 99"),
          "cord": ("iterations=2, mask=cloth", "iterations=0, mask=cloth"),
          "fork": ("/ per - CLEAR", "/ per + 12")}
if FAULT := os.environ.get("FAULT", ""):
    text = pathlib.Path(L.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), L.__file__, "exec"), L.__dict__)


def drawn(r, spread, apart=.85, level=False, bow=0):
    """(picture, length, hem, how much wider a leg gets each cm up, px a cm). A leg is drawn upright, its side seam on x = 0,
    then turned about the waist's corner"""
    length, hem, more, per = r.uniform(85, 108), r.uniform(18, 30), r.uniform(0, .08), r.uniform(5, 9)
    c, s = np.cos(spread), np.sin(spread)
    leg = np.array([[0, 0], [0, length], [hem, length], [hem + more * length, 0]])
    if level:      # the hem lies level in the picture instead of square to the side seam
        low = length - hem * np.tan(spread)
        leg[2] = [hem + more * (length - low), low]
    if bow:      # of the hem: so much wider a third of the way up than a straight leg
        up = np.linspace(0, 1, 30)[1:-1]
        side = leg[2] + (leg[3] - leg[2]) * up[:, None] + np.c_[bow * hem * np.sin(np.pi * up ** .6), 0 * up]
        leg = np.r_[leg[:3], side, leg[3:]]
    turned = np.c_[leg[:, 0] * c - leg[:, 1] * s, leg[:, 0] * s + leg[:, 1] * c]
    half = (hem + more * length) * r.uniform(apart, apart + .07)      # under 1: the legs overlap at the waist
    size = int((2 * half + 2 * length * s + 30) * per), int((length + 40) * per)
    dark, light = r.uniform(20, 110, 3), r.uniform(200, 250)
    im = Image.new("RGB", (4 * size[0], 4 * size[1]), (int(light),) * 3)      # drawn four times as large, for true edges
    pen = ImageDraw.Draw(im)
    lower = r.uniform(0, 1.5)      # one leg lies lower than the other
    for way in (1, -1):
        q = turned * [way, 1] + [-way * half, lower * (way == 1)]
        pen.polygon([(4 * (size[0] / 2 + x * per), 4 * (y + 12) * per) for x, y in q], fill=tuple(int(v) for v in dark))
        x, y = q[1]
        at = [(4 * (size[0] / 2 + (x + way * k) * per), 4 * (y + 12 + z) * per) for k, z in ((.8, -1), (.8, 2.5))]
        pen.line(at, fill=(30, 30, 30), width=6)      # the end of the hem's cord hangs from its corner
    return np.asarray(im.resize(size, Image.BOX)).astype(float), length, hem, more, per


def main(seed):
    r, errors = np.random.default_rng(seed), []
    for case in range(25):
        level = case % 2 == 1
        spread = r.uniform(.2, .28) if level else r.uniform(.07, .16)
        rgb, length, hem, more, per = drawn(r, spread, level=level)
        got = L.read(rgb, length, 60)
        off = got["width"] - hem - more * got["heights"]
        assert np.abs(off).max() < 2.5 / per, (case, "a width is wrong by, px", np.abs(off).max() * per)
        errors.append(off.mean())
        assert abs(got["hem"] - hem) < .5 and abs(got["thigh"] - hem - 60 * more) < .8, (case, "the line", got["hem"] - hem, got["thigh"] - hem - 60 * more)
    assert abs(np.mean(errors)) < .15, ("widths wrong on average by, cm", np.mean(errors))
    bitten, _, _, _, per = drawn(r, .12)
    top, low = (np.nonzero((bitten < 150).all(2).any(1))[0][k] for k in (0, -1))
    joined = bitten.copy()
    joined[int(low - 6 * per):low, bitten.shape[1] // 2 - int(20 * per):bitten.shape[1] // 2 + int(20 * per)] = 60      # the hems touch
    joined[top:int(top + 1.5 * per), bitten.shape[1] // 2 - int(3 * per):bitten.shape[1] // 2 + int(3 * per)] = joined[0, 0]      # and the waist dips
    for row in bitten:      # all down one leg, 5 cm at its side are not told from the ground
        x = np.nonzero((row < 150).all(1))[0]
        row[x[0] if len(x) else 0:int(x[0] + 5 * per) if len(x) else 0] = bitten[0, 0]
    curved = drawn(r, .2, bow=.18)[0]      # seen high enough to tell
    for rgb in (bitten, joined, curved, drawn(r, 0, .4)[0], np.full((300, 200, 3), 240.0)):
        try:
            L.read(rgb, 100)
        except ValueError:
            continue
        raise SystemExit("legs that cannot be told apart, or no garment, were read")
    print(f"leg width: 25 drawn trousers read right, five unreadable pictures refused; on average off by {np.mean(errors):.2f} cm")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
