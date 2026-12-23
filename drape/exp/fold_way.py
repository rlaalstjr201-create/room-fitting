"""Which way the folds on the back run: of the light and shade in one width, the share that runs upright, slanting and across, for the
photo and for the two halves of a pair picture (12.7 pixels a cm: collar to hem is 860 there, 460 at 6.8 a cm in the photo).
The box is the photo's: 5 cm in from the sides, 6 below the collar, 5 above the hem.   m6120599 only
  python drape/exp/fold_way.py [<pair_3.png>]"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path[:0] = ["drape/exp"]
from foldmap import PHOTO, PX, b

SCALE = PX / 12.7
BOX = [round(v * SCALE) for v in (305, 275, 600, 995)]

WIDTHS = [(0.8, 1.6), (1.6, 3.2), (3.2, 6.4)]


def ways(im, box):
    """per width, [upright (within 15 deg), slanting, across (over 60 deg)] in %, for the upper and the lower half"""
    lum = np.asarray(im.convert("RGB"), float) @ [0.2126, 0.7152, 0.0722]
    x0, y0, x1, y1 = box
    out = []
    for fine, wide in WIDTHS:
        d = gaussian_filter(lum, fine * PX / 4) - gaussian_filter(lum, wide * PX / 4)
        gy, gx = np.gradient(d)
        s = wide * PX / 4
        xx, yy, xy = (gaussian_filter(a, s) for a in (gx * gx, gy * gy, gx * gy))
        lean = np.abs(np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)))      # 0: the shade changes sideways, so the fold is upright
        mid = (y0 + y1) // 2
        for rows in (slice(y0, mid), slice(mid, y1)):
            a, w = lean[rows, x0:x1], (xx + yy)[rows, x0:x1]
            out.append([100 * w[k].sum() / w.sum() for k in (a < 15, (a >= 15) & (a <= 60), a > 60)])
    return np.array(out)


def test():
    """stripes of a known lean are read as that lean"""
    y, x = np.mgrid[:400, :300]
    for deg, kind in ((0, 0), (35, 1), (-35, 1), (90, 2)):
        t = np.radians(deg)
        im = Image.fromarray((128 + 40 * np.sin((x * np.cos(t) + y * np.sin(t)) * 2 * np.pi / (2 * PX))).astype(np.uint8))
        got = ways(im, (60, 60, 240, 340))
        assert (got[2:4, kind] > 90).all(), (deg, got)


if __name__ == "__main__":
    test()
    pair = Image.open(sys.argv[1] if len(sys.argv) > 1 else "evidence/pair/m6120599/pair_3.png")
    small = [pair.crop((x, 0, x + 900, 1100)).resize((round(900 * SCALE), round(1100 * SCALE)), Image.LANCZOS) for x in (0, 920)]
    rows = {"photo": ways(Image.open(b + "2.png"), PHOTO["back"][1]), "left": ways(small[0], BOX), "right": ways(small[1], BOX)}
    for name, r in rows.items():
        for i, (w, half) in enumerate((w, h) for w in WIDTHS for h in ("upper", "lower")):
            print(f"{name:6} {w[0]}-{w[1]} cm {half}: upright {r[i][0]:3.0f}  slanting {r[i][1]:3.0f}  across {r[i][2]:3.0f}")
