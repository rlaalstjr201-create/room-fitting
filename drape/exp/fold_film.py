"""Level cuts through a garment while the arms come down: does the cloth beside the trunk fold over, or stay a tube?
  python drape/exp/fold_film.py <job.npz> <worn_film.npz> <worn.npz> <out.png>
A row for each height below the under-arm seam, a column for each moment; the last column is the finished cloth (fine mesh).
Seen from above, the front below. Trunk panels green, sleeves blue, body brown. Under each: how much cloth goes round, over its hull."""
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

sys.path[:0] = ["drape/gpu", "drape"]
from garment_steps import Cloth

BELOW = (0.03, 0.10, 0.20, 0.35)
WIDE, HIGH, SCALE = 330, 250, 560      # a cell in pixels, pixels a metre


def cut(P, T, z):
    """(the pieces of line where the triangles cross height z, their triangles)"""
    h = P[T][:, :, 2] - z
    at = np.flatnonzero((h.min(1) < 0) & (h.max(1) > 0))
    ends = [[], []]
    a, s = P[T[at]], h[at]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        t = s[:, i] / np.where(s[:, i] == s[:, j], 1, s[:, i] - s[:, j])
        ends[0].append(a[:, i] + t[:, None] * (a[:, j] - a[:, i]))
        ends[1].append(s[:, i] * s[:, j] < 0)
    X, ok = np.stack(ends[0], 1), np.stack(ends[1], 1)
    two = ok.sum(1) == 2
    return X[two][ok[two]].reshape(-1, 2, 3), at[two]


def excess(lines):
    """the length of the cut over the length round its hull"""
    p = lines.reshape(-1, 3)[:, :2]
    q = p[ConvexHull(p).vertices]
    return np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1).sum() / np.linalg.norm(q - np.roll(q, 1, 0), axis=1).sum()


def main(job, film, worn, out):
    J, f, w = np.load(job, allow_pickle=True), np.load(film), np.load(worn, allow_pickle=True)
    c, fine = Cloth(J, "c_"), Cloth(J, "")
    n = len(f["cloth"])
    when = [2, 5, 7, 9, 18, n - 1]
    looks = [(f"{i / 5:.1f} s", f["cloth"][i].astype(float), c.Fw, J["c_sleeve"].astype(bool), f["body"][i].astype(float)) for i in when]
    looks.append(("finished", fine.weld(w["V"].astype(float)), fine.Fw, J["sleeve"].astype(bool), w["body"].astype(float)))
    im = Image.new("RGB", (WIDE * len(looks), HIGH * len(BELOW)), "white")
    d = ImageDraw.Draw(im)
    for k, (name, V, F, sleeve, B) in enumerate(looks):
        ends = np.intersect1d(F[sleeve], F[~sleeve])
        under = V[ends, 2].min()
        for r, below in enumerate(BELOW):
            x0, y0 = WIDE * k + WIDE / 2, HIGH * r + HIGH / 2
            for T, colour, wide in ((J["BF"], (190, 150, 120), 1), (F[sleeve], (40, 90, 220), 2), (F[~sleeve], (0, 130, 60), 2)):
                lines, _ = cut(B if colour[0] == 190 else V, T, under - below)
                for a, b in lines:
                    d.line((x0 + SCALE * a[0], y0 - SCALE * a[1], x0 + SCALE * b[0], y0 - SCALE * b[1]), fill=colour, width=wide)
            print(f"{name:9} {100 * below:3.0f} cm below: trunk cloth over its hull {excess(lines):.3f}")
            d.text((WIDE * k + 5, HIGH * r + 4), f"{name}, {100 * below:.0f} cm below, {excess(lines):.2f}", fill=(200, 0, 0))
    im.save(out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
