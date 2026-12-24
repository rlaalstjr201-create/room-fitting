"""A print's picture from the shop's other photos that show it larger: larger(picture, photos) -> (picture, scale).
A flat photo shows the whole garment, its logo small (m7870287: 242 points across, drawn at 382 in a close view and blurry to four judges), while
a folded garment beside it shows the same logo larger. Each such photo is laid on the flat one by its marks (a plane's view, then a small smooth
shift for the cloth's bend), its colours are fitted to the flat photo's, and it counts only if it then shows the same
picture there: a deep fold does not. Only what is finer than the flat photo can show comes from it."""
import cv2
import numpy as np

SCALE = 2          # the new picture's points for one of the flat photo's
GAIN = 1.15        # a photo that shows the print no larger than this adds nothing
FEW, MARKS = 10, 40      # marks that must agree on one plane, to look nearer and to believe it
# of the flat photo's points, the shift left after the plane's view: past a fold further than that the letters were drawn askew though 98 % alike
# (test, scene 100)
BEND = 1.5
SAME = 0.95        # likeness to the flat photo, both blurred to what the flat one can show
# of the print's spread of colours, so far apart at one place they show different things there: 0.81 at most in m7870287's own photos, 1.24 at
# least where six points of cloth were painted on the logo
WRONG = 0.95
NEARLY = 0.5       # and what hangs together with such a place and differs so much belongs to it: a finger over an ink of nearly its colour
BLUR = 1.2         # of the flat photo's points
ROUND = 6          # points of cloth taken along round the print


def grey(a, colour):
    """one of the picture's three colours, its contrast evened: in all photos the one that tells the ink from this cloth in the flat one"""
    return cv2.createCLAHE(3, (4, 4)).apply(np.clip(a[..., colour], 0, 255).astype(np.uint8))


def marks(a, up, colour):
    """(places in a's own points, what they look like), looked for in a drawn `up` times as large"""
    k, d = cv2.SIFT_create(contrastThreshold=0.04).detectAndCompute(grey(cv2.resize(a, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC), colour), None)
    return np.float32([p.pt for p in k]).reshape(-1, 2) / up, d


def view(here, there, need):
    """(the view that lays `there` on `here`, the marks that agree on it), or None"""
    (at, d1), (to, d2) = here, there
    if d1 is None or d2 is None or min(len(d1), len(d2)) < need:
        return None
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, 2) if m.distance < 0.75 * n.distance]
    if len(good) < need:
        return None
    a, b = at[[m.queryIdx for m in good]], to[[m.trainIdx for m in good]]
    H, ok = cv2.findHomography(b, a, cv2.RANSAC, 1.5)
    ok = ok.ravel() > 0
    return None if H is None or ok.sum() < need or np.linalg.det(H[:2, :2]) <= 0 else (H, a[ok], b[ok])


def plane(flat, seen, photo, colour):
    """(the view that lays photo on flat, how much larger the print is there), or None. seen: flat's own marks.
    First in the whole photo, then near the print, enlarged"""
    rough = view(seen, marks(photo, 1, colour), FEW)
    if rough is None:
        return None
    h, w = flat.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), np.linalg.inv(rough[0]))[0]
    x0, y0 = np.maximum(corners.min(0) - 10, 0).astype(int)
    x1, y1 = np.minimum(corners.max(0) + 10, photo.shape[1::-1]).astype(int)
    if min(x1 - x0, y1 - y0) < 20:
        return None
    exact = view(seen, marks(photo[y0:y1, x0:x1], 3 if (x1 - x0) * (y1 - y0) < 5e5 else 1, colour), MARKS)
    if exact is None:
        return None
    H, a, b = exact
    wide = [np.linalg.norm(p - p.mean(0), axis=1).mean() for p in (b, a)]
    return H @ np.array([[1.0, 0, -x0], [0, 1, -y0], [0, 0, 1]]), wide[0] / wide[1]


def straightened(want, got, colour):
    """got shifted smoothly to lie on want, and the largest shift in points"""
    flow = cv2.calcOpticalFlowFarneback(grey(want, colour), grey(got, colour), None, 0.5, 4, 21 * SCALE, 5, 7, 1.5, 0)
    flow = cv2.GaussianBlur(flow, (0, 0), 8 * SCALE)
    y, x = np.mgrid[:want.shape[0], :want.shape[1]].astype(np.float32)
    shift = np.percentile(np.hypot(flow[..., 0], flow[..., 1]), 95)
    return cv2.remap(got, x + flow[..., 0], y + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), shift


def coloured(want, got, area):
    """got in want's colours: one fit for the whole print, on both blurred"""
    a, b = (cv2.GaussianBlur(p, (0, 0), 2 * BLUR * SCALE) for p in (got, want))
    ones = np.ones((*area.shape, 1), np.float32)
    fit = np.linalg.lstsq(np.concatenate([a, ones], 2)[area], b[area], rcond=None)[0]
    return (np.concatenate([got, ones], 2) @ fit).astype(np.float32)


def alike(want, got, area):
    """the least of the three colours' likeness that differs at all in the print"""
    a, b = (cv2.GaussianBlur(p, (0, 0), BLUR * SCALE)[area] for p in (want, got))
    wide = a.std(0)
    return min(np.corrcoef(a[:, c], b[:, c])[0, 1] for c in range(3) if wide[c] > 0.3 * wide.max())


def place(at, scale):
    """where a place of the flat photo is in the picture `scale` times as fine: a point's middle, not its corner, is at whole numbers"""
    return (at + 0.5) * scale - 0.5


def trusted(want, got, area):
    """0 where got shows something else than want, and close round it, 1 elsewhere: a finger over one letter does not show in the likeness of the whole print"""
    a, b = (cv2.GaussianBlur(p, (0, 0), BLUR * SCALE) for p in (want, got))
    off = np.linalg.norm(a - b, axis=2) / max(want[area].std(0).max(), 1e-6)
    _, piece = cv2.connectedComponents((off > NEARLY).astype(np.uint8))
    other = np.isin(piece, np.unique(piece[off > WRONG]))
    wide = cv2.dilate(other.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ROUND * SCALE + 1,) * 2))
    return np.clip(1 - 2 * cv2.GaussianBlur(wide.astype(np.float32), (0, 0), SCALE), 0, 1)[..., None]


def laid(want, raw, area, colour):
    """(raw straightened and in want's colours, their likeness, the largest shift, how far each place is trusted). Twice where a place shows something else:
    that pulled the cloth round it askew and the colours off, so the second time want's own fills it"""
    got, shift = straightened(want, raw, colour)
    got = coloured(want, got, area)
    like, trust = alike(want, got, area), trusted(want, got, area)
    good = area & (trust[..., 0] > 0.5)
    if like >= SAME and trust[area].min() < 1 and good.any():
        raw = coloured(want, raw, good)
        got, again = straightened(want, raw * trust + want * (1 - trust), colour)
        shift = max(shift, again)
        got = coloured(want, got, good)
    return got, like, shift, trust


def larger(picture, photos, say=print):
    """picture: (colours, ink, area) as prints.even gives them. (the same, SCALE times as fine) where another photo shows the print larger;
    else as it was, and 1"""
    o, ink, area = picture
    ys, xs = np.where(area)
    y0, y1, x0, x1 = max(ys.min() - ROUND, 0), ys.max() + ROUND + 1, max(xs.min() - ROUND, 0), xs.max() + ROUND + 1
    flat, kept = o[y0:y1, x0:x1].astype(np.float32), []
    fine = cv2.resize(flat, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    where = cv2.resize(area[y0:y1, x0:x1].astype(np.uint8), fine.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    colour = int(np.argmax(flat.reshape(-1, 3).std(0)))
    seen = marks(flat, 3, colour)
    for photo in photos:
        found = plane(flat, seen, np.asarray(photo, np.float32), colour)
        if found is None or found[1] < GAIN:
            continue
        to = np.array([[SCALE, 0, place(0, SCALE)], [0, SCALE, place(0, SCALE)], [0, 0, 1]]) @ found[0]
        whole = cv2.warpPerspective(np.ones(np.shape(photo)[:2], np.uint8), to, fine.shape[1::-1])
        if not whole[where].all():
            continue
        got = cv2.warpPerspective(np.asarray(photo, np.float32), to, fine.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        got, like, shift, trust = laid(fine, got, where, colour)
        say(f"a photo shows the print {found[1]:.2f} times as large, {100 * like:.0f} % alike, bent by {shift / SCALE:.1f} points")
        if like >= SAME and shift <= BEND * SCALE:
            kept.append((found[1] * trust, trust, got))
    if not kept:
        return picture, 1
    out = cv2.resize(o.astype(np.float32), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(where.astype(np.float32), (0, 0), 1)
    # nothing outside the print's own area, nor where every photo shows something else
    share = np.clip(2 * soft - 1, 0, 1)[..., None] * np.max([t for _, t, _ in kept], axis=0)
    sure = sum(w for w, _, _ in kept)
    mean = np.where(sure > 0, sum(w * g for w, _, g in kept) / np.maximum(sure, 1e-6), fine)
    # what the flat photo can show stays its own: the others' white was bluish, their black spotted
    mean += cv2.GaussianBlur(fine - mean, (0, 0), BLUR * SCALE)
    there = out[y0 * SCALE:y1 * SCALE, x0 * SCALE:x1 * SCALE]
    there[:] = mean * share + there * (1 - share)
    size = out.shape[1::-1]
    ink = cv2.resize(ink.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    area = cv2.resize(area.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return (np.clip(out, 0, 255), ink, area), SCALE
