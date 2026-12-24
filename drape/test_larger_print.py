"""larger_print.py: python drape/test_larger_print.py [seed]
A print of random letters on a random cloth is known finely; the flat photo shows it small, another photo larger, turned, seen askew, its cloth
a little bent and in other light. Then (1) the new picture is nearer to the fine one than the flat photo is, and as wide and high as the scale says,
in its place; (2) nothing outside the print's own area changes; the same with a photo whose colours are spotted; no place gets worse where a
spot is covered or one letter is another; (3) it stays as it was, scale 1, when the other photo shows other letters, the same no larger, only a
part of them, something lies over them, or no photo is there; a fold through them leaves it so, or is nearer all the same; (4) a place of the
flat photo is found again in the finer picture.
Faults planted in the file must be caught."""
import pathlib
import sys
import types

import cv2
import numpy as np

import cloth_pieces
import larger_print

FAULTS = (("GAIN = 1.15", "GAIN = 0.5"), ("SAME = 0.95", "SAME = -1"), ("BEND = 1.5", "BEND = 99"), ("if not whole[where].all():", "if False:"),
          ("return (np.concatenate([got, ones], 2) @ fit)", "return got"),
          ("mean += cv2.GaussianBlur(", "0 * cv2.GaussianBlur("),
          ("return cv2.remap(", "return got * 1 if True else cv2.remap("), ("mean * share + there * (1 - share)", "mean"),
          ("WRONG = 0.95", "WRONG = 99"), ("and trust[area].min() < 1", "and False"), ("shift = max(shift, again)", "shift = again"),
          ("NEARLY = 0.5", "NEARLY = 0.95"),
          ("np.maximum(sure, 1e-6), fine)", "np.maximum(sure, 1e-6), 0)"),
          ("ink = cv2.resize(", "ink = 0 * cv2.resize("),
          ("return (at + 0.5) * scale - 0.5", "return at * scale"))
FINE = 6      # the known picture's points for one of the flat photo's
# how far off the new picture may still be, of what the flat one is: 0.66 to 0.72 over 13 scenes; spots kept 0.75 to 0.89, colours not fitted up to 0.86
NEAR = {"larger": 0.74, "spotted": 0.74, "fold": 0.8, "spot": 0.8, "letter": 0.85}
# and how much further off than the flat picture at the worst place, in 255: 0.1; by a covered spot 1.9, by a letter that is another one 6.8 over 13 scenes.
WORST = {"larger": 1, "spotted": 1, "fold": 1, "spot": 3, "letter": 8}      # with every place trusted alike 6.8 to 15 by a spot, laid only once up to 9
# points of the finer picture round a spot that are neither the flat photo's nor the clean one's by 8 of 255: 376 at most, 476 and more with a black hole there
RIM = 420
SIZE = 150      # of the flat photo: its cloth's side; the print lies in the middle


def words(r):
    return ["".join(chr(r.integers(65, 91)) for _ in range(7)) for _ in range(3)]


def letters(lines, cloth, ink):
    """the print, FINE times as fine as the flat photo shows it"""
    a = np.zeros((SIZE * FINE, SIZE * FINE), np.uint8)
    for row, word in enumerate(lines):
        cv2.putText(a, word, (int(28 * FINE), int((55 + 22 * row) * FINE)), cv2.FONT_HERSHEY_TRIPLEX, 0.62 * FINE, 255, max(1, round(0.9 * FINE)), cv2.LINE_AA)
    w = (a / 255.0)[..., None]
    return (cloth * (1 - w) + ink * w).astype(np.float32)


def photo(fine, H, size, sigma):
    """the fine picture seen through H (its places to the photo's), each of the photo's points the mean over itself"""
    big = cv2.warpPerspective(fine, np.diag([3.0, 3, 1]) @ H, (size * 3, size * 3), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(cv2.GaussianBlur(big, (0, 0), 3 * sigma), (size, size), interpolation=cv2.INTER_AREA)


def view(r, times):
    """(H, size): the garment turned by up to 20 degrees, seen a little askew, the print `times` as large as in the flat photo"""
    k, t, size = times / FINE, r.uniform(-0.35, 0.35), int(SIZE * times * 1.5)
    to = lambda x, y: np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])
    turn = np.array([[k * np.cos(t), -k * np.sin(t), 0], [k * np.sin(t), k * np.cos(t), 0], [r.uniform(-4e-5, 4e-5), r.uniform(-4e-5, 4e-5), 1]])
    return to(size / 2, size / 2) @ turn @ to(-SIZE * FINE / 2, -SIZE * FINE / 2), size


def bent(a, by):
    """the picture with its cloth pushed sideways by up to `by` of its points, over a third of it"""
    y, x = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
    return cv2.remap(a, x + np.float32(by * np.sin(y / a.shape[0] * 9)), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def case(seed):
    """(picture as prints.even gives it, the fine print, the photos by name)"""
    r = np.random.default_rng(seed)
    cloth = r.uniform(30, 120, 3)
    ink = np.clip(cloth + r.uniform(70, 120, 3), 0, 255)
    lines = words(r)
    fine, other = letters(lines, cloth, ink), letters(words(r), cloth, ink)
    grain = lambda a: np.clip(a + r.normal(0, 1.5, a.shape), 0, 255).astype(np.float32)
    flat = grain(photo(fine, np.diag([1 / FINE, 1 / FINE, 1]), SIZE, 0.6))
    H, size = view(r, 1.8)
    light = lambda a: grain(a * r.uniform(0.75, 1.1) + r.uniform(-8, 8, 3))
    area = np.zeros((SIZE, SIZE), bool)
    area[36:106, 22:140] = True
    share = np.clip(np.linalg.norm(flat - cloth, axis=2) / np.linalg.norm(ink - cloth), 0, 1)
    part = light(photo(fine, H, size, 0.6))      # cut off just inside the print's own area, beside the last letter
    end = H @ [134 * FINE, 71 * FINE, 1]
    part = part[:, :int(end[0] / end[2])]
    small, less = view(r, 1.0)
    photos = dict(larger=light(photo(bent(fine, 0.6 * FINE), H, size, 0.6)),
                  other=light(photo(other, H, size, 0.6)), small=light(photo(fine, small, less, 0.6)), part=part,
                  fold=light(photo(bent(fine, 5 * FINE), H, size, 0.6)))
    covered = fine.copy()      # something of another colour lies over a third of the letters
    covered[40 * FINE:62 * FINE, 24 * FINE:138 * FINE] = r.uniform(0, 255, 3)
    photos["covered"] = light(photo(covered, H, size, 0.6))
    # a colour's own unevenness, as a pressed picture's
    spots = np.stack([cv2.GaussianBlur(r.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 6) for _ in range(3)], 2)
    photos["spotted"] = np.clip(photos["larger"] + 9 * spots / spots.std(), 0, 255).astype(np.float32)
    x, y = int(r.integers(30, 100)), int(r.integers(42, 58))
    spot = fine.copy()      # a finger's width of plain cloth colour over about one letter
    spot[y * FINE:(y + 12) * FINE, x * FINE:(x + 10) * FINE] = cloth
    photos["spot"] = light(photo(spot, H, size, 0.6))
    at, row = r.integers(7), r.integers(3)
    wide = lambda c: cv2.getTextSize(c, cv2.FONT_HERSHEY_TRIPLEX, 10, 1)[0][0]
    # the letters after it stay in their places
    others = [c for c in map(chr, range(65, 91)) if c != lines[row][at] and wide(c) == wide(lines[row][at])] or [" "]
    lines[row] = lines[row][:at] + others[r.integers(len(others))] + lines[row][at + 1:]
    photos["letter"] = light(photo(letters(lines, cloth, ink), H, size, 0.6))
    return (flat, share, area), fine, photos


def nearer(m, picture, fine, photos, name):
    """does the larger print of these photos lie nearer to the known one than the flat photo, and leave all round it alone? An error message, or None"""
    (o, ink, area), scale = m.larger(picture, photos, lambda *_: None)
    if scale == 1:
        return None if o is picture[0] and ink is picture[1] and area is picture[2] else "changed, but scale 1"
    if scale != m.SCALE or o.shape[:2] != (SIZE * scale, SIZE * scale) or ink.shape != area.shape or area.shape != o.shape[:2]:
        return "of another size than the scale says"
    truth = cv2.resize(fine, (SIZE * scale, SIZE * scale), interpolation=cv2.INTER_AREA)
    before = cv2.resize(picture[0], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    off = [np.sqrt(((q - truth)[area] ** 2).mean()) for q in (before, o)]
    here = [np.sqrt(cv2.GaussianBlur(((q - truth) ** 2).mean(2), (0, 0), 3 * scale)) for q in (before, o)]
    if (worst := (here[1] - here[0])[area].max()) > WORST[name]:
        return f"a place {worst:.0f} further off than in the flat photo"
    if abs(ink - cv2.resize(picture[1].astype(np.float32), ink.shape[::-1], interpolation=cv2.INTER_LINEAR)).max() > 0.01:
        return "another ink than the flat photo's"
    if off[1] > NEAR[name] * off[0]:
        return f"not nearer to the print: {off[0]:.1f} off before, {off[1]:.1f} after"
    if abs(o - np.clip(before, 0, 255))[~cv2.dilate(area.astype(np.uint8), np.ones((5, 5))).astype(bool)].max() > 0.01:
        return "something outside the print changed"
    return None


def whole_spot(m):
    """a square of plain cloth lies half over an ink of quite another colour and half over one nearly the cloth's: none of it is trusted, all far from it is"""
    want = np.full((200, 300, 3), (60, 90, 40), np.float32)
    want[60:140, 40:150] += 90
    want[60:140, 150:260, 0] += 0.75 * want.std((0, 1)).max()
    got = want.copy()
    got[80:112, 130:170] = want[0, 0]
    spot = np.zeros(want.shape[:2], np.uint8)
    spot[80:112, 130:170] = 1
    trust = m.trusted(want, got, spot < 2)[..., 0]
    return trust[spot > 0].max() < 0.01 and trust[cv2.dilate(spot, np.ones((61, 61))) == 0].min() > 0.99


def rim(m, picture, photos):
    """how many points beside a covered spot are neither as in the flat photo nor as without the spot"""
    flat = np.clip(cv2.resize(picture[0], None, fx=m.SCALE, fy=m.SCALE, interpolation=cv2.INTER_CUBIC), 0, 255)
    clean, spot = (m.larger(picture, [photos[name]], lambda *_: None)[0][0] for name in ("larger", "spot"))
    if not flat.shape == clean.shape == spot.shape:
        return 0
    return (np.maximum(np.minimum(flat, clean) - spot, spot - np.maximum(flat, clean)).max(2) > 8).sum()


def wrong(m, seed):
    """an error message, or None"""
    ramp = np.tile(np.arange(40, dtype=np.float32), (40, 1))      # each point's colour is its own place
    x, y = np.random.default_rng(seed).uniform(3, 36, (2, 50))
    fine = cv2.resize(ramp, None, fx=m.SCALE, fy=m.SCALE, interpolation=cv2.INTER_LINEAR)[..., None]
    if abs(cloth_pieces.sample(fine, m.place(x, m.SCALE), m.place(y, m.SCALE))[:, 0] - x).max() > 0.02:
        return "a place of the flat photo is not found again in the finer picture"
    picture, fine, photos = case(seed)
    for name in NEAR:
        if e := nearer(m, picture, fine, [photos["other"], photos[name]], name):
            return f"{name}: {e}"
    if not whole_spot(m):
        return "a part of a covered spot is trusted, or a place far from it is not"
    if (n := rim(m, picture, photos)) > RIM:
        return f"{n} points round a covered spot are neither the one photo's nor the other's"
    if m.larger(picture, [photos["larger"]], lambda *_: None)[1] == 1:
        return "the larger photo was not taken"
    for name in ("other", "small", "part", "covered", None):
        got, scale = m.larger(picture, [photos[name]] if name else [], lambda *_: None)
        if scale != 1 or got is not picture:
            return f"changed by {name or 'nothing'}"
    return None


def main(seed):
    seeds = [100, *range(10 * seed, 10 * seed + 3)]      # in 100 a fold is 98 % alike
    for s in seeds:
        if e := wrong(larger_print, s):
            sys.exit(f"seed {s}: {e}")
    text = pathlib.Path(larger_print.__file__).read_text(encoding="utf-8")
    for a, b in FAULTS:
        assert text.count(a) >= 1, f"no place for the fault {a}"
        m = types.ModuleType("mutant")
        exec(text.replace(a, b), m.__dict__)
        if not (seen := next((e for s in seeds if (e := wrong(m, s))), None)):
            sys.exit(f"a planted fault went unseen: {b}")
        print("caught:", b[:40], "|", seen)
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
