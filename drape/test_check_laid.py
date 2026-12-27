"""check_laid.py, and trouser_texture.py's way to it, on drawn photos of trousers of a check that is known (test_check_cloth.py draws them).
  (1) laid on the panels every point has the colour that the check has there: straight along the grain, beginning at the side seam where the photo's leg does;
      nothing of the photo itself comes through
  (2) the back's stripes lie as much nearer the side seam as was said; without a photo of its own the back is not given what was sewn on the front.
      A back with a photo of its own is laid as that shows it; a leg that does not show where its check begins is refused
  (3) a dark cord is found where it lies; a dark stripe of the check, a short dark place, a dark red stripe and a dark one across are none
  (4) what is to stand on the cloth is handed on: band, hem cord, nap, a pocket on its own panel, and a binding that goes on into the side seam
  (5) trouser_texture.py lays a check so, and other cloth row by row as before, each photo on its own side
Planted faults that must fail: see FAULTS. python drape/test_check_laid.py <seed>"""
import contextlib
import io
import os
import pathlib
import sys
from unittest import mock

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_cloth as C
import check_laid as L
import trouser_photo
import trouser_texture as T
from test_check_cloth import HALF, PER, TALL, check, near, photo

CORD, ROUGH = .36, 105      # of the darkest threads' brightness; of 255
FAULT = os.environ.pop("FAULT", "")
FAULTS = {
    "corner": (L, "return row, column, agree", "return 0, 0, agree"),
    "mirrored": (L, "way = 1 if side == trouser_photo.LEFT else -1\n        ahead", "way = 1\n        ahead"),
    "upside": (L, "np.round(r0 - (y - low[1])", "np.round(r0 + (y - low[1])"),
    "half": (L, "np.round(r0 - (y - low[1])", "np.round(r0 + one.shape[0] / 2 - (y - low[1])"),
    "ahead": (L, "if back and alone else 0 ", "if False else 0 "),
    "cords": (L, "max(2) < dark", "max(2) < 0"),
    "both": (L, "if not (back and alone):", "if True:"),
    "through": (L, "strips.append(cloth)", "strips.append(np.where(y[..., None] > high[1] - 4, shown, cloth))"),
    "dark": (L, "DARK[n - 1] if n else 0", "DARK[-1]"),
    "one": (L, "for side in (trouser_photo.LEFT, trouser_photo.RIGHT)]", "for side in (trouser_photo.LEFT,)]"),
    "low": (L, "(2, to), side)", "(2, 15), side)"),
    "margin": (L, "dark = DARKER * least", "dark = least"),
    "speck": (L, "LONG = 1.5 ", "LONG = .2 "),
    "long": (L, "LONG = 1.5 ", "LONG = 12. "),
    "red": (L, " & (shown[..., 0] < shown[..., 2] + GREY)", ""),
    "own": (L, "im, rows = photos[back]", "im, rows = photos[0]"),
    "turned": (L, "left != (back and not alone)", "left"),
    "blind": (L, "if alike < SEEN:", "if False:"),
    "bandless": (L, 'get("deep_cm", 0)', 'get("deep", 0)'),
    "cordless": (L, 'cord="hem_cord" in pattern', "cord=False"),
    "napless": (L, 'about.get("nap", [])', "[]"),
    "off the edge": (L, '- outward * p["from_side"]', '+ outward * p["from_side"]'),
    "outwards": (L, 'near - outward * p["wide"]', 'near + outward * p["wide"]'),
    "from the hem": (L, "high[1])) for p in", "low[1])) for p in"),
    "four": (L, 'if p["panel"] == n]', "]"),
    "other seam": (L, "layout.append((from_, x[0, 0], y[0, 0], corner))", "layout.append((from_, x[0, 0], y[0, 0], -corner))"),
    "caught inside": (L, "UV[q], outward)]", "UV[q], -outward)]"),
    "strict": (L, "SEEN = .15", "SEEN = .3"),
    "nearly all": (L, "DARKER = .7", "DARKER = .85"),
    "only black": (L, "DARKER = .7", "DARKER = .45"),
    "unread": (T, "if check is None:", "if True:"),
    "ground": (T, "(check_laid.on_cloth(a), of)", "(a, of)"),
}
if FAULT:
    module, a, b = FAULTS[FAULT]
    text = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), module.__file__, "exec"), module.__dict__)


def fits(seed, im, rows):
    """a darker photo of the same cloth: as much darker must a cord be, and cloth a quarter darker than the bare legs is still none"""
    ground, found = im.min(2, keepdims=True) > 235, []
    for much in (.6, .45):
        seen = np.where(ground, im, im * much).astype(np.uint8)
        with contextlib.redirect_stdout(io.StringIO()):
            found.append(L.darkness((seen, rows), TALL))
        assert not L.sewn_on(C.piece(seen, rows, PER) * .76, found[-1]).any(), (seed, "no margin for darker cloth elsewhere", much, found)
    assert .6 < found[1] / found[0] < .95, (seed, "a cord must be as dark in a dark photo as in a light one", found)


def corded(seed, bare, much):
    """a cord of a third of the brightness of the darkest threads is dark enough"""
    bare = bare.copy()
    bare[60:-60, 40:52] = CORD * np.percentile(bare.max(2), 3)
    assert L.sewn_on(bare, much)[90:-90, 44:48].min() > .8, (seed, "a cord as dark as the real one is not seen", much)


def dark(seed, r):
    """a check with a black stripe up it, on either leg and only high up it too, and a check without"""
    _, colour = check(r)
    for black in (None, "both", 0, 1):
        turn = iter((0, 1))      # photo() draws the left leg first

        def drawn(x, y):
            here = black == "both" or black == next(turn)
            return colour(x, y) * np.where(here & (x % 6 < 1) & ((black == "both") | (y > 25)), 0, 1)[..., None]
        im, rows, _ = photo(r, drawn)
        black = black is not None
        with contextlib.redirect_stdout(io.StringIO()) as said:
            much = L.darkness((im, rows), TALL)
        assert not L.sewn_on(C.piece(im, rows, PER), much).any(), (seed, "a stripe of the check is taken for a binding")
        assert (much > 0) != black and ("not kept" in said.getvalue()) == black, (seed, much, said.getvalue())
        if not black:
            fits(seed, im, rows)
            corded(seed, C.piece(im, rows, PER), much)


def sewn(seed, r):
    """a cord is kept; a dark stripe, a short dark place, a dark red one and a dark stripe across are not"""
    im = np.full((400, 400, 3), 120.) + r.normal(0, 3, (400, 400, 3))
    for (rows, columns), colour in (((slice(50, 250), slice(40, 46)), 20), ((slice(50, 250), slice(120, 126)), 70), ((slice(50, 70), slice(200, 206)), 20),
                                    ((slice(50, 250), slice(280, 286)), (30, 5, 5)), ((slice(300, 306), slice(50, 350)), 20)):
        im[rows, columns] = colour
    much = L.sewn_on(im, 50)
    assert much[60:240, 42:44].min() > .8, (seed, "the cord is lost")
    much[40:260, 30:56] = 0
    assert much.max() < .1, (seed, "taken for a cord", np.argwhere(much > .1).mean(0))


def rough(seed, r):
    """a leg that agrees with the check as little as the real photo's (by .28) is laid all the same"""
    (job, names, pattern, _), (_, colour) = panels(r), check(r)
    im, rows, _ = photo(r, colour)
    one, noise = C.read(im, rows, PER), nd.gaussian_filter(r.normal(0, 1, im.shape), (.8, .8, 0))
    worse = (im + ROUGH * noise / noise.std()).clip(0, 255).astype(np.uint8)
    agree = L.shows(worse, rows, PER, one, trouser_photo.LEFT, lambda up: 0 * up)[2]
    assert .2 < agree < .29, (seed, "this photo is not as rough as was meant", agree)
    L.laid(job, names, pattern, [(worse, rows)] * 2, one, np.full((1040, 1600, 3), 140, np.uint8), job["UV"] / 3 + .4, dict(front="a", back="a"))


def refused(seed, r):
    (job, names, pattern, _), (_, colour) = panels(r), check(r)
    one = C.read(*photo(r, colour)[:2], PER)
    plain = photo(r, lambda x, y: np.full((*np.shape(x), 3), 130.))[:2]
    try:
        L.laid(job, names, pattern, [plain] * 2, one, np.full((1040, 1600, 3), 140, np.uint8), job["UV"] / 3 + .4, dict(front="a", back="a"))
    except ValueError as e:
        assert "does not show" in str(e), e
    else:
        raise AssertionError((seed, "a check laid on by a leg that shows none"))


def panels(r):
    """four panels, their side seams leaning, the back's crotch further out: (job, names, pattern)"""
    names, V, UV, F, pid = ["f_l", "b_l", "b_r", "f_r"], [], [], [], []
    slope = r.uniform(0, .04)
    for k, n in enumerate(names):
        u, v = np.meshgrid(np.linspace(0, 1, 36), np.linspace(0, TALL, 126))      # points .8 cm apart, as a real panel's
        side = 1 if n[-1] == "l" else -1
        x = side * (u * HALF + (1 - u) * -3. * n.startswith("b") - slope * v * u)
        i = np.arange(35 * 125).reshape(125, 35) + np.arange(125)[:, None]
        at, flip = len(UV) * u.size, slice(None, None, side)
        F += [np.c_[i.ravel(), i.ravel() + 1, i.ravel() + 37][:, flip] + at, np.c_[i.ravel(), i.ravel() + 37, i.ravel() + 36][:, flip] + at]
        UV.append(np.c_[x.ravel(), v.ravel()] / 100)
        V.append(np.c_[x.ravel(), 0 * v.ravel(), v.ravel()] / 100)
        pid.append(np.full(u.size, k))
    job = dict(V=np.concatenate(V), UV=np.concatenate(UV), F=np.concatenate(F), pid=np.concatenate(pid))
    return job | dict(low=np.zeros(len(job["V"]))), ["pant_" + n for n in names], dict(elastic=dict(deep_cm=4.)), slope


def on_panels(seed, r):
    _, colour = check(r)
    job, names, pattern, slope = panels(r)
    im, rows, at = photo(r, colour, slope)      # a leg that narrows is cut across its stripes at the side
    behind = photo(r, colour, slope)
    one = C.read(im, rows, PER)
    U, ahead = job["UV"] * 100, dict(l=r.uniform(1, 3), r=r.uniform(1, 3))
    atlas, uv = np.full((1040, 1600, 3), (30, 220, 30), np.uint8), np.zeros((len(U), 2))      # the photo as it was laid: green, a black cord every 20 cm
    atlas[60:260, ::200] = 5
    atlas[60:260] = nd.minimum_filter(atlas[60:260], (1, 7, 1))
    right = np.isin(job["pid"], (2, 3))
    uv[:] = np.c_[(U[:, 0] + np.where(right, 35, 5) + 40 * job["pid"]) * 10 / 1600, (TALL - U[:, 1] + 2) * 10 / 1040]
    for alone in (True, False):
        about = dict(front="a", back="a" if alone else "b", back_ahead=ahead)
        tex, place, top = L.laid(job, names, pattern, [(im, rows), (im, rows) if alone else behind[:2]], one, atlas, uv, about)
        shown = tex[tuple((place[:, ::-1] * tex.shape[:2]).astype(int).clip(0, np.array(tex.shape[:2]) - 1).T)].astype(float)
        for k, n in enumerate(names):
            side, leg, own = 1 if n[-1] == "l" else -1, int(n[-1] == "l"), "_b_" in n and not alone
            leg, there = (1 - leg, behind[2]) if own else (leg, at)
            q = (job["pid"] == k) & (np.abs(U[:, 1] - 26) < 8)      # the repeat is read to 3 %: far from there it has slid
            inward = HALF - side * U[q, 0] + (ahead[n[-1]] if "_b_" in n and alone else 0)
            want = colour((-inward if leg else inward) + there[leg, 0], U[q, 1] + there[leg, 1])
            assert near(shown[q], want) > .8, (seed, n, "the check lies elsewhere", near(shown[q], want))
            green = tex[:, int(top["layout"][k, 0]):][:, :100].astype(float) @ [-1, 1, 0]      # the photo's is 190
            assert np.percentile(green, 99.5) < 170, (seed, n, "the photo comes through the check", green.max())
            cords = [top["tape_path"][top["tape_of"] == i] for i, own in enumerate(top["tape_panel"]) if own == k]
            assert bool(cords) == (not alone or "_f_" in n), (seed, n, "what is sewn on", len(cords), alone)
            for path in cords:
                under = TALL - path[:, 1]      # one beside the side seam goes on into it
                assert under.min() < 4.5 and under.max() > 23.5 and under.min() >= 0, (seed, n, "a cord cut short", under.min(), under.max())
                path = path[(under > 4) & (under < 24)]
                off = ((path[:, 0] + (35 if right[q].all() else 5) + 40 * k) / 20 + .5) % 1 - .5
                assert np.abs(off * 20).max() < .5, (seed, n, "a cord elsewhere")


def on_top(seed, r):
    (job, names, pattern, slope), (_, colour) = panels(r), check(r)
    im, rows, _ = photo(r, colour)
    pocket = dict(panel="pant_b_r", from_side=6, wide=13, top=5.5, low=17, round=3.5)
    about = dict(front="a", back="a", pockets=[pocket], nap=[[.03, .08, .06]])
    U, sign = job["UV"] * 100, np.array([1 if n[-1] == "l" else -1 for n in names])[job["pid"]]
    inward = sign * (sign * HALF - slope * U[:, 1] * sign - U[:, 0])      # cm from the side seam: 0 to HALF, the photo as it was laid
    atlas = np.full((1040, 400, 3), 130, np.uint8)
    y, x = np.mgrid[0:1040, 0:400] / 10
    atlas[(np.abs(x - 5 - (2.2 - .05 * (y - 14) ** 2)) < .35) & (np.abs(y - 14) < 5)] = 5      # a binding bowed towards the seam
    uv = np.c_[(inward + 5) * 10 / 400, (TALL - U[:, 1] + 2) * 10 / 1040]
    top = L.laid(job, names, pattern | dict(hem_cord={}), [(im, rows)] * 2, C.read(im, rows, PER), atlas, uv, about)[2]
    assert top["band"] == 4 and top["cord"] and np.array_equal(top["nap"], about["nap"]), (seed, "band, cord or nap")
    side = -HALF + slope * (TALL - (5.5 + 17) / 2)
    k, a, b, *rest = top["pocket"][0]
    assert len(top["pocket"]) == 1 and names[int(k)] == "pant_b_r" and rest == [5.5, 17, 3.5], (seed, "the pocket", top["pocket"])
    assert abs(a - (side + 6)) < .05 and abs(b - (side + 19)) < .05, (seed, "the pocket's place", a, b, side)
    for k in range(4):
        q = job["pid"] == k
        assert np.allclose(top["layout"][k, 1:3], [U[q, 0].min() - L.ROOM, TALL + L.ROOM]), (seed, "where the panel lies in the picture")
        assert abs(top["layout"][k, 3] - HALF * sign[q][0]) < .1, (seed, "its side seam at the hem")
    assert sorted(names[k][5] for k in top["tape_panel"]) == ["f", "f"], (seed, "the bindings", top["tape_panel"])
    for i, k in enumerate(top["tape_panel"]):
        path, s = top["tape_path"][top["tape_of"] == i], sign[job["pid"] == k][0]
        ends = HALF - slope * path[[0, -1], 1] - s * path[[0, -1], 0]
        assert np.abs(ends).max() < 1, (seed, "a binding that stops short of the side seam", ends)


def handed_on(seed, r):
    """drawn() reads the front, lays each photo on its own side with the dip, and hands on what was said"""
    job, names, pattern, _ = panels(r)
    photos, about, seen = [photo(r, check(r)[1])[:2] for _ in "ab"], dict(front="a", back="b", front_dip=7, back_ahead=dict(l=1)), []
    keep = lambda *a: seen.append(a) or (0, 0)
    with mock.patch.object(T, "laid", keep), mock.patch.object(L, "laid", lambda *a: seen.append(a)), contextlib.redirect_stdout(io.StringIO()):
        T.drawn(job, names, pattern, photos, about)
        first, last = seen
        assert first[4] == 7 and [of is mine[1] for (_, of), mine in zip(first[3], photos)] == [True] * 2, (seed, "the photos or the dip")
        far = [np.abs(a.astype(int) - mine[0]).sum(2)[200:600, 60:180].max() for (a, _), mine in zip(first[3], photos)]
        assert max(far) == 0, (seed, "another photo's cloth")
        assert not any((a.min(2) > 240).any() for a, _ in first[3]), (seed, "the ground came with the cloth")
        assert last[2] is pattern and last[3] is photos and last[7] is about, (seed, "not handed on")
        tall = np.ptp(job["UV"][:, 1] * 100)
        assert np.array_equal(last[4], C.read(*photos[0], (photos[0][1][1] - photos[0][1][0]) / tall)), (seed, "the back's check")
        plain = [photo(r, lambda x, y: np.full((*np.shape(x), 3), 130.))[:2]] * 2
        assert T.drawn(job, names, pattern, plain, about) == (0, 0, {}), (seed, "plain cloth")
        assert seen[-1][4] == 7 and len(seen) == 3, (seed, "plain cloth, or its dip")


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n in range(3):
        on_panels((start, n), np.random.default_rng((start, 50 + n)))
        dark((start, n), np.random.default_rng((start, 150 + n)))
        sewn((start, n), np.random.default_rng((start, 170 + n)))
    on_top(start, np.random.default_rng((start, 7)))
    rough(start, np.random.default_rng((start, 185)))
    refused(start, np.random.default_rng((start, 180)))
    handed_on(start, np.random.default_rng((start, 190)))
    print("ok 3 checks laid on their panels")
