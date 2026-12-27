"""trouser_trim.dressed(), which makes the picture of a checked pair's page, on the legs of test_trouser_trim.py.
  (1) the picture is the cloth times the relief's shade: darker in the gathers' hollows; a pocket on its own panel only, as far under the waist as was
      said, open above; the band lies higher than the leg under it
  (2) nap: on the picture as said; the light on a gather's two slopes is that of its height, not of one turned inside out
Planted faults that must fail: see FAULTS. python drape/test_trouser_dressed.py <seed>"""
import os
import pathlib
import sys

import numpy as np

FAULT = os.environ.pop("FAULT", "")
import gathers as G
import trouser_trim as P
from check_cloth import FINE
from test_trouser_trim import leg

FAULTS = {
    "unshaded": (P, "(tex * shade[..., None])", "(tex * 1.)"),
    "pocketless": (P, 'float(made["band"]), made["pocket"])', 'float(made["band"]))'),
    "everywhere": (P, "for p in pockets if p[0] == k)", "for p in pockets)"),
    "high": (P, "gathers.patch(x + over, top - y + down, box)", "gathers.patch(x + over, down, box)"),
    "aside": (P, "gathers.patch(x + over,", "gathers.patch(over,"),
    "napless": (P, 'shade * gathers.nap(shade.shape, FINE, made["nap"])', "shade"),
    "coarse": (P, "[::4, ::4]", "[::2, ::2]"),
    "inside out": (P, "cloth_pieces.bumps(nd", "cloth_pieces.bumps(-nd"),
    "light hollows": (G, "np.clip(-wave, 0, 1.3)", "np.clip(wave, 0, 1.3)"),
    "thin band": (G, "LAYER * 2 * np.clip((tall - y)", "0 * np.clip((tall - y)"),
    "any width": (P, "min(width_worn(V[q], UV[q]), 1)", ".7"),
    "hem's width": (P, "UV[:, 1] > UV[:, 1].max() - .15", "UV[:, 1] < UV[:, 1].min() + .15"),
}
if FAULT:
    module, a, b = FAULTS[FAULT]
    text = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), module.__file__, "exec"), module.__dict__)


def picture(rng):
    J, V, layout, shape = leg(rng)
    box = [2, layout[2, 1] + 5, layout[2, 1] + 16, 7, 18, 2.]      # its panel, its sides, its mouth and its end, how round
    made = dict(layout=layout, band=3.5, pocket=np.array([box]), nap=[], cord=False, tape_panel=[], tape_colour=np.zeros((0, 3)))
    high, shade = P.relief(J, V, layout, shape, 3.5, made["pocket"])
    pic, bumps, thick, tapes = P.dressed(J, V, made, np.full((*shape, 3), 200.))
    assert np.abs(pic[..., 0] - 200 * shade).max() <= 1, "the picture is not shaded"
    assert thick.shape == tuple(-(-n // 4) for n in shape) and tapes is None
    for k in range(4):
        above, col = layout[k, 2] - J["UV"][J["pid"] == k, 1].max() * 100, int(layout[k, 0])
        at = lambda down, over: (int((above + down) * FINE), col + int(over * FINE))
        assert np.isclose(high[at(12, 10)], 2 * G.LAYER * (k == 2), atol=.02), ("a pocket", k, high[at(12, 10)])
        assert k == 2 or high[at(11, 1)[0]:at(17, 1)[0], at(11, 1)[1]:at(11, 21)[1]].max() < .05, ("a pocket on another panel", k)
        assert k != 2 or high[at(6.6, 10)] < .1 < high[at(7.4, 10)], "the pocket's mouth"
        row = np.s_[at(.8, 2)[0], at(.8, 2)[1]:at(.8, 20)[1]]
        assert np.corrcoef(high[row], shade[row])[0, 1] > .5, ("light in the hollows", k)
        assert high[row].mean() > G.LAYER, ("no band", k, high[row].mean())
        lit = np.corrcoef(np.gradient(high[row]), bumps[row][:, 0].astype(float))[0, 1]
        assert lit < -.5, ("the relief is turned inside out", k, lit)      # a normal map's red falls where the cloth rises to the right
    nap = P.dressed(J, V, made | dict(nap=[(.06, .12, .05)]), np.full((*shape, 3), 200.))[0]
    assert np.abs(nap.astype(int) - pic).mean() > 3, "no nap"


def narrower(rng):
    """a waist drawn in to half its cut width over legs that are not: the gathers are the waist's"""
    J, V, _, _ = leg(rng)
    q = J["pid"] == 0
    UV, V = J["UV"][q] * 100, V[q].copy()
    waist, cut = UV[:, 1] > UV[:, 1].max() - .15, P.width_worn(V, UV)
    V[waist, :2] *= .5
    assert np.isclose(P.width_worn(V, UV), cut / 2), "the width is read elsewhere than at the waist"
    J, V, layout, shape = leg(rng)
    high = []
    for narrow in (1, .6):      # the worn width goes into the gathers: the more is drawn in, the higher they stand
        W = V.copy()
        for k in range(4):
            own = J["pid"] == k
            W[own, :2] = (W[own, :2] - W[own, :2].mean(0)) * narrow + W[own, :2].mean(0)
        got, above = P.relief(J, W, layout, shape, 3.5)[0], layout[0, 2] - J["UV"][J["pid"] == 0, 1].max() * 100
        high.append(got[int((above + 1.2) * FINE), 2 * FINE:20 * FINE].std())
    assert high[1] > 1.15 * high[0], ("the gathers do not know how narrow the waist is worn", high)


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    for _ in range(2):
        picture(rng)
        narrower(rng)
    print("ok the page's picture")
