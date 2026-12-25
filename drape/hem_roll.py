"""Has a trouser leg's hem rolled up inside the leg? quality_gate.py's turned_up looks at sleeves and tops only, and at folds that lie outside; a hem
that went up inside looks tidy from without, the leg only too short and full at the ankle. Two pairs of jeans were taken for finished that way
(LOG.md, 2026-12-25: jeans22, back hems rolled 100 %).
Followed up along the cloth from a hem that hangs, one only rises; from a rolled one it first goes down to the fold. How far down is the roll.
Cloth that sags a little over a hem resting on the shoe, or lies on the floor, is none: that is why DEEP is not 0.
A hem curled up tightly, round less than 1 cm, hangs no lower than that and is not seen; none of the 79 worn jeans had one."""
import numpy as np
from scipy.spatial import cKDTree

DEEP = .02                      # m: a hem this far above the lowest cloth over it is rolled
FAR = np.arange(.01, .151, .005)  # m along the cloth: where that is looked for
SLANT = .15                     # m: a hem may be cut on a slant, or curved, this far up from the panel's lowest point


def hem(UV):
    """the points of one panel that have no cloth under them on the pattern"""
    under = cKDTree(UV).query(UV - [0, .02])[0]
    return np.nonzero((under > .016) & (UV[:, 1] < UV[:, 1].min() + SLANT))[0]


def rolled(V, UV, pid, names):
    """(share of the hem in %, panel, point) of the trouser panel that is rolled the most"""
    worst = (0.0, "", None)
    for k, name in enumerate(names):
        on = np.nonzero(pid == k)[0]
        if "pant" not in name or not len(on):
            continue
        edge, cloth = on[hem(UV[on])], cKDTree(UV[on])
        lowest = np.min([V[on[cloth.query(UV[edge] + [0, u])[1]], 2] for u in FAR], axis=0)
        roll = V[edge, 2] - lowest
        share = 100 * float((roll > DEEP).mean())
        if share > worst[0]:
            worst = (share, name, int(edge[roll.argmax()]))
    return worst
