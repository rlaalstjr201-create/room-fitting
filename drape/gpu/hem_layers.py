"""Where a garment's cloth is not one plain layer: its turned-over hem, and cloth that wear has made softer up to some height. For both solvers.
m: garment_steps.Cloth, or anything with its UV (m), pid (the panel of each point) and inv (the welded point of each)."""
import numpy as np

FADE = .02      # m: over so much to each side the soft cloth goes over into the rest


def above_hem(m):
    """m: each point's height on its own panel, and the panel's own height"""
    n = m.pid.max() + 1
    low, top = (np.array([f(m.UV[m.pid == k, 1]) for k in range(n)])[m.pid] for f in (np.min, np.max))
    return m.UV[:, 1] - low, top - low


def bending(m, soft, hem):
    """per welded point: (how many times the cloth's own bending, how many layers are sewn together there). A hem is two layers held together: twice the
    weight and pull, 8 times the bending (ppf_cloth.py two_layers, as the tees)"""
    up, _ = above_hem(m)
    stiff, layers = np.ones(m.inv.max() + 1), np.ones(m.inv.max() + 1)
    if soft:
        stiff[m.inv] = np.interp(up, [soft[0] - FADE, soft[0] + FADE], [soft[1], 1])
    np.maximum.at(layers, m.inv, 1 + (up < hem))
    return stiff * layers ** 3, layers
