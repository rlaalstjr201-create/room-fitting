"""The shoes stand on the ground before the trousers come down over them, as a foot goes into a trouser leg: toe first.
With the ground flat at first the hem lay on it, and the shoe rising under it rolled it up inside the leg (jeans22, jeans32); with the shoes level the front hem
landed on the tongue and slid forward or back by luck (jeans26-29). So a trouser job holds both poses, "shod" and "toe": python shoes_first.py <job.npz>"""
import sys

import numpy as np

import shoe
from ground_sheet import CUT, RINGS, height

FROM, STEEP = -.0316, .6      # m: from the ankle's middle forward; how much steeper the front falls away
UNDER, SOFT = .145, .02      # m: the shoe is as wide as it is below this, as wide as the ankle SOFT higher: it must fit under the waiting hem


def tubes(flat):
    """the points of the drawn-out ankles and of the ground"""
    return flat[:, 2] < CUT - 1e-6


def ahead(flat, y):
    """how far each point stands behind the middle of the ankle on its side; in front of it below zero"""
    edge, side = np.abs(flat[:, 2] - CUT) < 1e-6, flat[:, 0] > 0
    return y - np.where(side, flat[edge & side, 1].mean(), flat[edge & ~side, 1].mean())


def in_shoes(P):
    """P: ground_sheet.poses. The last pose with the ground risen into the photo's shoes and not only into the thickened foot"""
    flat, shod = P[1], P[2].copy()
    low = tubes(flat)
    share = 1 - flat[low, 2] / CUT
    was = (shod[low, 2] - flat[low, 2]) / np.maximum(share, 1e-6)
    tall = np.zeros(low.sum())
    for part in shoe.pair(shod, free=True).values():
        tall = np.maximum(tall, height(shod[low, :2], part["V"], part["F"]))
    shod[low, 2] = flat[low, 2] + share * np.maximum(was, tall)
    return shod


def standing(P):
    """the legs still lifted, the shoes already on the ground under the hem"""
    lifted, flat, shod = P
    low, out = tubes(flat), lifted.copy()
    out[low, 2] += (shod - flat)[low, 2]
    share = 1 - flat[:, 2] / CUT
    first = np.nonzero(low & (np.abs(share - 1 / RINGS) < 1e-4))[0]
    for leg in np.split(first, np.nonzero(np.diff(first) > 1)[0] + 1):
        for ring in range(RINGS):
            at = leg + ring * len(leg)
            w = np.clip((UNDER - out[at, 2]) / SOFT, 0, 1)[:, None]
            out[at, :2] = lifted[leg, :2] * (1 - w) + lifted[at, :2] * w
    return out


def toes_down(P, stand):
    """the standing shoes with their fronts dropped"""
    y = ahead(P[1], stand[:, 1])
    m, out = tubes(P[1]) & (y < FROM), stand.copy()
    out[m, 2] = np.maximum(stand[m, 2] - STEEP * (FROM - y[m]), .15 * stand[m, 2])
    return out


def add(J):
    """the job (a dict) with both poses; one that has them is left as it is"""
    if "shod" not in J:
        J["shod"] = standing(J["poses"].astype(float)).astype(np.float32)
    if "toe" not in J:
        J["toe"] = toes_down(J["poses"].astype(float), J["shod"].astype(float)).astype(np.float32)
    return J


if __name__ == "__main__":
    assert sys.argv[1].endswith(".npz"), "a job file ends in .npz: numpy would write another file beside this one"
    job = dict(np.load(sys.argv[1]))
    if not {"shod", "toe"} <= set(job):
        np.savez_compressed(sys.argv[1], **add(job))
        print("shoes stand first, toes down:", sys.argv[1])
