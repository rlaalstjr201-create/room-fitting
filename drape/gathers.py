"""An elastic waist, a turned-up hem and a patch pocket as they stand out of the cloth, for the picture. The solver's cloth wants to be narrower
along the elastic, but its points stand 9 mm apart and the gathers of a sewn-in elastic 7: they cannot fold. Here they are height over the
cloth, as deep as the cloth that is too much makes them: a wave whose length along its folds is the cut width and whose span is the worn one."""
import numpy as np
from scipy import ndimage as nd

PITCH = .7      # cm worn from gather to gather: read off the flat photo of a casual pair (oheshio_pants, 2026-12-26); no other was measured
UNEVEN = 1.8, .4      # rad and share: how much the gathers wander and differ, by eye
RUN = 2.2      # cm: under the band they run out into the leg
LAYER = .13      # cm: one more layer of cloth
PULL = .06      # cm: a row of stitches draws in so deep
ROWS = 1.6, 3.2      # cm under the edge: the stitching that holds the elastic
STITCH = .35, .22      # cm from stitch to stitch, its length
MOUTH = 1.8      # cm: the hem of a pocket's mouth
DARK = .38, .28      # shade in the hollow of a gather, along a row of stitches


def deep(ratio):
    """cm, half the height of a wave PITCH long whose length along it is 1 / ratio of its span"""
    x = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    steep = np.linspace(0, 3, 301)
    long = np.sqrt(1 + (steep[:, None] * np.cos(x)) ** 2).mean(1)
    return PITCH / (2 * np.pi) * np.interp(1 / ratio, long, steep)


def nap(shape, fine, sizes):
    """the raised fibres' mottling, as a factor of the light. sizes: (from, to, cm, how much of the light), what a close-up shows and the flat photo has lost"""
    r, out = np.random.default_rng(3).normal(0, 1, shape), np.ones(shape)
    for low, high, much in sizes:
        spots = nd.gaussian_filter(r, low * fine) - nd.gaussian_filter(r, high * fine)
        out += spots * much / spots.std()
    return np.clip(out, .3, 1.7)


def noise(r, shape, sigma):
    n = nd.gaussian_filter(r.normal(0, 1, shape), sigma)
    return n / n.std()


def band(u, y, tall, ratio, fine, r):
    """(height, shade) of a gathered band. u, y: cm along the waist and under its edge, both of the picture's shape; tall: cm of the band; ratio: worn to
    cut width"""
    wander, size = noise(r, u.shape, (1.6 * fine, 1.2 * fine)), noise(r, u.shape, (.7 * fine, 1. * fine))
    wave = np.cos(2 * np.pi * u * ratio / PITCH + UNEVEN[0] * wander) * np.clip(1 + UNEVEN[1] * size, .3, 1.8)
    fade = np.where(y < tall, 1, np.exp(-np.clip(y - tall, 0, None) / RUN))
    rows = np.clip(sum(np.exp(-((y - at) / .09) ** 2) for at in (*ROWS, tall) if at <= tall), 0, 1)
    high = LAYER * 2 * np.clip((tall - y) / .12, 0, 1) + deep(ratio) * wave * fade * (1 - .55 * rows) - PULL * rows
    return high, 1 - DARK[0] * fade * np.clip(-wave, 0, 1.3) / 1.3 - .22 * rows


def hem(u, up, tall):
    """(height, shade) of a hem turned up by `tall` cm and stitched: up: cm above its edge"""
    line = np.exp(-((up - tall + .15) / .07) ** 2)
    stitch = u % STITCH[0] < STITCH[1]
    return LAYER * np.clip((tall - up) / .1 + .5, 0, 1) - PULL * line, 1 - DARK[1] * line * (.45 + .55 * stitch) - .08 * np.exp(-np.abs(up) / .15)


def patch(x, y, box):
    """(height, shade) of a pocket laid on the cloth, its lower corners round, stitched close to its edge but for the mouth. x, y: cm, y down; box: its left
    and right, its top and bottom, its corners' radius"""
    left, right, top, low, r = box
    x = np.abs(x - (left + right) / 2) - (right - left) / 2
    side, under = x + r, y - low + r
    out = np.where((side > 0) & (under > 0), np.hypot(np.maximum(side, 0), np.maximum(under, 0)) - r, np.maximum(x, y - low))      # cm outside its edge
    here = y > top
    stitch = np.exp(-((out + .35) / .07) ** 2) * here + np.exp(-((y - top - MOUTH) / .07) ** 2) * (out < -.35)
    high = 2 * LAYER * np.clip(.5 - out / .16, 0, 1) * np.clip((y - top) / .08, 0, 1) - PULL * stitch
    beside = np.exp(-np.clip(out, 0, None) / .15) * (out > 0) * here
    over = np.exp(-np.clip(top - y, 0, None) / .15) * (y < top) * (x < 0)
    return high, 1 - .3 * stitch - .35 * beside - .3 * over
