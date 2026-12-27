"""The front and the back of a pair of trousers are photographed apart, each a little lighter towards its own side. Dyed cloth is washed after it is sewn:
its fade runs on over the side seam. Here the two photos meet there: at each height both go to the tone between them, all of the way at the seam and none
beyond REACH from it. Only the tone moves; grain, stitches and whiskers stay as they were photographed. trouser_texture.py asks for it."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage import color

import trouser_photo

# shares of the trousers' height, which is about a metre
SEEN = .008, .03      # so far from the side the cloth's tone is read: beyond the seam's own stitches and shade
ALONG = .015      # evened that far up and down: a rivet or a loop is no fade
REACH = .1


def tones(lab, sides, column, inward):
    """for each row from the waist to the hem the middle colour of the cloth beside that edge"""
    tall = len(sides)
    at = sides[:, column].round().astype(int)[:, None] + inward * np.arange(round(SEEN[0] * tall), round(SEEN[1] * tall) + 1)
    return np.median(lab[np.arange(tall)[:, None], at], axis=1)


def met(photos):
    """photos: (front, back), each (picture, what trouser_photo.rows says) -> the same, their tones meeting at the side seams"""
    labs = [color.rgb2lab(im) for im, _ in photos]
    rows = [(top, bottom, sides) for _, (top, bottom, _, sides) in photos]
    new = [np.zeros_like(lab) for lab in labs]
    down = np.linspace(0, 1, max(len(sides) for *_, sides in rows))
    for ends in ((trouser_photo.LEFT, trouser_photo.RIGHT), (trouser_photo.RIGHT, trouser_photo.LEFT)):      # the wearer's right leg, then the left
        own = []
        for lab, (top, bottom, sides), column in zip(labs, rows, ends):
            seen = tones(lab[top:bottom + 1], sides, column, 1 if column == trouser_photo.LEFT else -1)
            own.append(np.stack([np.interp(down, np.linspace(0, 1, len(sides)), seen[:, k]) for k in range(3)], 1))
        step = gaussian_filter1d(own[1] - own[0], ALONG * len(down), axis=0, mode="nearest") / 2      # from the front's tone to the middle
        for to, (top, bottom, sides), column, sign in zip(new, rows, ends, (1, -1)):
            tall = len(sides)
            far = np.abs(np.arange(to.shape[1])[None] - sides[:, [column]]) / tall
            share = np.clip(1 - far / REACH, 0, 1)
            share = share ** 2 * (3 - 2 * share)
            here = np.stack([np.interp(np.linspace(0, 1, tall), down, step[:, k]) for k in range(3)], 1)
            to[top:bottom + 1] += sign * share[..., None] * here[:, None]
    done = []
    for (im, said), lab, add, (top, bottom, sides) in zip(photos, labs, new, rows):
        x = np.arange(im.shape[1])[None]
        on = np.zeros(im.shape[:2], bool)
        on[top:bottom + 1] = (x >= sides[:, [trouser_photo.LEFT]] - 1) & (x <= sides[:, [trouser_photo.RIGHT]] + 1)
        toned = (color.lab2rgb(lab + add).clip(0, 1) * 255).round().astype(np.uint8)
        done.append((np.where(on[..., None], toned, im), said))
    return done
