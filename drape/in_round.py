"""A garment photographed in the round (on an unseen dummy, filled out), not flat: its sides turn away from the camera, so its body looks
narrower than the chart's chest though the photo's scale is right. Four of nine shop photos were such: the body 0.66 to 0.87 of the
chart's, the shoulders 0.97 to 0.99 (2026-12-21). The shoulders say which it is: a wrong scale has them
off the chart as well. Then a print is as big as the length's scale makes it, on the front's middle."""
import numpy as np

AGREE_PCT = 5.0      # the shoulders to the chart's 어깨너비; the back's body to the front's
SAME_PCT = 3.0      # front and back, each at its own length: 0.1 to 1.6 on six garments


def shoulders(P, size, cm):
    """does the front photo show the chart's shoulder width at cm px a cm, its two sleeve seams' ends apart? P: flat_points.json"""
    ends = [P.get(f"sleeve_image_{s}", {}).get("S") for s in ("left", "right")]
    if not all(ends) or not size.get("어깨너비"):
        return False
    wide = np.hypot(*np.subtract(*ends)) / cm
    return bool(abs(wide / size["어깨너비"] - 1) * 100 <= AGREE_PCT)


def vouched(P, size, cm, shop, front_w, back_w):
    """do the shoulders go with the size chosen, or with another of the shop's at that one's own length? The photo need not show the size
    chosen, and which it shows cannot be told (m6120599 in L: 47.4 cm, the chart's 51). But a length read 3 to 11 % short looks like
    another size too (code review, 2026-12-24): so the back must be as wide for its length as the front. Without a back to read only
    the size chosen will do. back_w: () -> cm or None"""
    own = shoulders(P, size, cm)
    if not own and not any(s.get("총장") and shoulders(P, s, cm * size["총장"] / s["총장"]) for s in shop):
        return False
    back = back_w()
    return own if back is None else bool(abs(front_w / back - 1) * 100 <= SAME_PCT)


def width(m, size, neck_w, neck_top, body_width):
    """the body's width in cm on a photo's mask at that photo's own length, or None; the two readings are print_check's"""
    top, mid = neck_top(m, size["총장"], neck_w)
    if top is None:
        return None
    hem = np.nonzero(m[:, int(mid)])[0][-1] + 1
    return body_width(m, mid, hem, (hem - top) / size["총장"], size["총장"])[0]


def same_body(body_w, front_w):
    """the back's body as wide as the front's, that one known to be in the round"""
    return bool(front_w and body_w and abs(body_w / front_w - 1) * 100 <= AGREE_PCT)
