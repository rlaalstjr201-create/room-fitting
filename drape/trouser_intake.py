"""Trousers never seen before, from the shop's page to a sewing pattern: no value is written by hand for one product.
The measures come from the size table, the kind of waist from the photos and words (trouser_read.py). What neither says is not guessed: the report names
what is missing and it stops there. product_build.py hands trousers over to build() here."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import trouser_job
import trouser_read
import waist_fit
from prep_panels_lib import panel_outline

HERE = Path(__file__).resolve().parent
NEEDED = ("총장", "허리단면", "엉덩이단면", "밑위", "밑단단면")      # what make_pants.py would otherwise fill in with a mean woman's
LEGS = ("밑위", "허벅지단면")      # only a garment with two legs has them; a skirt has a hip and a hem too
UPPER = ("어깨너비", "가슴단면", "소매길이")
FLAT = {"허리단면": (20, 78), "엉덩이단면": (30, 78)}      # cm: of a child's 10 years to a hip of 156 round; all round few adults have less than 78
CALLED = {      # as other shops name them
    "밑위": ("밑위길이", "앞밑위", "앞밑위길이"),
    "허벅지단면": ("허벅지", "허벅지너비"),
    "밑단단면": ("밑단", "밑단너비"),
    "허리단면": ("허리", "허리너비"),
    "엉덩이단면": ("엉덩이", "엉덩이너비", "힙", "힙단면", "힙너비"),
    "어깨너비": ("어깨", "어깨단면"),
    "가슴단면": ("가슴", "가슴너비"),
    "소매길이": ("소매", "소매기장", "화장"),
}
DEEP = 4      # cm: how deep an elastic band is. A usual one: the shop does not say
NEAR = 1      # cm: as near as a shop's own measures are to each other
MADE = ("chart.json", "pattern.json")


def by_our_names(row):
    """the size's measures under make_pants.py's names; a name of ours that is there already wins"""
    ours = {theirs: name for name, all_ in CALLED.items() for theirs in all_}
    return {ours[k]: v for k, v in row.items() if k in ours} | {k: v for k, v in row.items() if k not in ours}


def is_trousers(row):
    """row: one size of the table"""
    row = by_our_names(row)
    return any(k in row for k in LEGS) and not any(k in row for k in UPPER)


def wide(panel, up):
    """cm: the panel from side to side at that height"""
    lines = [np.asarray(e) for e in panel_outline(panel)]
    a, b = np.concatenate([e[:-1] for e in lines]), np.concatenate([e[1:] for e in lines])
    m = (a[:, 1] <= up) != (b[:, 1] <= up)
    x = a[m, 0] + (up - a[m, 1]) / (b[m, 1] - a[m, 1]) * (b[m, 0] - a[m, 0])
    return float(np.ptp(x))



def flat_wide(row):
    """why these are not widths of trousers laid flat, or None. A table may give them all round and not say so: the legs came out twice as wide"""
    out = [f"{k} {row[k]}" for k, (least, most) in FLAT.items() if not (isinstance(row[k], (int, float)) and least <= row[k] <= most)]
    if not out and row["허리단면"] > row["엉덩이단면"]:      # only one of them all round
        out = [f"a waist of {row['허리단면']} over a hip of {row['엉덩이단면']}"]
    return f"not flat widths: {', '.join(out)}" if out else None


def corners(panel):
    """of the panel's corners: (where the inside of the leg ends, the one after it up the middle seam, the one over the hem up the side)"""
    V = np.array(panel["vertices"], float)
    hem = set(np.nonzero(V[:, 1] < V[:, 1].min() + .5)[0])
    lines = [set(e["endpoints"]) for e in panel["edges"]]
    fork, side = sorted((k for e in lines if len(e & hem) == 1 for k in e - hem), key=lambda k: V[k, 1])
    middle = next(k for e in lines if fork in e and not e & hem for k in e - {fork})
    return V[fork], V[middle], V[side]


def measured(pattern):
    """what a shop would measure on the pattern laid flat, by the table's names; cm"""
    front, back = (pattern["panels"][n] for n in ("pant_f_r", "pant_b_r"))
    top, low = (f(v[1] for v in front["vertices"]) for f in (max, min))
    of_front, of_back = corners(front), corners(back)
    fork = of_front[0][1]
    hip = sum(abs(middle[0] - side[0]) for _, middle, side in (of_front, of_back))
    thigh, hem = (sum(wide(p, up) for p in (front, back)) / 2 for up in (fork - .01, low + .01))
    out = {"총장": top - low, "밑위": top - fork, "엉덩이단면": hip, "허벅지단면": thigh, "밑단단면": hem}
    if "elastic" not in pattern:
        out["허리단면"] = waist_fit.garment(pattern) / 2
    return out


def draw(folder, row, title, size, kind):
    """chart.json and pattern.json in the product's folder; (the pattern, or None, and what the drawing program said). kind: "elastic" or "fixed" """
    chart, made = (folder / n for n in MADE)
    chart.write_text(json.dumps({"name": title, "category": "bottom", "waist": kind, "sizes": {size: row}}, ensure_ascii=False), encoding="utf-8")
    line = [sys.executable, "-W", "ignore", HERE / "make_pants.py", "std", chart, size, made.with_suffix("")]
    run = subprocess.run([str(x) for x in line], cwd=HERE.parent, capture_output=True)
    said = (run.stdout + run.stderr).decode("utf-8", "replace").strip()
    if run.returncode or not made.exists():
        return None, said
    pattern = json.loads(made.read_text(encoding="utf-8"))
    if kind == "elastic":
        pattern["elastic"] = {"round_cm": 2 * row["허리단면"], "deep_cm": DEEP}
        made.write_text(json.dumps(pattern), encoding="utf-8")
    return pattern, said


def like_chart(rep, pattern, row, said):
    """the pattern against the table, measured anew and not as the drawing program did"""
    got = measured(pattern)
    off = {k: f"{got[k]:.1f} for {row[k]:g}" for k in got if k in row}
    ok = all(abs(got[k] - row[k]) <= NEAR for k in off)
    unsaid = "" if "허벅지단면" in row else f"; no thigh in the table, drawn {got['허벅지단면']:.1f}"
    rep.check("pattern as the chart says", ok, f"cm: {off}{unsaid}")
    warned = [line for line in said.splitlines() if line.startswith("WARNING")]
    rep.check("no warning from the drawing", not warned, "; ".join(warned)[:300] or "none")
    why = trouser_job.refused(pattern, 1)
    rep.check("every edge sewn", why is None, why or "yes")


def build(rep, folder, title, size, row, photos, read=trouser_read.read):
    """as far as an unseen pair gets by itself; every step's answer goes into rep, product_build.py's report"""
    for name in MADE:
        (folder / name).unlink(missing_ok=True)      # an earlier one must not pass for this one
    row = by_our_names(row)
    if not all([rep.check(f"chart has {k}", k in row, str(row.get(k))) for k in NEEDED]):
        return rep.save()
    why = flat_wide(row)
    if not rep.check("widths as laid flat", why is None, why or "yes"):
        return rep.save()
    if not rep.check("the page has photos", bool(photos), str(len(photos))):      # without them the reader has only the title to go by
        return rep.save()
    form = read(folder, title, photos)
    if not rep.check("it is a pair of trousers", form["kind"] in ("trousers", "shorts"), str(form["kind"])):
        return rep.save()
    if not rep.check("kind of waist read", form["waist"] is not None, str(form["waist"])):
        return rep.save()
    pattern, said = draw(folder, row, title, size, "elastic" if form["waist"] == "elastic" else "fixed")
    if not rep.check("pattern drawn", pattern is not None, "from the size table alone" if pattern else said[-300:]):
        return rep.save()
    like_chart(rep, pattern, row, said)
    # said whatever lies in the folder: those would be another size's, or made by hand
    rep.check("the rest of what trousers.py needs", False, "nothing makes these yet: photos.json, fabric.json, trousers.json")
    return rep.save(kind="trousers", chart=str(folder / "chart.json"))
