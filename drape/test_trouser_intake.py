"""trouser_intake.py on made-up size tables; the page's reader is a made-up one too.
  (1) a table is trousers' when it has a crotch or a thigh and no shoulder, chest or sleeve, also under other shops' names for them: not a skirt's, a top's
      or a jump suit's; trousers without a hip are trousers still
  (2) the pattern drawn has the table's length, waist, hip, hem, thigh and front rise, for shorts and long legs, from a rise of 20 to one of 38 cm, every
      edge sewn; only a waist gathered all round has an elastic, as round as the table's
  (3) what is missing is named and nothing is drawn; so are overalls and a waist that could not be read. An earlier pattern does not outlast it
  (4) a pattern drawn otherwise than the table says never passes, whichever measure it is, nor one with an open seam
  (5) what was drawn can be taken in at the waist, as every wearer's is, also with a high rise, a straight waist and a wide hem
Planted faults that must fail: FAULT=skirt, jumpsuit (taken for trousers), names (other names not known), slack (half the elastic), part (a part elastic
taken for a gathered one), stale (the earlier pattern left), blind (a pattern of another size passed), needs (a missing rise passed), warned (the
drawing's warning not told), unsewn (an open seam passed), overalls (drawn as trousers), unread (a waist nobody could read taken for
a fixed one), blank (asked without a photo), round (widths all round
taken), alone (only the waist all round), hip (not compared), shallow (darts of a high rise not seen), strict (a back 0.03 cm short at the side refused).
Run: python drape/test_trouser_intake.py <seed>"""
import concurrent.futures
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import back_waist
import trouser_intake as T

FAULTS = {"skirt": ("any(k in row for k in LEGS)", "True"),
          "jumpsuit": (" and not any(k in row for k in UPPER)", ""),
          "names": ("ours[k]: v for k, v in row.items() if k in ours", "k: v for k, v in row.items() if k in ours"),
          "slack": ('"round_cm": 2 * row', '"round_cm": row'),
          "part": ('form["waist"] == "elastic"', '"elastic" in form["waist"]'),
          "stale": ("(folder / name).unlink(missing_ok=True)", "pass"),
          "blind": ("<= NEAR for k in off", "<= 99 for k in off"),
          "needs": ('"엉덩이단면", "밑위", "밑단단면")', '"엉덩이단면", "밑단단면")'),
          "warned": ("not warned,", "True,"),
          "unsewn": ("why is None,", "True,"),
          "overalls": ('form["kind"] in ("trousers", "shorts")', "True"),
          "unread": ('form["waist"] is not None', "True"),
          "alone": ('if not out and row["허리단면"] > ', "if row['허리단면'] < 0 > "),
          "round": ("why = flat_wide(row)\n", "why = None\n"),
          "blank": ("bool(photos), str", "True, str"),
          "hip": ('"엉덩이단면": hip, ', ""),
          "shallow": None,
          "strict": None}
FAULT = os.environ.pop("FAULT", "")
if FAULT == "shallow":
    back_waist.DEEP = 20
elif FAULT == "strict":
    back_waist.EASE = back_waist.SAME
elif FAULT:
    source = (HERE / "trouser_intake.py").read_text(encoding="utf-8")
    old, new = FAULTS[FAULT]
    assert source.count(old) == 1, FAULT
    exec(compile(source.replace(old, new), T.__file__, "exec"), T.__dict__)
LAST = "the rest of what trousers.py needs"      # nothing makes the photos' and the fabric's files yet


class Report:
    def __init__(self):
        self.bad, self.saved = [], False

    def check(self, name, ok, detail):
        self.bad += [] if ok else [f"{name}: {detail}"]
        return ok

    def save(self, **_):
        self.saved = True


def built(folder, row, waist="fixed", kind="trousers", photos=("1.jpg",)):
    report = Report()
    T.build(report, folder, "바지", "M", row, photos, lambda *_: {"kind": kind, "waist": waist})
    assert report.saved, "the report is not saved"
    return report.bad


def table(rng, rise, long, gathered):
    """a size table such as a shop gives: every measure to half a centimetre"""
    hip = rng.uniform(45, 62)
    waist = hip * (rng.uniform(.55, .7) if gathered else rng.uniform(.7, .84))
    thigh = hip * rng.uniform(.65, .7)
    hem = rng.uniform(16, 30) if long > 80 else thigh - rng.uniform(1, 4)      # shorts end where the leg is wide yet
    row = {"총장": long, "허리단면": waist, "엉덩이단면": hip, "허벅지단면": thigh, "밑위": rise, "밑단단면": hem}
    return {k: round(2 * v) / 2 for k, v in row.items()}


def kinds(rng):
    for _ in range(300):
        pants = table(rng, 28, 100, False)
        lacks = [k for k in (*T.LEGS, "엉덩이단면") if rng.random() < .5][:2]
        row = {k: v for k, v in pants.items() if k not in lacks or k == "밑위" and "허벅지단면" in lacks}
        if rng.random() < .5:
            row = {str(rng.choice(T.CALLED.get(k, (k,)))): v for k, v in row.items()}
        assert T.is_trousers(row), f"not taken for trousers: {list(row)}"
        assert not T.is_trousers({k: v for k, v in pants.items() if k not in T.LEGS}), "a skirt taken for trousers"
        over = str(rng.choice(T.UPPER))
        over = str(rng.choice((over, *T.CALLED[over])))
        assert not T.is_trousers(pants | {over: 50}), f"taken for trousers with {over}"


def drawn(folder, row, waist):
    folder.mkdir()
    theirs = {T.CALLED[k][0] if k in T.CALLED and waist != "fixed" else k: v for k, v in row.items()}
    bad = built(folder, theirs, waist)
    assert len(bad) == 1 and bad[0].startswith(LAST), f"{waist} {theirs}: {bad}"
    pattern = json.loads((folder / "pattern.json").read_text(encoding="utf-8"))
    V = np.array(pattern["panels"]["pant_f_r"]["vertices"], float)
    assert abs(np.ptp(V[:, 1]) - row["총장"]) < 1 and np.abs(V[:, 1].max() - V[:, 1] - row["밑위"]).min() < .5, f"no corner {row['밑위']} below the waist"
    if waist != "elastic":
        back_waist.fit(pattern, 4)
    gum = pattern.get("elastic")
    assert bool(gum) == (waist == "elastic") and (not gum or abs(gum["round_cm"] - 2 * row["허리단면"]) < .1), f"{waist}: {gum} for {row['허리단면']}"


def spoilt(folder, row):
    """the same product again, with what nothing can be drawn from"""
    def named(why, bad):
        assert len(bad) == 1 and bad[0].startswith(why), f"{why}: {bad}"
        assert not (folder / "pattern.json").exists(), f"{why}: an earlier pattern is still there"
        (folder / "pattern.json").write_text("{}", encoding="utf-8")
    named("it is a pair of trousers", built(folder, row, kind="overalls"))
    named("the page has photos", built(folder, row, photos=()))
    named("kind of waist read", built(folder, row, waist=None))
    for k in ("총장", "허리단면", "엉덩이단면", "밑위", "밑단단면"):
        named(f"chart has {k}", built(folder, {a: b for a, b in row.items() if a != k}))
    named("widths as laid flat", built(folder, row | {k: 2 * row[k] for k in ("허리단면", "엉덩이단면")}))
    named("widths as laid flat", built(folder, row | {"허리단면": 0}, waist="elastic"))
    named("widths as laid flat", built(folder, row | {"허리단면": row["엉덩이단면"] + 1}, waist="elastic"))
    named("widths as laid flat", built(folder, row | {"엉덩이단면": "?"}))
    named("pattern drawn", built(folder, row | {"밑위": "?"}))


def otherwise(folder, row):
    """a drawing that does not keep to the table"""
    pattern = json.loads((folder / "pattern.json").read_text(encoding="utf-8"))
    whole = T.draw
    changes = [({k: v + 2.5}, "", k) for k, v in row.items()]
    for change, said, word in (*changes, ({}, "WARNING: the leg is wider", "wider")):
        T.draw = lambda *_, said=said: (pattern, said)
        bad = built(folder, row | change)
        T.draw = whole
        assert any(word in b for b in bad), f"passed: {change} {said}"
    pattern["stitches"].pop()
    T.draw = lambda *_: (pattern, "")
    bad = built(folder, row)
    T.draw = whole
    assert any("every edge sewn" in b for b in bad), "an open seam passed"


def main(seed):
    rng = np.random.default_rng(seed)
    kinds(rng)
    long = rng.uniform(94, 113, 3)
    made = [(20, 104, "fixed"), (38, long[0], "part elastic"), (rng.uniform(26, 34), long[1], "elastic"), (29, rng.uniform(43, 55), "fixed")]
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(3) as pool:
        cases = [(Path(tmp) / str(i), table(rng, rise, cm, waist == "elastic"), waist) for i, (rise, cm, waist) in enumerate(made)]
        straight = {"총장": 107.5, "허리단면": 44.5, "엉덩이단면": 47.5, "허벅지단면": 29.5, "밑위": 35.5, "밑단단면": 31.5}
        cases.append((Path(tmp) / "straight", straight, "fixed"))
        list(pool.map(lambda c: drawn(*c), cases))
        otherwise(*cases[0][:2])
        spoilt(*cases[0][:2])
    print("ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
