"""trousers.py with every step only played: random products, bodies and first steps.
  (1) each step runs after those whose files it reads, and is given files that are there
  (2) it ends at the first step that fails or leaves nothing, says which, and runs none after it
  (3) begun at a later step it runs that one and all after it; what an earlier build left of these is gone before the
      first of them runs, so that after a failure nobody goes on with it
  (4) a body, a file or a hem that cannot be, and a later step for another body than the job's, are refused, and nothing made earlier is lost
Planted faults that must fail: FAULT=on (goes on after a failure), old (an earlier result taken for this one's), later (only the first step's thrown
away), order (cleared before it is worn), lost (nothing refused), early (the old job keeps its name), blind (the pictures not
looked for), unworn (nor those of someone in them), whose (another body's job taken), first
(always from the beginning), bare (the page shows the body as it wears them), folded (the photo laid on
the folded pattern), belt (an elastic waist not settled), slow (one with a belt settled). Run: python drape/test_trousers.py <seed>"""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAULT = os.environ.pop("FAULT", "")
import test_trouser_edges as drawn
import trousers as T

FAULTS = {"on": ("if code or not made.exists():", "if False:"), "old": ("        made.unlink(missing_ok=True)", "        pass"),
          "early": ("    if first == \"job\":\n        (out / \"of.json\").unlink(missing_ok=True)", "    if True:\n        pass"),
          "blind": ("(shots[\"front\"], shots[\"back\"], *(", "(\"photos.json\", *("),
          "unworn": ("shots.get(\"worn\", {}).values()", "[]"), "lost": ("    if why:", "    if False:"),
          "whose": ("made == [str(product), body]", "True"),
          "later": ("for _, _, made in steps:", "for _, _, made in steps[:1]:"),
          "order": ("sew, *hung, clear,\n", "sew, clear, *hung,\n"),
          "belt": ('.get("elastic"):', '.get("belt"):'), "slow": ('.get("elastic"):', '.get("elastic", True):'),
          "folder": ("            shutil.rmtree(made.parent, ignore_errors=True)", "            pass"),
          "first": ("steps[names.index(first):]", "steps"), "bare": ("{body}_down", "{body}"),
          "folded": ('about.get("photo_pattern", about["pattern"])', 'about["pattern"]')}
if FAULT:
    text = pathlib.Path(T.__file__).read_text(encoding="utf-8")
    assert text.count(FAULTS[FAULT][0]) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(*FAULTS[FAULT]), T.__file__, "exec"), T.__dict__)


def shop(product, r):
    """a product's folder, and what its trousers.json says -> (that, its steps in order)"""
    product.mkdir(parents=True)
    for f in ("photos.json", "cloth.json", "flat.json"):
        (product / f).write_text("{}")
    held = dict(elastic=dict(round_cm=60, deep_cm=4)) if r.random() < .5 else [{}, dict(elastic=None)][r.integers(2)]
    (product / "pattern.json").write_text(json.dumps(drawn.trousers(r)[0] | held))
    (product / "photos.json").write_text(json.dumps(dict(front="cloth.json", back="flat.json")))      # any files: no step reads them here
    (product / "typo.json").write_text(json.dumps(dict(front="cloth.json", back="none.png")))
    (product / "gone.json").write_text(json.dumps(dict(front="cloth.json", back="flat.json", worn=dict(back=dict(file="none.jpg", top=.1, bottom=.9)))))
    about = dict(pattern="pattern.json", photos="photos.json", fabric="cloth.json", hem_cm=2.5)
    if r.random() < .5:
        about["photo_pattern"] = "flat.json"
    (product / "trousers.json").write_text(json.dumps(about), encoding="utf-8")
    return about, ["job", "texture", "sew", "wear", *["settle"] * bool(held.get("elastic")), "clear", "page"]


def check(seed, r, root):
    here = root / "drape"
    product = root / "products" / f"p{seed[1]}"
    about, steps = shop(product, r)
    for b in ("b", "b_straight", "b_down"):
        (root / "runs" / b).mkdir(parents=True, exist_ok=True)
        (root / "runs" / b / "fitted.npz").write_text("")
    (root / "viewer").mkdir(exist_ok=True)
    first, bad, how = str(r.choice(steps)), str(r.choice([*steps, "none"])), str(r.choice(["fails", "leaves nothing"]))
    name = f"n{seed[1]}"
    with mock.patch.multiple(T, HERE=here, ROOT=root):
        plan = T.plan(product, "b", name)
    made = {step: path for step, _, path in plan}
    assert list(made) == steps, (seed, "the steps", list(made))
    for step in steps:      # an earlier build's
        made[step].parent.mkdir(parents=True, exist_ok=True)
        made[step].write_text("old")
    (here / "out_trousers" / name / "of.json").write_text(json.dumps([str(product), "b"]))
    not_begun(seed, product, name, made, about, root)
    ran = []

    def play(line, cwd):
        step = steps[[[str(a) for a in x[1]] for x in plan].index([str(a) for a in line[3:]])]
        ran.append(step)
        assert not made[step].exists(), (seed, step, "an earlier result is still there")
        assert "gpu" not in str(line[3]) or not made[step].parent.exists(), (seed, step, "the sender would refuse this folder")
        for a in line[4:]:
            path = pathlib.Path(str(a))
            assert not path.is_absolute() or path == made[step] or path.exists(), (seed, step, "is given what is not there", path)
        made[step].parent.mkdir(exist_ok=True)      # a sender makes the folder of its results, and refuses one that is there
        if step != bad or how == "fails":
            made[step].write_text("new")
        return types.SimpleNamespace(returncode=int(step == bad and how == "fails"))
    said = None
    with mock.patch.multiple(T, HERE=here, ROOT=root), mock.patch.object(T.subprocess, "run", play), contextlib.redirect_stdout(io.StringIO()):
        try:
            T.main(product, "b", name, first)
        except SystemExit as e:
            said = str(e)
    want = steps[steps.index(first):]
    if bad in want:
        want = want[:want.index(bad) + 1]
    left = [s for s in steps[steps.index(first):] if made[s].exists() and made[s].read_text() == "old"]
    assert not left, (seed, "an earlier build's are left", left)
    assert ran == want, (seed, "ran", ran, "wanted", want)
    assert (said is None) == (bad not in want) and (said is None or f"stopped at {bad}" in said), (seed, bad, how, said)
    wired(seed, plan, made, root)
    assert str(product / about.get("photo_pattern", "pattern.json")) in [str(a) for a in plan[1][1]], (seed, "another pattern under the photo")


def not_begun(seed, product, name, made, about, root):
    (root / "runs" / "c").mkdir(exist_ok=True)
    for b in ("c", "c_straight", "c_down"):      # another body that is there
        (root / "runs" / b).mkdir(exist_ok=True)
        (root / "runs" / b / "fitted.npz").write_text("")
    note = product / "trousers.json"
    for what, given, first, change in (("no such body", "bb", "job", {}), ("a hem of 0", "b", "job", {"hem_cm": 0}),
                                       ("no fabric", "b", "job", {"fabric": "none.json"}), ("no picture", "b", "texture", {"photos": "typo.json"}),
                                       ("no picture worn", "b", "texture", {"photos": "gone.json"}),
                                       ("another body", "c", "page", {}), ("another body", "c", "clear", {})):
        note.write_text(json.dumps(about | change), encoding="utf-8")
        fails = mock.patch.object(T.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=1))
        with mock.patch.multiple(T, HERE=root / "drape", ROOT=root), fails:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    T.main(product, given, name, first)
                except SystemExit as e:
                    assert "stopped at" not in str(e), (seed, what, "was begun", e)
                else:
                    raise AssertionError((seed, what, "was not refused"))
        assert all(p.exists() for p in made.values()), (seed, what, "what was made earlier is lost")
    note.write_text(json.dumps(about), encoding="utf-8")
    of = root / "drape" / "out_trousers" / name / "of.json"
    was = of.read_text()

    def held(self, **_):      # another program holds the old results
        if self.suffix == ".npz":
            raise PermissionError(self)
        os.unlink(self)
    with mock.patch.multiple(T, HERE=root / "drape", ROOT=root), mock.patch.object(pathlib.Path, "unlink", held):
        try:
            T.main(product, "c", name)
        except PermissionError:
            pass
    assert not of.exists(), (seed, "the old job goes by the new body's name", of.read_text())
    of.write_text(was)


def wired(seed, plan, made, root):
    """which file each step reads of the others'"""
    given = {step: [str(a) for a in line] for step, line, _ in plan}
    settle = ["settle"] if "settle" in made else []
    needed = {"texture": ["job"], "sew": ["job"], "wear": ["job", "sew"], "clear": ["job", *(settle or ["wear"])], "page": ["job", "clear"]}
    for step, needs in (needed | {s: ["job", "wear"] for s in settle}).items():
        assert all(str(made[n]) in given[step] for n in needs), (seed, step, "does not read", needs)
    assert given["job"][2:5] == [str(root / "runs" / "b"), str(root / "runs" / "b_straight"), "2.5"], (seed, "the bodies or the hem", given["job"])
    assert str(root / "runs" / "b_down") in given["page"], (seed, "the picture's body")
    assert given["texture"][3] == str(root / "products" / f"p{seed[1]}" / "photos.json"), (seed, "the photos")
    assert all(given[s][4].endswith("cloth.json") for s in ("sew", "wear", *settle)), (seed, "the fabric")
    assert len({str(p) for p in made.values()}) == len(made), (seed, "two steps leave one file")


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with tempfile.TemporaryDirectory() as folder:
        for n in range(60):
            check((start, n), np.random.default_rng((start, n)), pathlib.Path(folder).resolve())
    for bad in ("", "../x", "my_jeans", "A", "-a"):
        try:
            T.main("nowhere", "b", bad)
        except SystemExit:
            continue
        raise AssertionError(f"the name {bad!r} was let through")
    print("ok 60 pairs of trousers made step by step")
