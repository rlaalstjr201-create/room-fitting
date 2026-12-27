"""trouser_read.py with a made-up reader in Claude's place (no call is made).
  (1) what two of the answers say stands, whatever the third says; what no two say is null and is named
  (2) an answer that was not among the choices, or names a picture that is not there, never stands; true is not 1
  (3) a third time is asked only where the two disagree; the same title and photos are not asked again, others are, and so is
      what was not agreed on
  (4) every photo is cut into pictures no taller than can be read, nothing of it lost, and each picture knows its photo
  (5) a reader that fails breaks it off, and nothing is kept
Planted faults that must fail: FAULT=first (the first answer stands), any (a choice nobody offered), true (true taken for 1), always (asked again although
known), stale (kept for other photos), stuck (what was not agreed on never asked again),
black (a clear ground), whole (long photos not cut), lost (the last piece left out).
Run: python drape/test_trouser_read.py <seed>"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trouser_read as T

FAULTS = {"first": ("collections.Counter(said).most_common(1)[0]", "(said[0], 2)"), "any": ("return said[0] if said else None", "return value"),
          "true": ("type(c) is type(value) and ", ""), "always": ("if kept.exists():", "if False:"), "stale": ('old.get("of") == of and ', ""),
          "stuck": (' and not old["not_agreed"]', ""),
          "black": ('im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)', "im = im"),
          "whole": ("pieces = max(1, -(-im.height // TALL))", "pieces = 1"), "lost": ("for j in range(pieces):", "for j in range(max(1, pieces - 1)):")}
FAULT = os.environ.pop("FAULT", "")
if FAULT:
    source = (HERE / "trouser_read.py").read_text(encoding="utf-8")
    old, new = FAULTS[FAULT]
    assert source.count(old) == 1, FAULT
    exec(compile(source.replace(old, new), T.__file__, "exec"), T.__dict__)
KEYS = (*T.CHOICES, *T.PHOTOS)


def a_value(rng, key, names):
    """one of the answers there are, and now and then something else"""
    if rng.random() < .15:
        return [None, "blue", 7, "nowhere.jpg", 1, True][rng.integers(6)]
    from_ = T.CHOICES.get(key) or tuple(names)
    return from_[rng.integers(len(from_))]


def right(key, value, names):
    choices = [repr(c) for c in T.CHOICES.get(key, names)]
    return value is None or repr(value) in choices


def votes(rng):
    names = ["00a.jpg", "01a.jpg", "01b.jpg"]
    for _ in range(300):
        answers = [{k: a_value(rng, k, names) for k in KEYS} for _ in range(3)]
        for k in KEYS:
            if rng.random() < .5:
                answers[2][k] = answers[1][k]
        form, open_ = T.settled(answers, names)
        for k in KEYS:
            said = [repr(a[k]) if right(k, a[k], names) else "None" for a in answers]
            most = max(said, key=said.count)
            want = most if said.count(most) > 1 else "None"
            assert repr(form[k]) == want, f"{k}: {form[k]!r} of {[a[k] for a in answers]}"
            assert (k in open_) == (said.count(most) < 2), f"{k} open: {k in open_}, {said}"


def photos(rng, folder):
    out = []
    for i in range(int(rng.integers(1, 4))):
        size = int(rng.integers(300, 1500)), int(rng.integers(200, 5000))
        ramp = np.linspace(0, 255, size[1]).astype(np.uint8)
        Image.fromarray(np.repeat(np.repeat(ramp[:, None, None], size[0], 1), 3, 2)).save(folder / f"{i}.png")
        out.append(folder / f"{i}.png")
    clear = Image.new("RGBA", (int(rng.integers(20, 200)), T.TALL * 30), (0, 0, 0, 0))      # as long as a page of details, and nothing on it
    clear.save(folder / "clear.png")
    return out


def pieces(rng, folder):
    given, to = photos(rng, folder), folder / "cut"
    to.mkdir()
    names = T.cut(given, to)
    assert set(names) == {p.name for p in to.iterdir()}
    apart = folder / "clear"
    apart.mkdir()
    blank = T.cut([folder / "clear.png"], apart)
    assert len(blank) == 30 and all(np.asarray(Image.open(apart / n)).min() > 250 for n in blank), "a clear ground is not white"
    for photo in given:
        mine = [np.asarray(Image.open(to / n).convert("L"), float)[:, 5] for n, of in sorted(names.items()) if of == photo.name]
        assert all(len(m) <= T.TALL for m in mine), "a picture too tall to read"
        all_ = np.concatenate(mine)
        assert all_[0] < 4 and all_[-1] > 251 and np.abs(np.diff(all_)).max() < 6, f"{photo.name}: something is lost"


def asking(rng, folder):
    given, calls = photos(rng, folder), []
    agree = {k: a_value(rng, k, ["00a.jpg"]) for k in KEYS}
    odd = agree | {"waist": "elastic"}
    agree["waist"] = "fixed"

    def reader(pictures, prompt):
        calls.append([p.name for p in pictures])
        return dict(replies[(len(calls) - 1) % len(replies)])
    replies = [agree]
    first = T.read(folder, "바지", given, reader)
    assert len(calls) == 2 and first["waist"] == "fixed" and T.read(folder, "바지", given, reader) == first and len(calls) == 2, f"{len(calls)} questions"
    replies = [agree, odd, agree]
    calls.clear()
    Image.new("RGB", (400, 400)).save(given[0])
    assert T.read(folder, "바지", given, reader)["waist"] == "fixed" and len(calls) == 3, f"{len(calls)} questions for other photos"

    replies = [agree, odd, agree | {"waist": "part elastic"}]
    calls.clear()
    Image.new("RGB", (400, 300)).save(given[0])
    assert T.read(folder, "바지", given, reader)["not_agreed"] == ["waist"]
    replies = [agree]
    assert T.read(folder, "바지", given, reader)["waist"] == "fixed", "what was not agreed on is not asked again"

    def broken(*_):
        raise RuntimeError("no reading")
    (folder / "read.json").unlink()
    try:
        T.read(folder, "바지", given, broken)
        raise AssertionError("a failed reading went on")
    except RuntimeError:
        assert not (folder / "read.json").exists(), "a failed reading was kept"


def main(seed):
    rng = np.random.default_rng(seed)
    votes(rng)
    for i in range(6):
        with tempfile.TemporaryDirectory() as tmp:
            (pieces if i % 2 else asking)(rng, Path(tmp))
    print("ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
