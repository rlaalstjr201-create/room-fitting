"""nedo_send.py: what goes up is enough. The files are laid in an empty folder, and each of ours that is imported there is looked for there: a file
forgotten would only be missed on the GPU, after the wait. Planted faults that must fail: FAULT=short (one file left out), order (the sewing and the
job exchanged). python drape/gpu/test_nedo_send.py"""
import ast
import os
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import anywhere
import nedo_send

FAULT = os.environ.pop("FAULT", "")


def ours(path):
    """names of our own files that this one imports, wherever in it; a sentence of a try is left out: it may be missing"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    may = {n for t in ast.walk(tree) if isinstance(t, ast.Try) for n in ast.walk(t)}
    found = set()
    for n in ast.walk(tree):
        if n in may or not isinstance(n, (ast.Import, ast.ImportFrom)):
            continue
        found |= {a.name for a in n.names} if isinstance(n, ast.Import) else {n.module or ""}
    return {f for f in found if (HERE / f"{f}.py").exists() or (HERE.parent / f"{f}.py").exists()}


with tempfile.TemporaryDirectory() as d:
    given = []
    for name in ("a job.npz", "film.npz", "cloth.json"):
        given.append(os.path.join(d, name))
        pathlib.Path(given[-1]).write_text(name)
    if FAULT == "short":
        nedo_send.CODE.remove("trouser_motion.py")
    up = pathlib.Path(d, "up")
    up.mkdir()
    anywhere.gather(nedo_send.files("wear", given[::-1] if FAULT == "order" else given), up)
    assert [(up / n).read_text() for n in ("job.npz", "sewn.npz", "fabric.json")] == ["a job.npz", "film.npz", "cloth.json"], "the wrong files"
    need, seen = {"nedo_wear", "nedo_tests"}, set()
    while need - seen:
        one = min(need - seen)
        assert (up / f"{one}.py").exists(), f"{one}.py is needed there and does not go up"
        seen.add(one)
        need |= ours(up / f"{one}.py")
    for what, more in (("wear", given), ("tests", [])):
        sent = []
        assert nedo_send.main([what, "x-1", *more], lambda *a: sent.append(a) or 3) == 3, "another exit code"
        assert sent == [("x-1", nedo_send.MINUTES[what], f"bash nedo_job.sh {what}", nedo_send.files(what, more))], sent
        try:
            nedo_send.main([what, "x-1", *more, "one more"], lambda *a: 0)
            raise AssertionError("a file too many was let through")
        except SystemExit:
            pass
    script = (up / "nedo_job.sh").read_bytes()
    assert b"\r" not in script, "nedo_job.sh with Windows' line ends does not run there"
    assert {f.stem for f in up.glob("*.py")} <= seen, ("sent for nothing", {f.stem for f in up.glob("*.py")} - seen)
print("ok", len(seen), "files are enough")
