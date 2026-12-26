"""anywhere.py with both runners played: random files, and any answer from Kaggle and Modal.
  (1) Modal is asked only when Kaggle has no room (3), and gets the same files under the same names, the same line and minutes
  (2) the answer is the last one's; when neither has room the results' folder is gone again, and results that came are never touched
  (3) two files of one name are refused before anything is sent
Planted faults that must fail: FAULT=always (Modal after a failed run too: it would cost twice), first (Kaggle's answer given), names (the files' old
names), swept (the folder removed whatever it holds), twice (two of one name let through). python drape/gpu/test_anywhere.py <seed>"""
import os
import pathlib
import sys
import tempfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAULT = os.environ.pop("FAULT", "")
import anywhere as A

if FAULT:
    a, b = {"always": ("if code != FULL:\n            return", "if code == 0:\n            return"),
            "first": ('        code = call([DRAPE / "gpu"', '        call([DRAPE / "gpu"'),
            "names": ("os.path.join(folder, n)", "os.path.join(folder, os.path.basename(f))"),
            "swept": ("if not any(out.iterdir()):\n        out.rmdir()", "shutil.rmtree(out)"),
            "twice": ("if len(set(names)) < len(names):", "if False:")}[FAULT]
    text = pathlib.Path(A.__file__).read_text(encoding="utf-8")
    assert text.count(a) == 1, "the fault has no place in the code any more"
    exec(compile(text.replace(a, b), A.__file__, "exec"), A.__dict__)


def once(seed, r, d):
    A.DRAPE = d / f"drape{seed[1]}"
    A.DRAPE.mkdir()
    files, want = [], {}
    for k in range(r.integers(1, 5)):
        path = d / f"{seed[1]} a=b_{k}.npz"
        path.write_bytes(r.bytes(50))
        there = f"job{k}.npz" if r.random() < .6 else path.name
        files.append(str(path) if there == path.name else f"{path}={there}")
        want[there] = path.read_bytes()
    kaggle, modal = (int(r.choice([0, 1, 3])) for _ in range(2))
    left, asked = r.random() < .5, []

    def call(command, libraries):
        command = [str(c) for c in command]
        assert pathlib.Path(command[0]).name == ("modal_run.py" if asked else "run.py"), (seed, command[0])
        assert (pathlib.Path(HERE).parent / pathlib.Path(command[0]).relative_to(A.DRAPE)).exists(), (seed, "no such program", command[0])
        if not asked:
            assert command[1:4] == ["x-1", "7.5", "bash go.sh a"] and libraries == ".pylib_kaggle", (seed, command)
            assert {os.path.basename(f): pathlib.Path(f).read_bytes() for f in command[4:]} == want, (seed, "other files to Kaggle")
            asked.append("kaggle")
            return kaggle
        assert command[2:] == ["7.5", str(A.DRAPE / "out_exp" / "x-1"), "--", "bash go.sh a"] and libraries == ".pylib", (seed, command)
        with zipfile.ZipFile(command[1]) as z:
            assert {n: z.read(n) for n in z.namelist()} == want, (seed, "other files to Modal")
        if left:
            pathlib.Path(command[3], "trial.txt").write_text("what came")
        asked.append("modal")
        return modal

    code = A.main("x-1", 7.5, "bash go.sh a", files, call)
    assert asked == ["kaggle", "modal"][:2 if kaggle == 3 else 1], (seed, "asked", asked, "after Kaggle said", kaggle)
    assert code == (modal if kaggle == 3 else kaggle), (seed, "said", code)
    out = A.DRAPE / "out_exp" / "x-1"
    if kaggle == 3:
        assert out.exists() == left and (not left or (out / "trial.txt").exists()), (seed, "the results' folder")
    path = str(d / f"{seed[1]} a=b_0.npz")
    try:
        A.main("x-1", 7.5, "", [f"{path}=one.npz", f"{path}=One.npz"], call=lambda *a: 0)
    except SystemExit:
        return
    raise AssertionError((seed, "two files of one name were sent"))


def answered():
    """call gives back the program's own exit code"""
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d, "ends.py")
        path.write_text("import os, sys; sys.exit(int(sys.argv[1]) if os.environ['PYTHONPATH'].endswith('.pylib') else 99)")
        assert [A.call([path, k], ".pylib") for k in (0, 1, 3)] == [0, 1, 3], "another exit code, or other libraries"


if __name__ == "__main__":
    answered()
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with tempfile.TemporaryDirectory() as folder:
        for n in range(40):
            once((start, n), np.random.default_rng((start, n)), pathlib.Path(folder))
    print("ok 40 jobs sent")
