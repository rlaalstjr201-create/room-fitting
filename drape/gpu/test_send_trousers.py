"""send_trousers.py: what goes up is enough and in its place. For each step the files are laid in an empty folder, and each file of ours that is
imported there, wherever in the code, is looked for: one forgotten would only be missed on the GPU, after the wait.
Planted faults that must fail: FAULT=short (one file left out), order (the caller's files exchanged). python drape/gpu/test_send_trousers.py"""
import ast
import os
import pathlib
import re
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import anywhere
import send_trousers

FAULT = os.environ.pop("FAULT", "")


def ours(path):
    """names of our own files that this one imports"""
    found = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            found |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            found.add(n.module or "")
    return {f for f in found if (HERE / f"{f}.py").exists() or (HERE.parent / f"{f}.py").exists()}


def one(step, folder):
    """the step's files as they come out over there, against what its script and its code ask for"""
    _, _, names, line = send_trousers.STEPS[step]
    given = []
    for n in names:
        given.append(os.path.join(folder, "my " + n))
        pathlib.Path(given[-1]).write_text(n)
    if FAULT == "order":
        given.reverse()
    sent = []
    assert send_trousers.main([step, "x-1", *given], lambda *a: sent.append(a) or 3) == 3, "another exit code"
    up = pathlib.Path(folder, "up")
    up.mkdir()
    anywhere.gather(sent[0][3], up)
    assert sent[0][0] == "x-1" and sent[0][2] == line, sent
    assert all((up / n).read_text() == n for n in names), (step, "the caller's files under each other's names")
    script = up / re.findall(r"bash (\S+)", line)[-1]
    text = script.read_bytes()
    assert b"\r" not in text, f"{script.name} with Windows' line ends does not run there"
    word = line.split()[-1]
    need = {"nedo_tests"} if word == "tests" else {"nedo_wear"} if word == "wear" else {"ppf_trousers"}
    assert f"{min(need)}.py".encode() in text, (step, "is not what the script runs")
    seen = set()
    while need - seen:
        name = min(need - seen)
        assert (up / f"{name}.py").exists(), f"{step}: {name}.py is needed there and does not go up"
        seen.add(name)
        need |= ours(up / f"{name}.py")
    try:
        send_trousers.main([step, "x-1", *given, "one more"], lambda *a: 0)
    except SystemExit:
        return
    raise AssertionError("a file too many was let through")


if __name__ == "__main__":
    if FAULT == "short":
        send_trousers.PPF.remove("ppf_scene.py")
    for what in send_trousers.STEPS:
        with tempfile.TemporaryDirectory() as d:
            one(what, d)
    print("ok", len(send_trousers.STEPS), "steps have what they need")
