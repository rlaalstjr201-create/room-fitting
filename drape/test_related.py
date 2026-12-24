"""related.py on made-up projects: python drape/test_related.py [seed]
(1) chains: files import each other at random; a changed file makes stale exactly the tests from which a path of imports, or a name in the test's own text,
    or the test's own name leads to it (FAULT=deep: only what the test itself imports counts; named, own: those ways are not seen);
(2) run: a file opened at run time only, also by a program that the test starts and that is killed, and a module read from its compiled copy, is written
    down, and changing it afterwards makes the test stale (FAULT=trace); a file nobody uses makes none stale;
(3) a test that never ran, a use that is deleted, and a file changed while the test ran are stale (FAULT=during), also one put back meanwhile (FAULT=back); a failing test is told as failing."""
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

import related

FAULT = os.environ.get("FAULT", "")
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
WAYS = ["import {}", "from {} import x", "def late():\n    import {}", "import importlib\nm = importlib.import_module('{}')", "import {} as other"]
if FAULT == "deep":
    whole = related.Reach.imports
    related.Reach.imports = lambda self, rel: whole(self, rel) if "test_" in rel else set()
if FAULT == "named":
    related.Reach.named = lambda self, rel: {f for f in self.now if f.endswith("/" + rel.split("test_")[-1])}
if FAULT == "own":
    whole = related.Reach.named
    related.Reach.named = lambda self, rel: {f for f in whole(self, rel) if f.rsplit("/", 1)[-1] in self.text(rel)}
if FAULT == "trace":
    real = related.run
    related.run = lambda *a: ((t, dict(r, opened=[], code=related.stamp(related.Reach(a[0], a[1]).of(t), a[1]))) for t, r in real(*a))


def now(root):
    return related.digests(root, [f for f in root.rglob("*") if f.suffix in (".py", ".sh", ".json")])


def written(root, files):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8", newline="")


def filed(root, tests, state):
    reach = related.Reach(root, state)
    return {t: {"code": related.stamp(reach.of(t), state)} for t in tests}


# (1)
for _ in range(25):
    with tempfile.TemporaryDirectory() as d:
        root, n = pathlib.Path(d), 12
        where = [str(rng.choice(["drape/", "drape/gpu/", ""])) for _ in range(n)]
        uses = rng.random((n, n)) < 0.12
        text = {i: "\n".join(str(rng.choice(WAYS)).format(f"m{j}") for j in np.flatnonzero(uses[i])) + "\nx = 1\n" for i in range(n)}
        reach = np.eye(n, dtype=bool)
        for _ in range(n):
            reach = reach | ((reach.astype(int) @ uses.astype(int)) > 0)
        tests, expected = [], {}
        for k in range(4):      # each test imports one, names one in words, and one bears its name
            a, b = rng.integers(0, n, 2)
            text_ = f'import m{a}\nPROGRAM = "drape/m{b}.py"\n'
            written(root, {f"drape/test_t{k}.py": text_, f"drape/t{k}.py": "x = 1\n"})
            tests.append(f"test_t{k}.py 0")
            expected[tests[-1]] = {f"{where[i]}m{i}.py" for i in np.flatnonzero(reach[a] | reach[b])} | {f"drape/t{k}.py", f"drape/test_t{k}.py"}
        written(root, {f"{where[i]}m{i}.py": text[i] for i in range(n)})
        before = now(root)
        held = filed(root, tests, before)
        assert related.stale(root, before, tests, held) == []
        for rel in before:
            was = (root / rel).read_bytes()
            (root / rel).write_bytes(was + b"\ny = 2\n")
            got = set(related.stale(root, now(root), tests, held))
            want = {t for t in tests if rel in expected[t]}
            assert got == want, f"{rel} changed: {sorted(got)} are stale, not {sorted(want)}"
            (root / rel).write_bytes(was.replace(b"\n", b"\r\n"))
            assert related.stale(root, now(root), tests, held) == [], "other line ends are taken for a change"
            (root / rel).write_bytes(was)

# (2), (3)
CHILD = "import sys, time\nimport deep\nopen('drape/told.json').read()\nprint('open', flush=True)\ntime.sleep(60)\n"
TEST = '''import subprocess, sys
name = "chi" + "ld"
p = subprocess.Popen([sys.executable, f"drape/{name}.py"], stdout=subprocess.PIPE, text=True)
assert p.stdout.readline().strip() == "open"
p.kill()
'''
BACK = """import pathlib
p = pathlib.Path("drape/back.py")
was = p.read_text()
p.write_text("x = 2")
p.write_text(was)
"""      # changed and put back while the test runs
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    root = pathlib.Path(d)
    trace = pathlib.Path(__file__).with_name("related_trace") / "sitecustomize.py"
    written(root, {"drape/related_trace/sitecustomize.py": trace.read_text(encoding="utf-8"), "drape/child.py": CHILD, "drape/deep.py": "x = 1\n", "drape/told.json": "{}",
                   "drape/lone.py": "x = 1\n", "drape/test_run.py": TEST, "drape/test_bad.py": "raise SystemExit('as planned')\n",
                   "drape/test_back.py": BACK, "drape/back.py": "x = 1\n",
                   "drape/test_slow.py": "import pathlib\npathlib.Path('drape/moved.py').write_text('x = 2')\n", "drape/moved.py": "x = 1\n"})
    subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'drape'); import deep"], cwd=root, check=True)      # its compiled copy is there
    tests = ["test_run.py 0", "test_bad.py 0", "test_slow.py 0", "test_back.py 0"]
    state = now(root)
    held = dict(related.run(root, state, tests))
    if FAULT == "back":
        held["test_back.py 0"]["code"] = related.stamp(related.Reach(root, state).of("test_back.py 0", held["test_back.py 0"]["opened"]), state)
    if FAULT == "during":
        state = now(root)
        held["test_slow.py 0"]["code"] = related.stamp(related.Reach(root, state).of("test_slow.py 0", ["drape/moved.py"]), state)
    assert [held[t]["ok"] for t in tests] == [True, False, True, True] and "as planned" in held[tests[1]]["tail"], [held[t] for t in tests]
    assert related.stale(root, now(root), tests, held) == ["test_slow.py 0", "test_back.py 0"], "a file changed while its test ran"
    tests.pop()
    assert related.stale(root, now(root), [*tests, "test_new.py 0"], held)[-1] == "test_new.py 0", "a test that never ran"
    written(root, {"drape/moved.py": "x = 1\n"})
    assert related.stale(root, now(root), tests, held) == ["test_slow.py 0"], "the file is as it was, but not while its test ran"
    for rel, reached in (("drape/child.py", True), ("drape/deep.py", True), ("drape/told.json", True), ("drape/lone.py", False)):
        was = (root / rel).read_text(encoding="utf-8")
        written(root, {rel: was + " "})
        assert ("test_run.py 0" in related.stale(root, now(root), tests, held)) == reached, f"{rel} changed"
        (root / rel).unlink()
        assert ("test_run.py 0" in related.stale(root, now(root), tests, held)) == reached, f"{rel} deleted"
        written(root, {rel: was})
print("ok")
