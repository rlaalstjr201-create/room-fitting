"""Which tests a change of code reaches, so that a commit runs those and not all of them (user, 2026-12-24: "only the related tests at a commit").
A test uses: itself, what it imports and what that imports, the code files it names in its own text and what those import, and every code file it opened
when it last ran (related_trace/sitecustomize.py writes them down, in the programs it starts too). Its result holds while all of these are as they were.
What stays unseen: a file only opened by a program that is no Python, or never opened before.
Only `gates.py tests all` finds that, and no gate asks for it (user, 2026-12-27: a push too runs only what the change reaches)."""
import ast
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

FOLDERS = ("drape/", "drape/gpu/", "")
AT_ONCE = 5      # 371 s one by one (2026-12-13)


def digests(root, files):
    """each code file (path from the root) and a hash of what it holds, whatever its line ends"""
    out = {}
    for f in files:
        rel = pathlib.Path(f).relative_to(root).as_posix()
        out[rel] = hashlib.sha256(pathlib.Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() if pathlib.Path(f).exists() else "missing"
    return out


def imported(text):
    """the names of the modules a program imports, anywhere in it"""
    names = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names |= {part for a in node.names for part in a.name.split(".")}
        elif isinstance(node, ast.ImportFrom):
            names |= set((node.module or "").split(".")) | {a.name for a in node.names}
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            if getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__"):
                names |= set(node.args[0].value.split("."))
    return names


class Reach:
    """what each test uses, among the code files `now` ({path: hash})"""

    def __init__(self, root, now):
        self.root, self.now, self.next = pathlib.Path(root), now, {}

    def text(self, rel):
        return (self.root / rel).read_text(encoding="utf-8")

    def imports(self, rel):
        if rel not in self.next:
            names = imported(self.text(rel)) if rel.endswith(".py") and self.now[rel] != "missing" else ()
            self.next[rel] = {f"{d}{n}.py" for n in names for d in FOLDERS} & set(self.now)
        return self.next[rel]

    def named(self, rel):
        """the code files whose names stand in the test's text, with their folder or without"""
        said = set(re.findall(r"[\w-]+\.(?:py|sh|json)\b", self.text(rel))) | {rel.rsplit("/", 1)[-1].removeprefix("test_")}      # test_x.py tests x.py
        return {f for f in self.now if f.rsplit("/", 1)[-1] in said}

    def of(self, test, opened=()):
        start = "drape/" + test.split()[0]
        if self.now.get(start, "missing") == "missing":
            return {start}
        todo, seen = {start} | self.named(start), set(opened) | {start}
        while todo:
            f = todo.pop()
            seen.add(f)
            todo |= self.imports(f) - seen
        return seen


def stamp(files, now):
    return hashlib.sha256("\n".join(f"{f} {now.get(f, 'missing')}" for f in sorted(files)).encode()).hexdigest()[:16]


def stale(root, now, tests, filed):
    """the tests with no result for the code as it is now"""
    reach = Reach(root, now)
    return [t for t in tests if t not in filed or filed[t].get("code") != stamp(reach.of(t, filed[t].get("opened", ())), now)]


def run(root, now, tests):
    """runs these, five at a time; yields (test, its result) as each ends: a long one holds up nobody's result"""
    root, reach = pathlib.Path(root), Reach(root, now)
    touched = lambda: {f: (root / f).stat().st_mtime_ns if (root / f).exists() else 0 for f in now}
    begun = touched()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=os.pathsep.join(str(root / p) for p in ("drape/related_trace", ".pylib", "drape")))

    def one(test):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            r = subprocess.run([sys.executable, "-W", "ignore", *("drape/" + test).split()], cwd=root, env=dict(env, RELATED_TRACE=d, RELATED_ROOT=str(root)),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            lines = {line for f in pathlib.Path(d).glob("*") for line in f.read_text(encoding="utf-8").splitlines()}
        opened = sorted(lines & set(now))
        uses, ended = reach.of(test, opened), touched()
        steady = all(ended.get(f) == begun.get(f) for f in uses)      # a file changed and put back while the test ran: it passed on neither
        return {"ok": r.returncode == 0, "code": stamp(uses, now) if steady else None, "opened": opened, "tail": (r.stdout + r.stderr).strip()[-400:]}

    with ThreadPoolExecutor(AT_ONCE) as pool:
        going = {pool.submit(one, t): t for t in tests}
        for done in as_completed(going):
            yield going[done], done.result()
