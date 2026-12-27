"""nedo_job.sh on this computer: nvidia-smi, uv, git and python are stand-ins and /content is a folder of its own.
  (1) it ends in 0 only when the solver did, and, for the tests, when each planted fault gave an answer that was off (9): one that crashed or ran out of
      time proves nothing
  (2) what was said comes back on Kaggle and on Modal, also when a step on the way failed
Planted faults that must fail: FAULT=any (every failure of a planted fault taken for caught), quiet (the solver's exit code lost), late (copied only at
the end). python drape/gpu/test_nedo_job.py"""
import os
import pathlib
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
FAULTS = {"any": ("[ $got = 9 ]", "[ $got != 0 ]"), "quiet": ('return "${PIPESTATUS[0]}"', "return 0"), "late": ("trap keep_all EXIT", ":")}
BASH = next(b for b in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")) if b and os.path.exists(b))      # Windows' own bash is another machine
# what is asked, what the clone says, how the solver ends (as it is, with bend, with stretch, with rest, with slack, with stuck), what must come out
CASES = [("wear", 0, (0, 0, 0, 0, 0, 0), 0), ("wear", 0, (1, 0, 0, 0, 0, 0), 1), ("wear", 0, (124, 0, 0, 0, 0, 0), 1), ("wear", 1, (0, 0, 0, 0, 0, 0), 1),
         ("tests", 0, (0, 9, 9, 9, 9, 9), 0), ("tests", 0, (9, 9, 9, 9, 9, 9), 1), ("tests", 0, (0, 0, 9, 9, 9, 9), 1), ("tests", 0, (0, 9, 0, 9, 9, 9), 1),
         ("tests", 0, (0, 1, 9, 9, 9, 9), 1), ("tests", 0, (0, 9, 124, 9, 9, 9), 1), ("tests", 0, (0, 9, 9, 0, 9, 9), 1), ("tests", 0, (0, 9, 9, 1, 9, 9), 1),
         ("tests", 0, (0, 9, 9, 9, 0, 9), 1), ("tests", 0, (0, 9, 9, 9, 9, 0), 1)]


def tool(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + text + "\n", encoding="utf-8", newline="\n")
    path.chmod(0o755)


def once(case):
    what, clone, ends, want = case
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        text = (HERE / "nedo_job.sh").read_text(encoding="utf-8")
        fault = os.environ.get("FAULT")
        if fault:
            assert text.count(FAULTS[fault][0]) == 1, "the fault has no place in the code any more"
            text = text.replace(*FAULTS[fault])
        text = text.replace("/content/", d.as_posix() + "/content/").replace("/kaggle/working", d.as_posix() + "/kaggle/working")
        (d / "nedo_job.sh").write_text(text, encoding="utf-8", newline="\n")
        (d / "kaggle" / "working").mkdir(parents=True)
        for name in ("nvidia-smi", "pip", "uv"):
            tool(d / "bin" / name, "echo played")
        tool(d / "bin" / "git", f"exit {clone}")
        python = d / "content" / "nv" / "bin" / "python"
        ways = " ".join(f"{way}) exit {end};;" for way, end in zip(("bend", "stretch", "rest", "slack", "stuck", "*"), (*ends[1:], ends[0]), strict=True))
        tool(python, f'echo "ran $1"; case "$FAULT" in {ways} esac')
        line = f'export PATH="$(cd "{d.as_posix()}/bin" && pwd):$PATH"; bash "{d.as_posix()}/nedo_job.sh" {what}'
        env = {k: v for k, v in os.environ.items() if k != "FAULT"}
        p = subprocess.run([BASH, "-c", line], capture_output=True, text=True, encoding="utf-8", env=env, timeout=80)
        assert p.returncode == want, (case, "exit", p.returncode, p.stdout[-400:], p.stderr[-300:])
        for place in ("content/out", "kaggle/working"):
            said = (d / place / "trial.txt")
            assert said.exists() and "setup" in said.read_text(encoding="utf-8"), (case, "nothing came back from", place)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(once, CASES))
    print("ok", len(CASES), "jobs")
