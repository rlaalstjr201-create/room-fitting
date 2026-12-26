"""host.sh trousers on this computer: the solver, its python and nvidia-smi are stand-ins, and /content and /kaggle are folders of their own.
  (1) it ends in 0 only when ppf_trousers.py did and left its result; each step gets the files it asks for
  (2) what was said comes back where Modal and where Kaggle look for it, also after a failure, with what there is of a result
  (3) a machine that did an earlier job does not hand that one's result over as this one's
Planted faults that must fail: FAULT=stale (the earlier result left), quiet (the exit code lost), missing (no result, and still 0), alone (settle without the
worn cloth), kaggle (nothing copied there). python drape/gpu/test_host_trousers.py"""
import os
import pathlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from test_nedo_job import BASH, HERE, tool

FAULTS = {"stale": ("rm -f $2.npz /content/out/$2.npz $out/$2.npz", "rm -f $2.npz"), "quiet": ("$worn > $log 2>&1 || ok=1", "$worn > $log 2>&1 || true"),
          "missing": ("cp $2.npz /content/out/ || ok=1", "cp $2.npz /content/out/ || true"), "alone": ("then worn=$here/worn.npz", "then worn="),
          "kaggle": ("cp /content/out/* /kaggle/working/", "true")}
# the step, on Kaggle or not, how python ends, whether it leaves a result, what must come out
CASES = [(step, kaggle, ends, leaves, int(ends != 0 or not leaves)) for step in ("sew", "settle") for kaggle in (True, False)
         for ends, leaves in ((0, True), (1, True), (1, False), (0, False))]


def once(case):
    step, kaggle, ends, leaves, want = case
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        text = (HERE / "host.sh").read_text(encoding="utf-8")
        if fault := os.environ.get("FAULT"):
            assert text.count(FAULTS[fault][0]) == 1, "the fault has no place in the code any more"
            text = text.replace(*FAULTS[fault])
        rel = d / text.split("rel=/", 1)[1].split(";")[0]
        text = text.replace("/kaggle/working", d.as_posix() + "/kaggle/working").replace("/content", d.as_posix() + "/content")
        (d / "host.sh").write_text(text, encoding="utf-8", newline="\n")
        places = [d / "content" / "out"] + [d / "kaggle" / "working"] * kaggle
        for place in places:
            place.mkdir(parents=True)
            (place / f"{step}.npz").write_text("an earlier job's")
        tool(d / "bin" / "nvidia-smi", "echo GPU-1")
        rel.mkdir(parents=True)
        (rel / "bend_memory.txt").write_text("")      # Git Bash makes no link to what is not there
        tool(rel / "target/cuda/release/ppf-contact-solver", "echo probed")
        tool(rel / "python/bin/python3", f'echo "asked: $*"; {"echo new > $5" if leaves else ":"}; exit {ends}')
        line = f'export PATH="$(cd "{d.as_posix()}/bin" && pwd):$PATH"; bash "{d.as_posix()}/host.sh" trousers {step}'
        p = subprocess.run([BASH, "-c", line], capture_output=True, text=True, encoding="utf-8", timeout=80)
        assert p.returncode == want, (case, "exit", p.returncode, p.stdout[-300:], p.stderr[-300:])
        for place in places:
            log = (place / f"log_{step}.txt").read_text(encoding="utf-8") if (place / f"log_{step}.txt").exists() else ""
            asked = log.partition("asked: ")[2].split()
            names = ["ppf_trousers.py", step, "job.npz", "fabric.json", f"{step}.npz"] + ["worn.npz"] * (step == "settle")
            assert [a.split("/")[-1] for a in asked] == names, (case, place.name, "asked for", asked)
            out = place / f"{step}.npz"
            assert (out.read_text() == "new\n") if leaves else not out.exists(), (case, place.name, "another job's result")


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(once, CASES))
    print("ok", len(CASES), "steps on a played machine")
