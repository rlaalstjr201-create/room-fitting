"""A pair of trousers from the shop's page to a page to look at: every step in its order, and nothing else.
  python drape/trousers.py <product folder> <body> <name> [first step]
The product's trousers.json: {"pattern": file, "photos": file (trouser_texture.py), "hem_cm": number, "fabric": file (the GPU's values)}, beside it,
and "photo_pattern" where the pattern as it lies in the photo is another file: before anything was folded in at the waist.
The body is three folders in runs/: <body> as it wears them, <body>_straight with straight legs, <body>_down with its arms down for the picture.
The name is small letters, digits and -. Everything made is in drape/out_trousers/<name>/; the page is viewer/<name>.html. A step that fails ends it;
begin again at that step by its name: job, texture, sew, wear, settle, clear, page. Only a waist with an elastic is settled: it slides to its place there. One
that a belt holds would move less than two runs of the same trousers differ by, in 13 minutes, and its pressed seams would open (LOG.md 2026-12-27).
What can be seen at once to be wrong is refused before anything made earlier is thrown away; begun at a later step it must be the same product and body
as the job's (of.json)."""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import trouser_job

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def plan(product, body, name):
    """[(step, what is run, what it must leave)]"""
    product, out, runs = Path(product).resolve(), HERE / "out_trousers" / name, ROOT / "runs"
    about = json.loads((product / "trousers.json").read_text(encoding="utf-8"))
    pattern, photos, fabric = (product / about[k] for k in ("pattern", "photos", "fabric"))
    flat, job = product / about.get("photo_pattern", about["pattern"]), out / "job.npz"
    send, sent = HERE / "gpu" / "send_trousers.py", HERE / "out_exp"

    def gpu(step, *given):
        return step, [send, step, f"{name}-{step}", job, fabric, *given], sent / f"{name}-{step}" / f"{'worn' if step == 'wear' else step}.npz"
    sew = gpu("sew")
    wear = gpu("wear", sew[2])
    hung = [wear]
    if json.loads(pattern.read_text(encoding="utf-8")).get("elastic"):
        hung.append(gpu("settle", wear[2]))
    clear = "clear", [HERE / "worn_clear.py", job, hung[-1][2], out / "clear.npz"], out / "clear.npz"
    page = ROOT / "viewer" / f"{name}.html"
    return [("job", [HERE / "trouser_job.py", pattern, runs / body, runs / f"{body}_straight", about["hem_cm"], job], job),
            ("texture", [HERE / "trouser_texture.py", job, flat, photos], out / "job_uv.npz"), sew, *hung, clear,
            ("page", [HERE / "trouser_page.py", job, clear[2], runs / f"{body}_down", page], page)]


def refused(product, body, out, first):
    """why this build is not begun, or None"""
    product = Path(product).resolve()
    if not (product / "trousers.json").exists():
        return f"{product} has no trousers.json"
    about = json.loads((product / "trousers.json").read_text(encoding="utf-8"))
    files = [product / about[k] for k in ("pattern", "photos", "fabric", "photo_pattern") if k in about]
    files += [ROOT / "runs" / (body + stance) / "fitted.npz" for stance in ("", "_straight", "_down")]
    if files[1].exists():
        shots = json.loads(files[1].read_text(encoding="utf-8"))
        files += [files[1].parent / f for f in (shots["front"], shots["back"], *(w["file"] for w in shots.get("worn", {}).values()))]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        return "not there: " + ", ".join(missing)
    if first != "job":
        made = json.loads((out / "of.json").read_text(encoding="utf-8")) if (out / "of.json").exists() else None
        return None if made == [str(product), body] else f"the job there is of {made}, not of this product and body: begin at job"
    return trouser_job.refused(json.loads(files[0].read_text(encoding="utf-8")), float(about["hem_cm"]))


def main(product, body, name, first="job"):
    if not re.fullmatch("[a-z0-9][a-z0-9-]*", name):
        raise SystemExit(f"trousers: the name {name!r}: small letters, digits and - only")
    out = HERE / "out_trousers" / name
    why = refused(product, body, out, first)
    if why:
        raise SystemExit("trousers: " + why)
    steps = plan(product, body, name)
    names = [s for s, _, _ in steps]
    if first not in names:
        raise SystemExit(f"trousers: no step {first}; they are {', '.join(names)}")
    out.mkdir(parents=True, exist_ok=True)
    if first == "job":
        (out / "of.json").unlink(missing_ok=True)      # written again once the old results are gone
    steps = steps[names.index(first):]
    for _, _, made in steps:      # all before the first is run: after a failure an earlier build's must not pass for this one's
        made.unlink(missing_ok=True)
        if made.parent.parent == HERE / "out_exp":
            shutil.rmtree(made.parent, ignore_errors=True)      # a GPU's results go into a new folder only (exp/run.py)
    (out / "of.json").write_text(json.dumps([str(Path(product).resolve()), body]), encoding="utf-8")
    for step, line, made in steps:
        began = time.time()
        print(f"== {step}", flush=True)
        code = subprocess.run([sys.executable, "-W", "ignore", *map(str, line)], cwd=ROOT).returncode
        if code or not made.exists():
            raise SystemExit(f"trousers: stopped at {step} (exit {code}, {made} {'is there' if made.exists() else 'is missing'})")
        print(f"   {step}: {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
