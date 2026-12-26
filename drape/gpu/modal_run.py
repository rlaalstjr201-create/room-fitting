"""One GPU job on Modal, never above the day's share (modal_budget.py): the only way anything of ours starts there.

python drape/gpu/modal_run.py <job.zip> <minutes> <output folder> -- <command, run in the unpacked zip>
  exit 0   the command ended well; what it wrote into /content/out is in the output folder
  exit 1   it failed, or was stopped at its time limit
  exit 3   not started: the day's share does not hold it, Modal's own figure could not be read, or Modal refused it for money: next is Colab
No volumes (they cost money even when everything is stopped), one machine, no second try, no machine kept waiting. The whole limit is written
into the log before the start. This program stops the job itself at the limit: Modal starts a job again when it takes its machine away.
The token is the one `modal token new` left on this PC; it is never printed.
"""
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "..", ".pylib_modal")
sys.path[:0] = [HERE, LIB]
import modal_budget as budget

MONEY = 3      # the exit code for a job that was not run because of money
START = 300      # s, the machine's start and the files up and down, on top of the command's own limit


def reported(run=subprocess.run):
    """what this month has cost in Modal's own words up to now, dollars before credits; None, so that nothing starts, when it cannot be read or
    anything at all was billed. (`modal billing report` leaves out the running day: it said 0 when 1.74 were used, 2026-12-23)"""
    env = dict(os.environ, PYTHONPATH=LIB, PYTHONIOENCODING="utf-8")
    p = run([sys.executable, "-m", "modal", "billing", "summary", "--json"], capture_output=True, text=True, encoding="utf-8", env=env)
    try:
        said = json.loads(p.stdout)
        used, billed = float(said["metered_cost"]), float(said["billed_cost"])
    except (ValueError, KeyError, TypeError):
        return None
    return used if p.returncode == 0 and used >= 0 and billed == 0 else None


def work(blob, command, seconds):
    """runs on Modal: (exit code, the last of what was said, the output folder as a zip)"""
    import io, os, subprocess, zipfile
    os.makedirs("/content/job", exist_ok=True)
    os.makedirs("/content/out", exist_ok=True)
    zipfile.ZipFile(io.BytesIO(blob)).extractall("/content/job")
    try:
        p = subprocess.run(["timeout", str(seconds), "bash", "-c", command], cwd="/content/job", capture_output=True, text=True)
        code, said = p.returncode, p.stdout + p.stderr
    except Exception as e:
        code, said = 1, str(e)
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as o:
        for d, _, files in os.walk("/content/out"):
            for f in files:
                o.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), "/content/out"))
    return code, said[-20000:], z.getvalue()


def start(blob, command, seconds):
    """(exit code, words, zip) from Modal; the app is stopped when this returns, whatever happened"""
    import modal
    app = modal.App("bodyscan-gpu")
    here = "{}.{}".format(*sys.version_info)      # work() goes there as this Python has it: Modal refuses another version
    image = modal.Image.debian_slim(python_version=here).apt_install("curl", "git", "libgomp1")
    job = app.function(image=image, gpu="T4", cpu=(budget.CORES, budget.CORES), memory=(1024 * budget.GIB, 1024 * budget.GIB), timeout=seconds + START,
                       startup_timeout=START, retries=0, max_containers=1, min_containers=0, scaledown_window=2, serialized=True)(work)
    got = []

    def refused(e):      # in Modal's own words. Only "limit" is not enough: a job that ran out of time or memory did run
        got.append((MONEY if re.search("spend|billing|quota|credit", str(e), re.I) else 1, f"{type(e).__name__}: {e}", b""))

    def ask():
        try:
            got.append(job.remote(blob, command, seconds))
        except Exception as e:
            refused(e)
    try:
        with app.run():
            t = threading.Thread(target=ask, daemon=True)
            t.start()
            t.join(seconds + START)
    except Exception as e:
        refused(e)
    return got[0] if got else (1, "stopped at its time limit", b"")


def main(job, minutes, out, command, start=start, figure=reported, log=budget.LOG):
    seconds = int(60 * minutes)
    with open(job, "rb") as f:
        sent = f.read()
    os.makedirs(out, exist_ok=True)      # before anything is paid for
    asked = time.time()
    known = figure()
    now, name = time.time(), os.path.basename(job)
    if budget.day(asked)[:7] != budget.day(now)[:7]:      # the figure is last month's
        known = None
    run = [now, budget.cost(seconds + START), name, f"{name} {now} {os.getpid()}"]
    if not budget.claim(run, seconds + START, known, log):      # charged in full first: if this program is killed the log holds too much
        left = budget.share(now, budget.load(log)["runs"])[1]
        print(f"not started: {minutes:.0f} min may cost ${budget.cost(seconds + START):.2f} and our log has ${left:.2f} left today, "
              "or Modal's own figure is higher or could not be read: use Colab")
        return MONEY
    code, said, blob = start(sent, command, seconds)
    took = time.time() - now
    if blob:      # before anything else can fail: it is paid for
        try:
            zipfile.ZipFile(io.BytesIO(blob)).extractall(out)
        except Exception as e:      # torn, or a file of that name that cannot be written over: it is paid for, so it is kept
            code, said = 1, f"{said}\nwhat came back could not be unpacked ({e}): kept as came_back_{now:.0f}.zip"
            with open(os.path.join(out, f"came_back_{now:.0f}.zip"), "wb") as f:
                f.write(blob)
    if blob or code == MONEY:      # else nobody knows that it stopped: the whole limit stays
        run[1] = 0.0
    run[1] = max(run[1], budget.cost(took))      # also when it took longer than its limit
    budget.record(run, log)
    show = sys.stdout.encoding or "ascii"
    print(said.encode(show, "replace").decode(show))
    print(f"Modal: exit {code}, {took / 60:.1f} min, at most ${run[1]:.2f}")
    return code if code in (0, MONEY) and (code == 0 or not blob) else 1


if __name__ == "__main__":
    cut = sys.argv.index("--")
    sys.exit(main(sys.argv[1], float(sys.argv[2]), sys.argv[3], " ".join(sys.argv[cut + 1:])))
