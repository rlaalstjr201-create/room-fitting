"""How many dollars of Modal may be used today, so that the card is never charged (user, 2026-12-23: never above the 30 dollars of credits).

The month's money is MONTH, below the account's own limit (28 in all, 0 in charges, set 2026-12-23) and the 30 of credits. Today's share is what
was left when the day began, divided by the days left in the month counting today (UTC, as Modal bills). A job counts with its whole time limit
at rates above the list price before it starts; afterwards with the time it took. What Modal itself reports counts when it is more than our own sum.
Order of the machines: Kaggle, then Modal, then Colab (user, 2026-12-23).

The log lives outside the repository: ~/.config/bodyscan/modal_spend.json   {"runs": [[start epoch s, dollars, name, id], ...]}
python drape/gpu/modal_budget.py               this month's and today's money by our own log
"""
import calendar
import contextlib
import json
import os
import sys
import time

MONTH = 27.0
LOG = os.path.join(os.path.expanduser("~"), ".config", "bodyscan", "modal_spend.json")
CORES, GIB = 4, 16      # what a job may use at most (modal_run.py sets them as limits)
PER_SECOND = 0.000164 + CORES * 0.0000131 + GIB * 0.00000222      # T4, cores, memory: modal.com/pricing 2026-12-23 (T4 0.000150 there, 0.000164 elsewhere)


def cost(seconds):
    return seconds * PER_SECOND


def day(t):
    return time.strftime("%Y-%m-%d", time.gmtime(t))


def spent(now, runs):
    """(dollars of this month before today, dollars of today) by our own log"""
    today = day(now)
    month = [r for r in runs if day(r[0])[:7] == today[:7]]
    return sum(r[1] for r in month if day(r[0]) < today), sum(r[1] for r in month if day(r[0]) >= today)


def share(now, runs, reported=0.0):
    """(today's share, left today, left this month), dollars; reported: what Modal says this month has cost"""
    before, today = spent(now, runs)
    today += max(0.0, reported - before - today)      # more than we know of: taken as spent today
    t = time.gmtime(now)
    days_left = calendar.monthrange(t.tm_year, t.tm_mon)[1] - t.tm_mday + 1
    whole = max(0.0, MONTH - before) / days_left
    left = max(0.0, MONTH - before - today)
    return whole, min(left, max(0.0, whole - today)), left


def fits(now, runs, seconds, reported):
    """may a job with this time limit start? Not without Modal's own figure, nor when it could run into the next month's bill"""
    if reported is None or not reported >= 0 or not seconds > 0:
        return False
    return day(now)[:7] == day(now + seconds)[:7] and cost(seconds) <= share(now, runs, reported)[1]


def load(path=LOG):
    """the log, read while nobody writes: on Windows an open file cannot be replaced (code review, 2026-12-23)"""
    with alone(path):
        return read(path)


def read(path):
    if not os.path.exists(path):
        return {"runs": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@contextlib.contextmanager
def alone(path):
    """only one program at a time inside, on this PC; the system lets go of the lock when a program is killed"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "a+b") as f:
        for _ in range(1200):
            try:
                hold(f, True)
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise SystemExit(f"{path}.lock is held by another program for a minute: nothing is started")
        try:
            yield
        finally:
            hold(f, False)


def hold(f, take):
    f.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if take else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB if take else fcntl.LOCK_UN)


def claim(run, seconds, reported, path=LOG):
    """writes the run with its whole limit into the log if today's share holds it, else False. Looking and writing are one step: two programs
    started together were both let in, 4 of them for 37 dollars (code review, 2026-12-23)"""
    now = run[0]
    with alone(path):
        runs = read(path)["runs"]
        unknown = reported - sum(spent(now, runs)) if reported is not None and reported >= 0 else 0
        if unknown > 0:      # once, on the day it is first seen: counted anew every day it closed Modal for most of a month (code review, 2026-12-23)
            put([now, unknown, "not in our log, reported by Modal", f"unknown {now}"], path)
            runs = read(path)["runs"]
        if not fits(now, runs, seconds, reported):
            return False
        put(run, path)
    return True


def record(run, path=LOG):
    with alone(path):
        put(run, path)


def put(run, path):
    """puts this run [start, dollars, name, id] into the log as it is on disk now, replacing its earlier entry of the same id"""
    d = read(path)
    d["runs"] = [r for r in d["runs"] if r[3] != run[3]] + [run]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(path + ".new", path)


if __name__ == "__main__":
    whole, left, month = share(time.time(), load()["runs"])
    print(f"today's share ${whole:.2f}, left today ${left:.2f} ({left / PER_SECOND / 3600:.1f} h), left this month ${month:.2f} of {MONTH:.0f}")
    sys.exit(0)
