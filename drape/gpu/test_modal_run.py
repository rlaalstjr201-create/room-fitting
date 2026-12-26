"""modal_run.main with a Modal that is only played: what is started, what is charged, and what is kept when something fails.
python drape/gpu/test_modal_run.py [seed]      0, or an error; each planted fault must be caught.   Nothing is sent anywhere"""
import calendar
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
FILES = {n: open(os.path.join(HERE, n + ".py"), encoding="utf-8").read() for n in ("modal_budget", "modal_run")}
FAULTS = [("modal_run", '"{}.{}".format(*sys.version_info)', '"3.11"'),
          ("modal_budget", "    f.seek(0)\n", "    return\n"),
          ("modal_budget", 'put([now, unknown, "not in our log, reported by Modal", f"unknown {now}"], path)', "pass"),
          ("modal_run", "max(run[1], budget.cost(took))", "min(run[1] or 9, budget.cost(took), budget.cost(seconds + START))"),
          ("modal_run", "if blob or code == MONEY:", "if True:"),
          ("modal_run", "if not budget.claim(", "if budget.claim("),
          ("modal_run", " and billed == 0", ""),
          ("modal_run", 'f"{type(e).__name__}: {e}"', '""'),
          ("modal_run", "MONEY if re.search", "1 if re.search"),
          ("modal_run", "    except Exception as e:\n        refused(e)\n", "    except ZeroDivisionError:\n        pass\n"),
          ("modal_run", '"spend|billing', '"limit|spend|billing'),
          ("modal_run", "except Exception as e:      # torn", "except zipfile.BadZipFile as e:      # torn"),
          ("modal_run", "        known = None\n", "        pass\n"),
          ("modal_budget", "    with alone(path):\n        return read(path)\n", "    return read(path)\n")]


def modules(fault=None):
    """both programs, fresh, with one fault planted"""
    out = {}
    for n, source in FILES.items():
        if fault and fault[0] == n:
            if source.count(fault[1]) != 1:
                raise LookupError(f"this fault cannot be planted: {fault[1]}")
            source = source.replace(fault[1], fault[2])
        out[n] = m = types.ModuleType(n)
        m.__file__ = os.path.join(HERE, n + ".py")
        if n == "modal_run":
            sys.modules["modal_budget"] = out["modal_budget"]
        exec(compile(source, n + ".py", "exec"), m.__dict__)
    return out["modal_budget"], out["modal_run"]


def packed():
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as o:
        o.writestr("result.txt", "paid for")
    return z.getvalue()


def never(*a):
    raise AssertionError("Modal was asked although it must not be")


RACE = """
import os, sys, time
here, d, k, minutes, at, go = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:])
sys.path[:0] = [here]
import test_modal_run as T
budget, runner = T.modules(T.PLANTED)
clock = time.time
time.time = lambda: clock() - go + at
marks = os.path.join(d, "marks")


def answered():
    open(os.path.join(marks, str(os.getpid())), "w").close()


def start(*a):      # goes on until every program has been let in or refused, however slow the PC
    answered()
    end = clock() + 60
    while len(os.listdir(marks)) < k and clock() < end:
        time.sleep(0.05)
    return 0, "", b""


def figure():
    time.sleep(max(0, go - clock()))
    return 0.0


code = runner.main(os.path.join(d, "job.zip"), minutes, d, "x", start, figure, os.path.join(d, "race.json"))
answered()
sys.exit(code)
"""


def together(d, k, minutes, at):
    """k programs started at the same moment, by the clock `at`: how many were let in"""
    marks = os.path.join(d, "marks")
    os.makedirs(marks, exist_ok=True)
    for f in os.listdir(marks):
        os.remove(os.path.join(marks, f))
    args = [sys.executable, "-c", RACE, HERE, d, *map(str, (k, minutes, at, time.time() + 1.5 + 0.3 * k))]
    runs = [subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) for _ in range(k)]
    errors = [p.communicate()[1].decode("utf-8", "replace") for p in runs]
    assert all(p.returncode in (0, 3) for p in runs), "a program broke: " + next(e for e in errors if e)[-300:]
    return sum(p.returncode == 0 for p in runs)


def one(b, r, d, rng, monkey, share):
    """a run that is let in: charged for the time it took, longer than its limit too; its files kept; refused when the day is full"""
    log, out = os.path.join(d, f"one{share}.json"), os.path.join(d, f"out{share}")
    clock = [monkey]
    b.time = r.time = types.SimpleNamespace(time=lambda: clock[0], sleep=time.sleep, strftime=time.strftime, gmtime=time.gmtime)
    minutes = float(rng.uniform(5, 40))
    takes = share * (60 * minutes + r.START)

    def start(blob, command, seconds):
        assert abs(sum(b.spent(clock[0], b.load(log)["runs"])) - b.cost(seconds + r.START)) < 1e-9, "the whole limit is not in the log while it runs"
        clock[0] += takes
        return 0, "\u2713 done", packed()
    assert r.main(os.path.join(d, "job.zip"), minutes, out, "x", start, lambda: 0.0, log) == 0, "a job that fits was refused"
    assert os.path.exists(os.path.join(out, "result.txt")), "the result was not kept"
    assert abs(sum(b.spent(clock[0], b.load(log)["runs"])) - b.cost(takes)) < 1e-9, "the log does not hold the time it took"
    assert r.main(os.path.join(d, "job.zip"), 600, out, "x", never, lambda: 0.0, log) == 3
    assert r.main(os.path.join(d, "job.zip"), 5, out, "x", never, lambda: None, log) == 3


def unknown(b, d, month):
    """money only Modal knows of is taken off once, not every day"""
    log = os.path.join(d, "unknown.json")
    noon = month + 43200.0
    assert not b.claim([noon, b.cost(900), "job", "a"], 900, 3.0, log), "let in on the day the unknown money was seen"
    assert abs(sum(b.spent(noon, b.load(log)["runs"])) - 3.0) < 1e-9, "the unknown money is not in the log"
    assert b.claim([noon + 86400, b.cost(900), "job", "b"], 900, 3.0, log), "refused the next day for the same money"


def torn(b, r, d):
    """what came back is kept and said to be bad, and the time is charged"""
    log, out = os.path.join(d, "torn.json"), os.path.join(d, "torn")
    job = os.path.join(d, "job.zip")
    assert r.main(job, 5, out, "x", lambda *a: (0, "", b"no zip"), lambda: 0.0, log) == 1
    assert len(os.listdir(out)) == 1 and b.load(log)["runs"][0][1] < 0.01, "a torn answer is lost, or charged in full"
    os.makedirs(os.path.join(out, "result.txt"))      # in the way of the file that comes back
    time.sleep(1.1)
    assert r.main(job, 5, out, "x", lambda *a: (0, "", packed()), lambda: 0.0, log) == 1
    assert len([f for f in os.listdir(out) if f.startswith("came_back")]) == 2, "a good result was lost"
    r.main(job, 5, out, "x", lambda *a: (1, "the line is lost", b""), lambda: 0.0, log)
    assert abs(b.load(log)["runs"][-1][1] - b.cost(300 + r.START)) < 1e-9, "charged for less than may still be running"


def turn(b, r, d, month):
    """a figure read before the month turned says nothing about the new month"""
    clock = [month - 2.0]
    b.time = r.time = types.SimpleNamespace(time=lambda: clock[0], sleep=time.sleep, strftime=time.strftime, gmtime=time.gmtime)

    def late():
        clock[0] += 5
        return 20.0
    log = os.path.join(d, "turn.json")
    assert r.main(os.path.join(d, "job.zip"), 5, d, "x", never, late, log) == 3
    assert not b.load(log)["runs"], "last month's money is in the new month's log"
    b.time = r.time = time


def busy(b, d):
    """the log is read by one while another writes"""
    log = os.path.join(d, "busy.json")
    end = time.time() + 1
    broken = []

    def look():
        while time.time() < end:
            try:
                b.load(log)
            except OSError as e:
                broken.append(e)
    t = threading.Thread(target=look)
    t.start()
    while time.time() < end:
        try:
            b.record([0.0, 1.0, "job", "x"], log)
        except OSError as e:
            broken.append(e)
    t.join()
    assert not broken, f"{len(broken)} looks or writes failed"


def refused(r):
    """Modal's own words when it will not run the job"""
    class Job:
        why = "no T4 for this account"

        def remote(self, *a):
            raise RuntimeError(self.why)

    class App:
        shut = False

        def __init__(self, name): pass
        def function(self, **k): return lambda f: Job()
        def run(self):
            if self.shut:
                raise RuntimeError(Job.why)
            return tempfile.TemporaryDirectory()
    image = types.SimpleNamespace(apt_install=lambda *a: None)

    def slim(python_version):
        assert python_version == ".".join(map(str, sys.version_info[:2])), "Modal refuses another Python than the one that sends"
        return image
    sys.modules["modal"] = types.SimpleNamespace(App=App, Image=types.SimpleNamespace(debian_slim=slim))
    try:
        assert r.start(b"", "x", 1)[:2] == (1, "RuntimeError: no T4 for this account"), "Modal's own reason is lost"
        Job.why = "workspace spend limit reached"
        for App.shut in (False, True):
            assert r.start(b"", "x", 1)[0] == r.MONEY, "a job refused for money does not go to Colab"
        App.shut, Job.why = False, "hit its time limit"
        assert r.start(b"", "x", 1)[0] == 1, "a job that ran is said not to have run"
    finally:
        del sys.modules["modal"]


def figure(r):
    """what Modal says is believed only when it is whole and nothing was billed"""
    said = lambda text, code=0: r.reported(lambda *a, **k: types.SimpleNamespace(returncode=code, stdout=text))
    assert said('{"metered_cost": "1.73", "billed_cost": "0E-8"}') == 1.73
    for bad in ('{"metered_cost": "1.73", "billed_cost": "0.01"}', "", "[]", "null", '{"metered_cost": "$1"}', '{"metered_cost": "nan", "billed_cost": "0"}'):
        assert said(bad) is None, f"a job may start although Modal said {bad!r}"
    assert said('{"metered_cost": "1.73", "billed_cost": "0"}', 1) is None


def check(fault, seed):
    rng = np.random.default_rng(seed)
    month = float(calendar.timegm((2026, 12, 1, 0, 0, 0)))
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(os.path.join(d, "job.zip"), "w") as z:
            z.writestr("a", "b")
        b, r = modules(fault)
        refused(r)
        figure(r)
        turn(b, r, d, month)
        busy(b, d)
        torn(b, r, d)
        unknown(b, d, month)
        for share in (0.3, 1.4):      # of its limit
            one(b, r, d, rng, month + 86400 * int(rng.integers(0, 28)) + 3600, share)
        os.environ["PLANTED"] = str(FAULTS.index(fault)) if fault else ""
        # the last day: its share is all 27 dollars, each job may cost 3.1; and at noon of the 23rd it is 3 dollars
        got = together(d, 4, 200, month + 30 * 86400 + 3600)
        assert got == 4, f"{got} of 4 that fit together were let in"
        os.remove(os.path.join(d, "race.json"))
        got = together(d, 4, 150, month + 22 * 86400 + 43200)
        assert got == 1, f"{got} programs started together were let in, one fits the day"


PLANTED = FAULTS[int(os.environ["PLANTED"])] if os.environ.get("PLANTED") else None


def main(seed):
    check(None, seed)
    for f in FAULTS:
        try:
            check(f, seed)
        except (AssertionError, SystemExit, RuntimeError, OSError) as e:
            print("caught:", f[2].strip()[:60], "|", str(e)[:110])
        else:
            sys.exit(f"a planted fault went unseen: {f[1]} -> {f[2]}")
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
