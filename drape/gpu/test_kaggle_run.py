"""kaggle_run.attempt and main with a Kaggle and a clock that are only played: how long a job stands in the queue, what is charged, what is left there.
python drape/gpu/test_kaggle_run.py [seed]      0, or an error; each planted fault must be caught.   Nothing is sent anywhere"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
SOURCE = open(os.path.join(HERE, "kaggle_run.py"), encoding="utf-8").read()
FAULTS = [("QUEUE = 10 ", "QUEUE = 120 "),
          ("QUEUE = 10 ", "QUEUE = 9 "),
          ("            if not ended and began is None:", "            if False:"),
          ("            if not ended and began is None:", "            if not ended:"),
          ("        if ended or never:", "        if ended:"),
          ("        if ended or never:", "        if True:"),
          ("            run[:2] = [began if ended and began else now, now]\n", "            pass\n"),
          ("        return 3\n    print(f\"Kaggle:", "        return 1\n    print(f\"Kaggle:"),
          ("(seen or now - push > 180)", "True"),
          ("            return said, began or lost, True", "            return said, began, True"),
          ("(began + 60 * (minutes + 5) if began else lost", "(push + queue if began else lost"),
          (" else lost + 60 * (minutes + 5) if lost else", " else"),
          ('lost = None if state == "QUEUED" else lost if', "lost = lost if"),
          ('state in ("COMPLETE", "ERROR") or state.startswith("CANCEL")', 'state == "COMPLETE"'),
          ("QUEUE if queue_minutes is None else queue_minutes", "QUEUE"),
          ("    gpu_budget.record(run)\n    ref, said", "    ref, said"),
          ("        if code == 0:\n            return True\n", "        return True\n"),
          ("gone and (queued", "(queued"),
          ("                if not queued:", "                if False:"),
          (' and "COMPLETE" not in said and time', " and time"),
          ("(queued or empty)", "queued"),
          (" and time.time() - (began or came) < EMPTY", ""),
          ("gone = gone or drop(data)", "drop(data)"),
          ("0, seen=True)", "0)"),
          ("    for _ in range(3):\n        said = kaggle", "    for _ in range(1):\n        said = kaggle"),
          ('    if "maximum batch" in out.lower() or', "    if"),
          (' or "quota" in out.lower():', ":"),
          ("        never = ref is None\n", ""),
          ("            started()\n", ""),
          ("if gone and queued and new:", "if new:"),
          ("if gone and queued and new:", "if gone and queued:"),
          ("if gone and queued and new:", "if False:"),
          ("if gone and queued and new:", "if never and new:"),
          ("NOTEBOOK != SHARED and ", ""),
          ("forget(ref)\n", "forget(data)\n"),
          ('ref, "-y")', "ref)"),
          ("is deleted\" if code == 0", "is deleted\" if True"),
          ("Kernel version 1 successfully", "version 1")]


def module(clock, fault=None):
    source = SOURCE
    if fault:
        if source.count(fault[0]) != 1:
            raise LookupError(f"this fault cannot be planted: {fault[0]}")
        source = source.replace(*fault)
    m = types.ModuleType("kaggle_run")
    m.__file__ = os.path.join(HERE, "kaggle_run.py")
    exec(compile(source, "kaggle_run.py", "exec"), m.__dict__)
    m.time = types.SimpleNamespace(time=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    return m


def play(rng, fault=None):
    """one job: it waits `queue` s, runs `runs` s (or for ever: Kaggle's own limit ends it), and some answers are lost"""
    clock, start = [1e6], 1e6
    m = module(clock, fault)
    queue, runs, stale = rng.choice([20, 40, 300, 570, 660, 5000]), rng.uniform(30, 1500), rng.random() < .5
    deaf = rng.random() < .3
    minutes, log, deleted, forgotten = 25, {}, [], []

    def kaggle(*a):
        clock[0] += 1
        t = clock[0] - start
        if a[:2] == ("datasets", "delete"):
            deleted.append(t)
            return 0, ""
        if a[:2] == ("kernels", "delete"):
            forgotten.append(t)
            return 0, ""
        if stale and t < 15:
            return 0, 'has status "KernelWorkerStatus.COMPLETE"'
        if deaf and t > queue and t < queue + runs + 1:
            return 1, "no answer"
        word = "QUEUED" if t < queue else "RUNNING" if t < queue + runs else "COMPLETE"
        return 0, f'has status "KernelWorkerStatus.{word}"'

    m.kaggle, m.user, m.upload, m.push = kaggle, lambda: "me", lambda o, n: "me/data", lambda *a: ("me/run", True)
    m.gpu_budget = types.SimpleNamespace(record=lambda r: log.__setitem__(r[3], list(r)),
                                         load=lambda: dict(runs=[], week_hours=30, reset=[5, 0]), where=lambda *a: "kaggle")
    m.download, m.result = lambda ref: None, lambda n: (0, "ok")
    with contextlib.redirect_stdout(io.StringIO()) as said:
        code = m.main([("a", "b")], minutes)
    took, (a, b, *_) = clock[0] - start, log["me/data"]
    if queue > 600:      # no machine: on to the next one, soon, nothing charged, no files left for the queued run
        assert code == 3 and took < 660 and b - a < 1 and deleted, ("stood in the queue", code, took, b - a, deleted)
        assert len(forgotten) == 1 and forgotten[0] > deleted[0], ("it stays in the queue, or went before its files", forgotten)
        assert said.getvalue().count("min: QUEUED") >= 8, "it waits without a word"
    else:
        assert code == 0 and -1 < took - queue - runs < (40 if took > 200 else 200), ("not the run's own end", code, took, queue, runs)
        assert -45 < b - a - runs < (45 if took > 200 else 200), ("charged", b - a, "ran", runs)
        assert deleted and deleted[0] >= queue + runs, "the files went while it ran"
        assert not forgotten, "a run that has results is deleted"


def slow(fault=None):
    """a run that goes on past its limit is not taken for one that never began: charged in full, its files left"""
    clock = [1e6]
    m, log, deleted = module(clock, fault), {}, []
    m.kaggle = lambda *a: (deleted.append(1) if a[0] == "datasets" else clock.__setitem__(0, clock[0] + 1), (0, '"KernelWorkerStatus.RUNNING"'))[1]
    m.push = lambda *a: ("me/run", True)
    m.gpu_budget = types.SimpleNamespace(record=lambda r: log.__setitem__(r[3], list(r)))
    with contextlib.redirect_stdout(io.StringIO()):
        ref, _, took = m.attempt("me", "me/data", [], 25, "x")
    assert ref and took >= 25 and not deleted and clock[0] - 1e6 > 29 * 60, ("a run still going", ref, took, deleted)


def calls(fault, says, delete=0, push=(0, "ok"), name="bodyscan-gpu", forget=0, **kw):
    """attempt with what Kaggle says at each second: (its answer or what it raised, the log after each writing, seconds, deletes, started)"""
    clock, log, deleted, began = [1e6], [], [], []
    m = module(clock, fault)
    m.NOTEBOOK, m.KERNEL, m.gpu_budget = name, tempfile.mkdtemp(), types.SimpleNamespace(record=lambda r: log.append(r[1] - r[0]))

    def kaggle(*a):
        clock[0] += 1
        if a[:2] == ("datasets", "delete"):
            deleted.append(clock[0])
            return delete, "500"
        if a[:2] == ("kernels", "delete"):
            assert a[2:] == (f"me/{name}", "-y"), ("another thing is deleted, or it asks first and waits", a)
            return forget, "404"
        if a[:2] == ("kernels", "push"):
            if isinstance(push, BaseException):
                raise push
            return push
        word = says(clock[0] - 1e6, deleted)
        if isinstance(word, BaseException):
            raise word
        return (0, f'"KernelWorkerStatus.{word}"') if word else (1, "")

    m.kaggle = kaggle
    with contextlib.redirect_stdout(io.StringIO()) as said:
        try:
            got = m.wait("me/run", 25, **kw) if kw else m.attempt("me", "me/data", [], 25, "x", lambda: began.append(1))
        except (AssertionError, KeyboardInterrupt) as e:
            got = e
    shutil.rmtree(m.KERNEL)
    return got, log, clock[0] - 1e6, deleted, began, said.getvalue()


def corners(fault=None):
    queued = "QUEUED"
    got, log, took, deleted, began, _ = calls(fault, lambda t, d: queued)
    assert got[0] is None and 600 <= took < 640 and log == [1500, 0] and deleted and began, ("a full queue", got, log, took)
    got, log, took, *_ = calls(fault, lambda t, d: None if 95 < t < 125 else queued)
    assert got[0] is None and took < 640 and log[-1] == 0, ("one answer lost while queued", got, log, took)
    got, log, _, deleted, _, said = calls(fault, lambda t, d: queued, delete=1)
    assert got[0] and log[-1] == 1500 and len(deleted) == 3 and "still on Kaggle" in said, ("still armed: it would run twice", log, said)
    for ends, runs, again in (("COMPLETE", 60, False), ("ERROR", 60, True), ("ERROR", 0, True), ("ERROR", 700, False)):      # its turn came as it was given up:
        # with its files, without them, or with them and they failed: that is no reason to run them once more elsewhere
        got, log, took, deleted, *_ = calls(fault, lambda t, d: queued if not d else "RUNNING" if t < d[0] - 1e6 + runs else ends)
        assert (got[0] is None) == again and abs(log[-1] - runs) < 30 and took < 660 + runs and len(deleted) == 1, ("its turn came", ends, got, log)
    got, log, took, *_ = calls(fault, lambda t, d: None if d and t < d[0] - 1e6 + 5 else queued)
    assert got[0] is None and log[-1] == 0, ("one answer lost after it was given up", got, log)
    got, log, *_ = calls(fault, lambda t, d: None if d else queued)
    assert got[0] and log[-1] == 1500, ("no answer any more: it may be running", got, log)
    for words in ("Maximum batch GPU session count of 2 reached", "Maximum weekly GPU quota of 30.00 hours has been reached"):
        got, log, took, deleted, began, _ = calls(fault, lambda t, d: queued, push=(1, words))
        assert got[0] is None and took < 30 and log[-1] == 0 and deleted and not began, ("no place", words, got, log, took)
    for lost in ((1, "Connection reset by peer"), KeyboardInterrupt()):
        got, log, _, deleted, *_ = calls(fault, lambda t, d: "RUNNING", push=lost)
        assert isinstance(got, (AssertionError, KeyboardInterrupt)) and log[-1] == 1500 and not deleted, ("it may have started", got, log)
    got, log, _, deleted, *_ = calls(fault, lambda t, d: KeyboardInterrupt() if t > 60 else "RUNNING")
    assert isinstance(got, KeyboardInterrupt) and log[-1] == 1500 and not deleted, ("stopped here while it ran there", got, log)
    for end in ("ERROR", "CANCEL_ACKNOWLEDGED"):
        got, log, took, *_ = calls(fault, lambda t, d: "RUNNING" if t < 100 else end)
        assert got[0] == "me/bodyscan-gpu" and took < 130 and log[-1] < 130, (end, got, took)
    _, _, took, *_ = calls(fault, lambda t, d: queued, queue_minutes=3)
    assert 180 <= took < 200, ("the caller's own limit", took)


def given_up(fault=None):
    """a notebook goes only if this push made it, and only when it is sure that it does not run"""
    ours, queued = "Kernel version 1 successfully pushed.", lambda t, d: "QUEUED"
    late = lambda runs: lambda t, d: "QUEUED" if not d else "RUNNING" if t < d[0] - 1e6 + runs else "ERROR"      # its turn comes as its files go
    for words, delete, says, goes in ((ours, 0, queued, True),
                                      (ours, 1, queued, False),      # its files are still there
                                      (ours, 0, late(700), False), (ours, 0, late(0), False),      # it ran: its log says why it failed
                                      ("Kernel version 2 successfully pushed.", 0, queued, False),
                                      ("Kernel version 14 successfully pushed.", 0, queued, False),
                                      ("get version 1.8.2. Kernel version 7 successfully pushed.", 0, queued, False)):
        got, *_, said = calls(fault, says, delete=delete, push=(0, words), name="bodyscan-exp-x")
        assert ("given up and is deleted" in said) == goes, ("the notebook", words, delete, said)
    said = calls(fault, queued, push=(0, ours))[-1]
    assert "is deleted" not in said, "the notebook that all garments share"
    said = calls(fault, queued, push=(0, ours), name="bodyscan-exp-x", forget=1)[-1]
    assert "bodyscan-exp-x is still on Kaggle" in said and "is deleted" not in said, "Kaggle did not delete it, and nobody is told"


def experiment():
    """exp/run.py: its name is free again and it ends in 3 when no machine came; its results come down when one did"""
    sys.path[:0] = [os.path.join(os.path.dirname(HERE), "exp")]
    import run as x
    for ref, said, code, brings in ((None, "queued", 3, 0), ("me/run", "COMPLETE", 0, 1), ("me/run", "COMPLETE", 1, 0), ("me/run", "ERROR", 1, 1),
                                    ("me/run", "RUNNING (still not finished: look)", None, 0)):
        with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as work:
            fetched = []

            def download(ref):
                fetched.append(ref)
                if brings:
                    open(os.path.join(out, "trial.txt"), "w").close()

            def attempt(owner, data, jobs, minutes, label, started):
                started()
                return ref, said, 1.0

            x.HERE = work
            x.K = types.SimpleNamespace(user=lambda: "me", kaggle=lambda *a: (0, "ready"), attempt=attempt, download=download)
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    got = x.main("t", 5, "true", [], out)
                except SystemExit:
                    got = None
            assert got == code and fetched == ([ref] if code in (0, 1) else []), (said, got, fetched)
            assert bool(os.listdir(out)) == (ref is not None), ("the name", said, os.listdir(out))
    with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as work:      # stopped while the files get ready
        dropped = []

        def kaggle(*a):
            if a[1] == "status":
                raise KeyboardInterrupt
            return 0, ""

        x.HERE, x.K = work, types.SimpleNamespace(user=lambda: "me", kaggle=kaggle, drop=dropped.append)
        try:
            x.main("t", 5, "true", [], out)
        except KeyboardInterrupt:
            pass
        assert dropped, "stopped before the run, its files stay on Kaggle"


def all_of_it(seed, fault=None):
    slow(fault)
    corners(fault)
    given_up(fault)
    rng = np.random.default_rng(seed)
    for _ in range(150):
        play(rng, fault)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    all_of_it(seed)
    experiment()
    missed = []
    for f in FAULTS:
        try:
            all_of_it(seed, f)
            missed.append(f)
        except (AssertionError, KeyError, IndexError, TypeError):
            pass
    assert not missed, ("faults not caught", missed)
    print(f"ok: 150 jobs, {len(FAULTS)} planted faults caught")
