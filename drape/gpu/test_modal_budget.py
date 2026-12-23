"""modal_budget.py on random months: jobs of any length at any time, some costing Modal more than we know, never pass the month's money.
python drape/gpu/test_modal_budget.py [seed]      0, or an error; each planted fault must be caught"""
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = open(os.path.join(HERE, "modal_budget.py"), encoding="utf-8").read()
FAULTS = [("MONTH = 27.0", "MONTH = 45.0"), ("calendar.monthrange(t.tm_year, t.tm_mon)[1] - t.tm_mday + 1", "1"),
          ("today += max(0.0, reported - before - today)", "today += 0"), ("if reported is None or", "reported = reported or 0.0\n    if"),
          ("cost(seconds) <= share", "0 <= share"), ("r[3] != run[3]", "True"), ("max(0.0, whole - today)", "whole"),
          ("day(now)[:7] == day(now + seconds)[:7] and", "")]


def module(old="", new=""):
    assert not old or SOURCE.count(old) == 1, old
    m = types.ModuleType("modal_budget")
    exec(compile(SOURCE.replace(old, new) if old else SOURCE, "modal_budget.py", "exec"), m.__dict__)
    return m


def month(m, r):
    """a month of jobs as they come; each that fits runs and costs up to its limit, and somebody else spends a little too"""
    start = 1796083200      # 2026-12-01 00:00 UTC
    now, runs, billed, by_day = start, [], 0.0, {}
    while now < start + 31 * 86400 - 1:
        seconds = float(r.uniform(60, 14400))
        share_left = m.share(now, runs, billed)[1]
        if m.fits(now, runs, seconds, billed):
            real = seconds * (0.000164 + 4 * 0.0000131 + 16 * 0.00000222) * r.uniform(0.2, 1)
            assert real <= share_left + 1e-9, f"a job of ${real:.2f} was let in with ${share_left:.2f} left today"
            assert m.day(now)[:7] == m.day(now + seconds)[:7], "a job runs into the next month"
            runs.append([now, real * r.choice([1, 0.5]), "job", len(runs)])      # our own sum may be too small: Modal's figure must hold us
            billed += real
            by_day[m.day(now)] = by_day.get(m.day(now), 0) + real
            now += seconds
        now += float(r.exponential(9000))
    assert billed <= 27 + 1e-9, f"${billed:.2f} in a month"
    assert max(by_day.values()) < 9 or len(by_day) > 3, "the money went in a few days"
    return billed


def check(m, seed):
    r = np.random.default_rng(seed)
    got = [month(m, r) for _ in range(20)]
    assert np.mean(got) > 15, f"most of the month's money was never used: ${np.mean(got):.2f}"
    noon = 1798027200.0      # 2026-12-23 12:00 UTC: nine days left
    assert abs(m.share(noon, [])[0] - 3.0) < 1e-9, "27 dollars over nine days are not 3 a day"
    assert abs(m.share(noon, [[noon, 2.5, "job", "x"]])[1] - 0.5) < 1e-9, "what was spent today is not taken off today's share"
    assert not m.fits(noon, [], 600, None), "a job started without Modal's own figure"
    assert not m.fits(noon, [], 600, float("nan")), "a job started with no number from Modal"
    assert not m.fits(noon, [], 600, 27.0), "a job started with the month's money spent"
    assert not m.fits(noon, [], 14400, 0.0) and m.fits(noon, [], 3600, 0.0), "the day's share does not decide"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a", "log.json")
        m.record([noon, 2.0, "job", "x"], p)
        m.record([noon, 0.5, "job", "x"], p)
        m.record([noon, 0.25, "job", "y"], p)
        assert abs(m.spent(noon, m.load(p)["runs"])[1] - 0.75) < 1e-9, "a run is not counted once, with its last cost"


def main(seed):
    check(module(), seed)
    for old, new in FAULTS:
        try:
            check(module(old, new), seed)
        except AssertionError as e:
            print("caught:", new or "(left out)", "|", str(e)[:100])
        else:
            sys.exit(f"a planted fault went unseen: {old} -> {new}")
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
