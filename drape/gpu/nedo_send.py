"""Sends NeDO's jobs to a free GPU (anywhere.py: Kaggle, else Modal) with the files they need.
  python drape/gpu/nedo_send.py wear <name> <job.npz> <film of the sewing.npz> <fabric.json>    -> drape/out_exp/<name>/worn.npz
  python drape/gpu/nedo_send.py tests <name>      the textbook checks and their planted faults; what they said is in trial.txt"""
import pathlib
import sys

import anywhere

GPU = pathlib.Path(__file__).resolve().parent
MINUTES = {"wear": 15, "tests": 15}      # a pair of trousers takes 6 on a T4, one round of the checks 2
CODE = ["nedo_job.sh", "nedo_cloth.py", "nedo_energy.py", "trouser_motion.py", "nedo_wear.py", "nedo_tests.py", "garment_steps.py",
        "../quality_gate.py", "../hem_roll.py"]


def files(what, given):
    """what goes up, each as path or path=name there"""
    names = ["job.npz", "sewn.npz", "fabric.json"] if what == "wear" else []
    if len(given) != len(names):
        raise SystemExit(__doc__)
    return [str((GPU / f).resolve()) for f in CODE] + [f"{f}={n}" for f, n in zip(given, names)]


def main(argv, send=anywhere.main):
    if len(argv) < 2 or argv[0] not in MINUTES:
        raise SystemExit(__doc__)
    job, name = argv[:2]
    return send(name, MINUTES[job], f"bash nedo_job.sh {job}", files(job, argv[2:]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
