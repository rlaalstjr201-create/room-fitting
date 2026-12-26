"""One step of a pair of trousers, or the solver's checks, on a free GPU (anywhere.py: Kaggle, else Modal) with the files it needs.
  python drape/gpu/send_trousers.py sew <name> <job.npz> <fabric.json>                    -> drape/out_exp/<name>/sew.npz
  python drape/gpu/send_trousers.py wear <name> <job.npz> <fabric.json> <sew.npz>         -> .../worn.npz      NeDO
  python drape/gpu/send_trousers.py settle <name> <job.npz> <fabric.json> <worn.npz>      -> .../settle.npz
  python drape/gpu/send_trousers.py tests <name>      NeDO against the textbook, and its planted faults; what they said is in trial.txt"""
import pathlib
import sys

import anywhere

GPU = pathlib.Path(__file__).resolve().parent
COMMON = ["hem_layers.py", "garment_steps.py", "../quality_gate.py", "../hem_roll.py"]
NEDO = [*COMMON, "nedo_job.sh", "nedo_wear.py", "trouser_motion.py", "nedo_cloth.py", "nedo_energy.py", "nedo_tests.py"]
PPF = [*COMMON, "host.sh", "ppf_trousers.py", "ppf_scene.py", "ppf_cloth.py", "build_solver.py", "results/solver_rest_from_uv.tgz"]
GIVEN = ["job.npz", "fabric.json"]
# the step: (minutes it may take, ours that go up, the caller's files and their names there, what is run there)
STEPS = {"sew": (15, PPF, GIVEN, "bash host.sh setup && bash host.sh trousers sew"),
         "wear": (15, NEDO, [*GIVEN, "sewn.npz"], "bash nedo_job.sh wear"),
         "settle": (15, PPF, [*GIVEN, "worn.npz"], "bash host.sh setup && bash host.sh trousers settle"),
         "tests": (15, NEDO, [], "bash nedo_job.sh tests")}


def main(argv, send=anywhere.main):
    if len(argv) < 2 or argv[0] not in STEPS or len(argv) - 2 != len(STEPS[argv[0]][2]):
        raise SystemExit(__doc__)
    minutes, ours, names, line = STEPS[argv[0]]
    return send(argv[1], minutes, line, [str((GPU / f).resolve()) for f in ours] + [f"{f}={n}" for f, n in zip(argv[2:], names)])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
