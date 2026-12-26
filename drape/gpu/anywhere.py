"""A job on whichever free GPU has room: Kaggle first, and when no machine comes there within ten minutes (kaggle_run.QUEUE) Modal, within its day's share.
Neither: exit 3, use Colab. Nobody has to sit and watch a queue (the user, 2026-12-26).
  python drape/gpu/anywhere.py <name> <minutes> "<shell line run in the folder of the files>" <file>[=<name there>] [...]
Results: drape/out_exp/<name>/. exp/run.py and modal_run.py do the work and keep the two accounts; each is started with its own libraries."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

DRAPE = pathlib.Path(__file__).resolve().parent.parent
FULL = 3      # both runners' word for "not here"


def gather(files, folder):
    """the files copied into `folder` under the names they have there; their paths"""
    pairs = [(f, os.path.basename(f)) if os.path.exists(f) or "=" not in f else f.rsplit("=", 1) for f in files]
    names = [n.lower() for _, n in pairs]      # Windows takes A.npz and a.npz for one
    if len(set(names)) < len(names):
        raise SystemExit(f"two files of one name: {sorted(n for n in set(names) if names.count(n) > 1)}")
    return [shutil.copy(f, os.path.join(folder, n)) for f, n in pairs]


def call(command, libraries):
    env = dict(os.environ, PYTHONPATH=str(DRAPE.parent / libraries), PYTHONUTF8="1")
    return subprocess.run([sys.executable, "-u", *map(str, command)], env=env).returncode


def main(name, minutes, line, files, call=call):
    out = DRAPE / "out_exp" / name
    with tempfile.TemporaryDirectory() as d:
        here = gather(files, d)
        code = call([DRAPE / "exp" / "run.py", name, minutes, line, *here], ".pylib_kaggle")
        if code != FULL:
            return code
        job = pathlib.Path(d, f"..{name}.zip")
        with zipfile.ZipFile(job, "w", zipfile.ZIP_DEFLATED) as z:
            for f in here:
                z.write(f, os.path.basename(f))
        out.mkdir(parents=True, exist_ok=True)
        code = call([DRAPE / "gpu" / "modal_run.py", job, minutes, out, "--", line], ".pylib")
    if not any(out.iterdir()):
        out.rmdir()      # nothing came: the name is free again
    if code == FULL:
        print("no room on Kaggle nor on Modal today: use Colab")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4:]))
