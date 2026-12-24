"""A garment already worn, moved on to another body of the same pattern instead of being sewn and put on from the start.
Question (user, 2026-12-24): is it the same as from the start, and how much sooner? Same means: apart by no more than two runs of the
same job are, 0.41 cm. The arms go half way up on the old body and come down on the new one, the skin passing from one to the other.
  python rewear.py <old job.npz> <new job.npz> <fabric> <old worn.npz> <out.npz>      on the GPU host, after host.sh setup
  python drape/exp/rewear.py path <old job.npz> <new job.npz>                         here: how the skin passes over"""
import json
import os
import sys
import time

import numpy as np


def passing(old, new, up=0.5):
    from garment_steps import sway
    a, b = np.stack(sway(old, up)), np.stack(sway(new, up))
    x = np.clip((np.arange(len(a)) / (len(a) - 1) - 0.25) / 0.5, 0, 1)[:, None, None]
    x = x * x * (3 - 2 * x)
    return a + x * (b - a)


def load(old, new):
    with np.load(old, allow_pickle=True) as a, np.load(new, allow_pickle=True) as b:
        a, b = dict(a), dict(b)
    for k in ("F", "UV", "sew", "pid", "BF", "body_idx"):
        assert np.array_equal(a[k], b[k]), f"{k} differs: not the same pattern, or not the same kind of body"
    return a, b


def main(old, new, fabric, worn, out):
    import ppf_cloth as P
    import ppf_crumple as C
    from garment_steps import Cloth, rest_on, untangle
    began = time.time()
    a, b = load(old, new)
    P.patched()
    with np.load(worn, allow_pickle=True) as R:
        V = (R["before"] if "before" in R.files else R["V"]).astype(float)      # as it was before it was creased
    here = [d for d in sys.path[:2] if os.path.exists(os.path.join(d, "fabrics.json"))][0]
    with open(os.path.join(here, "fabrics.json"), encoding="utf-8") as h:
        par = P.params(json.load(h)[fabric])
    f, BF = Cloth(b, ""), b["BF"].astype(np.int32)
    A = passing(a["body"].astype(float), b["body"].astype(float))
    memory, deep = float(b.get("memory", C.MEMORY)), float(b.get("hem", C.HEM))
    host, W = C.Host(f, par, BF, "rewear", C.doubled(f, deep), memory), f.weld(V)
    ball, _ = host.solve("crumple", W, C.CLOSE + 0.3, at=round(C.CLOSE * C.FPS))
    with open("bend_memory.txt", "w") as h:
        h.write(str(memory))
    X, moved = host.solve("wear again", untangle(W, f.Fw, A[0], BF), 0.2 + C.UP + 3.0, body=A[0], moves=C.lifts(A), ref=ball)
    X, moved = rest_on(lambda x: host.solve("wear on", x, 2.0, body=A[-1], ref=ball), X, moved)
    np.savez_compressed(out, V=X[f.inv].astype(np.float32), body=b["body"][-1], moving=moved, seconds=time.time() - began)
    print(f"done rewear in {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "path":
        sys.path[:0] = ["drape/gpu", "drape"]
        a, b = load(*sys.argv[2:4])
        A = passing(a["body"].astype(float), b["body"].astype(float))
        fastest = 100 * np.linalg.norm(np.diff(A, axis=0), axis=2).max()
        print(len(A), f"poses; fastest point {fastest:.2f} cm a pose; ends on the new body:", np.allclose(A[-1], b["body"][-1], atol=1e-6))
        np.savez_compressed("drape/out_exp/reach/next/pass.npz", A=A[::4].astype(np.float32))
    else:
        main(*sys.argv[1:])
