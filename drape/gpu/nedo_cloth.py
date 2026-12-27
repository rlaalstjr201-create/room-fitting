"""NeDO (github.com/zhojyu/nedo) run on our cloth (nedo_energy.py), on a GPU. NEDO: the folder its source was cloned into. Metres, z up; inside, y up."""
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

import nedo_energy as energy

NEDO = os.environ.get("NEDO", "nedo_src")
energy.swap(NEDO)
sys.path.insert(0, NEDO)
from nedo.collision.topology import mesh_topology, morton_mesh_permutation      # noqa: E402
from nedo.config import inference_weights, load_checkpoint, load_config      # noqa: E402
from nedo.model import ModelBuilder      # noqa: E402
from nedo.nn.network import LearnedOptimizer      # noqa: E402
from nedo.solver.solver import Solver      # noqa: E402
from nedo.state import Control, State      # noqa: E402

DEV, DT = torch.device("cuda"), 1 / 300
WEIGHTS = os.path.join(NEDO, "checkpoints", "2026-12-08.pt")
FILM = 60      # steps between two pictures of the film: five a second


def up(X):
    return np.stack([X[..., 0], X[..., 2], -X[..., 1]], -1)


def down(X):
    return np.stack([X[..., 0], -X[..., 2], X[..., 1]], -1)


def tensor(a, kind=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=kind, device=DEV)


def network():
    w = inference_weights(load_checkpoint(WEIGHTS))
    net = LearnedOptimizer(**w["config"]["network"]).to(DEV).eval()
    net.load_state_dict(w["network"])
    return net


def settings(fab, friction, damping, iterations):
    K, G, _, rho = energy.fabric(fab)
    cfg = load_config(os.path.join(NEDO, "config.yaml"))
    material = replace(cfg.material, density=rho, tri_ke=K, tri_ka=G - K, edge_ke=0.0, friction=friction)      # NeDO's bulk is tri_ka + tri_ke
    physics = replace(cfg.physics, dt=DT, gravity=9.81, damping_rate=damping, body_contact_radius=.002, cloth_contact_radius=.001, friction_eps=.01)
    return replace(cfg, material=material, physics=physics, solver=replace(cfg.solver, iterations=iterations, query_radius=.02))


def model(x, f, uv, fab, cfg, pin, stiff, layers, pressed):
    """NeDO's model of the cloth, with the pattern as its rest shape and our bending and weight"""
    m = ModelBuilder(x, f, pinned=pin, stitches=None).build(cfg.material, cfg.physics, filter_rings=cfg.solver.filter_rings)
    F = f.cpu().numpy()
    _, _, B, rho = energy.fabric(fab)
    inverse, area, thick = energy.rest(uv, F, layers)
    _, pairs, shared = (a.cpu().numpy() for a in mesh_topology(f))
    order = m.bending_indices.cpu().numpy()[:, 2:]
    assert (np.sort(order, 1) == np.sort(shared, 1)).all(), "the hinges are in another order"
    m.dm_inverse, m.face_area = tensor(inverse), tensor(thick)
    m.vertex_mass = tensor(energy.masses(F, thick, rho, len(x)))
    m.bending_weight = tensor(np.c_[energy.hinges(uv, F, pairs, shared, area, B, stiff), energy.rests(F, pairs, shared, pressed),
                                     energy.grips(uv, F, pairs, shared, area, fab)])
    return m


def moving(body, BF, moves, seconds):
    """(the body's closed triangles, time -> its points)"""
    if body is None:
        empty = torch.empty((0, 3), device=DEV)
        return torch.empty((0, 3), dtype=torch.long, device=DEV), lambda t: empty
    times, poses = energy.keys(body, moves, seconds)
    F, P = energy.closed(np.asarray(BF, np.int64), poses)
    P = tensor(up(P))

    def at(t):
        i = min(max(int(np.searchsorted(times, t, side="right")) - 1, 0), len(times) - 2)
        return torch.lerp(P[i], P[i + 1], min(max((t - times[i]) / (times[i + 1] - times[i]), 0.0), 1.0))
    return tensor(F, torch.long), at


def run(solver, x, held, body_at, pin_path, seconds):
    """(where the cloth ends, how far it still went in the last half second, the film, what went wrong or None)"""
    state, n, tail = State(x.clone(), torch.zeros_like(x)), round(seconds / DT), round(.5 / DT)
    film, half, last, bad = [x.clone()], x, body_at(0.0), None
    with torch.no_grad():
        for a, b in energy.batches(n, tail):
            controls = []
            for k in range(a + 1, b + 1):
                now = body_at(k * DT)
                carried = held if held is None or pin_path is None else held + tensor(up(np.asarray(pin_path(k * DT), float)))
                controls.append(Control(last, now, carried, None))
                last = now
            solver.step_many(state, controls)
            if b == n - tail:
                half = state.positions.clone()
            if b % FILM == 0:
                film.append(state.positions.clone())
            if (b % FILM == 0 or b == n) and not torch.isfinite(state.positions).all():
                bad = f"not a number after {b * DT:.2f} s"
                break
    return state.positions, float((state.positions - half).norm(dim=1).mean()), film, bad


def solve(tag, V, F, uv, seconds, fab, body=None, BF=None, moves=(), friction=.4, pin=None, pin_path=None, iterations=20, damping=0.0, stiff=None, layers=None,
          pressed=None):
    """uv (faces, 3, 2): each triangle's own rest shape. moves: [(pose, from, to)] of the body. pin: the held points; pin_path: time -> how far they have
    been carried. stiff, layers, pressed (energy.rests): per point, for cloth that is held.
    -> dict(X, moved: mean over the last half second, m, seconds: computing, film, bad)"""
    assert pin is not None or (stiff is None and layers is None and pressed is None), "the points are put in another order when none are held"
    cfg = settings(fab, friction, damping, iterations)
    x, f, uv = tensor(up(np.asarray(V, float))), tensor(np.asarray(F, np.int64), torch.long), np.asarray(uv)
    back = torch.arange(len(x), device=DEV)
    if pin is None:
        order, back, faces = morton_mesh_permutation(x, f)
        x, f, uv = x[order].contiguous(), back[f][faces].contiguous(), uv[faces.cpu().numpy()]
    m = model(x, f, uv, fab, cfg, None if pin is None else tensor(pin, torch.bool), stiff, layers, pressed)
    solid, body_at = moving(body, BF, moves, seconds)
    s = Solver(m, network(), solid, config=cfg.solver, prescribe_pins=pin is not None)
    began = time.time()
    X, moved, film, bad = run(s, x, None if pin is None else x[m.pinned].clone(), body_at, pin_path, seconds)
    X, film = (down(q[..., back, :].cpu().numpy()) for q in (X, torch.stack(film)))
    took = time.time() - began
    print(f"{tag}: {len(x)} points, {took:.0f} s for {seconds:.1f} s of cloth, still moving {moved * 1000:.2f} mm", f"BAD: {bad}" if bad else "", flush=True)
    return dict(X=X.astype(float), moved=moved, seconds=took, film=film.astype(np.float32), bad=bad)
