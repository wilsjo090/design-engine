"""size3.py out.json grams rounds [key=value]: the widths of polish.py's members and rings from the part's own stress, at one mass."""
import sys, time, json, os
import numpy as np, trimesh
from scipy.spatial import cKDTree
import polish as Q, view
from engine import fields as F
from engine.grid import Grid
from engine.backend import to_host
from engine.graph import nodes_fea as NF
Q.P.update(voxel=0.5, pictures=0); Q.arguments(sys.argv[4:]); quiet = lambda *a: None
grams, rounds = float(sys.argv[2]), int(sys.argv[3]); LOW, HIGH, RLOW, RHIGH = 4.0, 13.0, 4.0, 7.0      # (never under the recipe's Min thickness)
d, W, nodes, members, S = Q.setup(quiet); E = [n for n in nodes if n["eye"] is not None]; cond, mat, _ = d["check"][:3]; best = None; t0 = time.time()
held = [n for n in E if os.environ.get("HELD") and W[min(n["walls"])].name in os.environ["HELD"].split(",")]
for k in range(rounds):
    strips = Q.layout(S, nodes, members, quiet); f, lo, vx = Q.body(S, nodes, strips, W, say=lambda t: print("    ", t) if "piece" in t and not t.startswith("1 ") else None)
    v, t, _ = view.surface(f, lo, vx); res, _, _ = NF._check(F.body_from_mesh(trimesh.Trimesh(v, t, process=False), 3.0), cond, mat, "medium"); r = res.report
    now = dict(w=[m["w"] for m in members], ring=[n["ring"] for n in sorted(E, key=lambda n: n["eye"])], mass=r["mass"], sf=r["min_safety"], deflection=r["max_displacement"])
    print(f"{k}: {r['mass']:.1f} g, SF {r['min_safety']:.3f}, {r['max_displacement']:.2f} mm, peak {r['max_away']:.0f} MPa at {np.round(r['max_away_at'], 0)}  ({time.time() - t0:.0f} s)", flush=True)
    if abs(r["mass"] / grams - 1) < 0.04 and (best is None or now["sf"] ** 2 / now["deflection"] > best["sf"] ** 2 / best["deflection"]): best = now; json.dump(best, open(sys.argv[1], "w"))
    if k == rounds - 1: break
    grid = Grid.block(np.asarray(lo, float), vx, (0, 0, 0), f.shape); s = to_host(F.Context(grid).eval_full(res.fields["stress"])); at = np.argwhere((f < 0) & (f > -1.3 * vx)); x = lo + vx * at; s = s[tuple(at.T)]
    D = [cKDTree(m["pts"]).query(x)[0] - m["w"] / 2 for m in members]
    for n in E:
        c = W[min(n["walls"])].k; y = x - n["p"]; D.append(np.where((np.abs(y[:, c]) < 5) & (np.linalg.norm(np.delete(y, c, 1), axis=1) < n["r"] + n["ring"] + 0.5), -50.0, 99.0))
    own = np.argmin(D, axis=0); far = np.ones(len(x), bool)
    for n in held: far &= np.linalg.norm(np.delete(x - n["p"], W[min(n["walls"])].k, 1), axis=1) > n["r"] + 1.5
    T = np.array([np.percentile(s[(own == i) & far], float(os.environ.get('PCT', 97))) if ((own == i) & far).sum() > 20 else 0 for i in range(len(D))])
    mid = np.exp(np.mean(np.log(np.maximum(T[T > 0], 1)))); grow = np.where(T > 0, np.clip((np.maximum(T, 1) / mid) ** 0.6, 0.75, 1.35), 1)
    w0, g0 = np.array(now["w"]), np.array([n["ring"] for n in E]); L = np.array([len(m["pts"]) * 1.2 for m in members])
    per = lambda c: (np.clip(w0 * grow[:len(w0)] * c, LOW, HIGH), np.clip(g0 * grow[len(w0):] * c, RLOW, RHIGH))
    mass = lambda w, g: float((w * L * 0.85 * Q.P["deep"]).sum() + sum(np.pi * ((n["r"] + q) ** 2 - n["r"] ** 2) * 8 for n, q in zip(E, g)))
    want = mass(w0, g0) + (grams - r["mass"]) * 1000; a, b = 0.3, 3.0
    for _ in range(40): c = (a + b) / 2; a, b = (c, b) if mass(*per(c)) < want else (a, c)
    w, g = per(c)
    for m, q in zip(members, w): m["w"] = float(q)
    for n, q in zip(E, g): n["ring"] = float(q)
if best: print("best", {q: (np.round(x, 1).tolist() if isinstance(x, list) else round(x, 3)) for q, x in best.items()})
