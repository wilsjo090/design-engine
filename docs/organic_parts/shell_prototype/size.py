"""size.py out.json grams rounds [key=value]: the members' widths and the rings from the part's own stress, at one mass: what is stressed
more than the rest gets wider, what is stressed less narrower."""
import os, sys, json, time
import numpy as np
from scipy import ndimage
import brgen2 as B, graph2d as G, net as N, view, trimesh
from engine import fields as F
from engine.grid import Grid
from engine.backend import to_host
from engine.graph import nodes_fea as NF
B.P.update(voxel=0.6, deep=8.0, bend=6.0, round=0.0, least=4.5, fill=1.15, smooth=0.0)
for a in sys.argv[4:]:
    q, x = a.split("="); B.P[q] = float(x)
PCT = float(os.environ.get('PCT', 97))      # 0: the mean energy (stiffness), else this percentile of the stress (strength)
grams, rounds = float(sys.argv[2]), int(sys.argv[3]); LOW, HIGH, RLOW, RHIGH = float(os.environ.get('LOW', 4)), 13.0, float(os.environ.get('RLOW', 4)), 7.0
d = G.load("br.pkl"); raw, eyes = N.read("brnet.pkl"); W = N.tee(); nodes, members = N.graph(raw, eyes, W, say=lambda *a: None)
B.widths(nodes, members); E = [n for n in nodes if n["eye"] is not None]
for n in E: n["ring"] = B.P["ring"]
if os.environ.get("START"): B.sized(nodes, members, os.environ["START"])
for m in members: m["w"] = float(np.clip(m["w"], LOW, HIGH))
for n in E: n["ring"] = float(np.clip(n["ring"], RLOW, RHIGH))      # (never thinner than Min thickness, also from an older start)
fixed = [n for n in E if W[min(n["walls"])].k == 0]
cond, mat, _ = d["check"][:3]; best = None; t0 = time.time()
for k in range(rounds):
    f, lo, vx = B.build(nodes, members, W, d["body"], say=lambda t: print("    ", t) if "piece" in t else None)
    v, t, _ = view.surface(f, lo, vx)
    res, text, _ = NF._check(F.body_from_mesh(trimesh.Trimesh(v, t, process=False), 3.0), cond, mat, "medium"); r = res.report
    print(f"{k}: {r['mass']:.1f} g, SF {r['min_safety']:.3f}, {r['max_displacement']:.2f} mm, peak {r['max_away']:.0f} MPa at {np.round(r['max_away_at'], 0)}  ({time.time() - t0:.0f} s)", flush=True)
    now = dict(w=[m["w"] for m in members], deep=[m["deep"] for m in members], ring=[n["ring"] for n in sorted(E, key=lambda n: n["eye"])], mass=r["mass"], sf=r["min_safety"], deflection=r["max_displacement"])
    if abs(r["mass"] / grams - 1) < 0.05 and (best is None or now["sf"] ** 2 / now["deflection"] > best["sf"] ** 2 / best["deflection"]):
        best = now; json.dump(best, open(sys.argv[1], "w"))
    grid = Grid.block(np.asarray(lo, float), vx, (0, 0, 0), f.shape); s = to_host(F.Context(grid).eval_full(res.fields["stress"]))
    at = np.argwhere((f < 0) & (f > -1.3 * vx) if PCT else f < 0); x = lo + vx * at; s = s[tuple(at.T)]
    # each surface sample belongs to the nearest member or ring
    D = []
    for m in members:
        a, b = nodes[m["a"]]["p"], nodes[m["b"]]["p"]; u = b - a; q = np.clip((x - a) @ u / (u @ u), 0, 1); D.append(np.linalg.norm(x - a - q[:, None] * u, axis=1) - m["w"] / 2)
    for n in E:
        c = W[min(n["walls"])].k; y = x - n["p"]; rad = np.linalg.norm(np.delete(y, c, 1), axis=1)
        D.append(np.where((np.abs(y[:, c]) < 5) & (rad < n["r"] + n["ring"] + 0.5), -50.0, 99.0))
    own = np.argmin(D, axis=0); far = np.ones(len(x), bool)
    for n in fixed: far &= np.linalg.norm(np.delete(x - n["p"], 0, 1), axis=1) > n["r"] + 1.5
    S = np.array([(np.percentile(s[(own == i) & far], PCT) if PCT else np.sqrt(np.mean(s[(own == i) & far] ** 2))) if ((own == i) & far).sum() > 20 else 0 for i in range(len(D))])
    if k == rounds - 1: break
    mid = np.exp(np.mean(np.log(np.maximum(S[S > 0], 1))))
    grow = np.clip((np.maximum(S, 1) / mid) ** 0.6, 0.75, 1.35)
    w0 = np.array(now["w"]); g0 = np.array([n["ring"] for n in E]); H = np.array([m["deep"] for m in members]); L = np.array([np.linalg.norm(nodes[m["a"]]["p"] - nodes[m["b"]]["p"]) for m in members])
    per = lambda c: (np.clip(w0 * grow[:len(w0)] * c, LOW, HIGH), np.clip(g0 * grow[len(w0):] * c, RLOW, RHIGH))
    mass = lambda w, g: float((w * L * 0.8 * H).sum() + sum(np.pi * ((n["r"] + q) ** 2 - n["r"] ** 2) * 8 for n, q in zip(E, g)))
    want = grams / r["mass"] * mass(w0, g0); lo_, hi_ = 0.3, 3.0
    for _ in range(40):
        c = (lo_ + hi_) / 2; lo_, hi_ = (c, hi_) if mass(*per(c)) < want else (lo_, c)
    w, g = per(c)
    for m, q in zip(members, w): m["w"] = float(q)
    for n, q in zip(E, g): n["ring"] = float(q)
print("best", {q: (np.round(x, 1).tolist() if isinstance(x, list) else round(x, 3)) for q, x in best.items()})
for m, q in zip(members, S): print("  ", nodes[m["a"]]["p"].round(0), nodes[m["b"]]["p"].round(0), "w", round(m["w"], 1), "deep", m["deep"], "stress", round(q))
print("rings", S[len(members):].round(0))
