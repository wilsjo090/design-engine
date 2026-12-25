"""brgen2.py out [key=value]: a part of flat walls drawn again from its traced members (net.py). In its wall every member is a
flat strip, all of a wall's strips one outline, so their joints are plain corners of that outline; walls meet in square corner
joints both share, flush. Then one ball rolled round the outside of everything (every inside corner an arc of `fillet`) and
one inside (every edge an arc of `round`)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(ROOT))
from plane import Raster
import graph2d as G, net as N, view
P = dict(voxel=0.5, deep=7.0, fill=1.0, least=5.5, most=8.0, ring=3.4, bend=5.0, fillet=4.5, small=2.0, round=1.3, B=0.0, D=0.0, crisp=0.6, soft=0.0, flare=0.0, open=0.6, least_open=3.4, grow_open=1.8, smooth=0.0, stop=-1.0, light=5.5, heavy=25.0, more=0.0, run=9.0, lug=1.0, short=1.8, pictures=1, strict=1)
SIZES = {}


def sized(nodes, members, path, more=0.0):
    """The widths `size.py` found (`more`: mm added to each: a band takes some away)."""
    import json
    s = json.load(open(path))
    for m, w, q in zip(members, s["w"], s["deep"]): m["w"], m["deep"] = w + more, q
    for n in nodes:
        if n["eye"] is not None: n["ring"] = s["ring"][n["eye"]] + more / 2


if __name__ == "__main__":
    for a in sys.argv[2:]:
        q, x = a.split("=")
        if q == "sizes": SIZES["sizes"] = x; continue
        assert q in P, q; P[q] = float(x)
t0 = time.time(); tick = lambda what: print(f"  {time.time() - t0:5.1f} s  {what}", flush=True)
smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 3 / (6 * k * k)
smax = lambda a, b, k: -smin(-a, -b, k)

from engine import fields as F
from engine.grid import Grid
from engine import backend
from engine.backend import to_host
import trimesh
from skimage import measure


def distance(f, lo, vx, level, reach, sharp=None):
    """The exact distance to f's surface at `level`, on f's samples (< 0 inside; right within `reach` of it)."""
    tiny = 2e-3 * vx                                       # (a sample on the surface itself: flat triangles, wrong signs)
    f = np.where(np.abs(f - level) < tiny, level + tiny, f)
    v, t, _, _ = measure.marching_cubes(f, level)
    body = F.body_from_mesh(trimesh.Trimesh(v * vx + lo, t[:, ::-1] if flip(f, level) else t, process=False), reach)
    grid = Grid.block(np.asarray(lo, float), vx, (0, 0, 0), f.shape)
    xp = backend.cupy() if backend.use_gpu_for(f.size) else np
    return np.array(to_host(F.Context(grid, xp=xp).eval_full(body)), np.float32)


_flip = {}
def flip(f, level):
    if "w" not in _flip:                                   # which way skimage winds a body that is negative inside
        x = np.linalg.norm(np.indices((12, 12, 12)) - 5.5, axis=0) - 3
        v, t, _, _ = measure.marching_cubes(x, 0.0); _flip["w"] = trimesh.Trimesh(v, t, process=False).volume < 0
    return _flip["w"]


def closed(f, lo, vx, r):
    """Every inside corner an arc of r."""
    return distance(distance(f, lo, vx, 0.0, r + 3 * vx), lo, vx, r, r + 3 * vx) + r


def opened(f, lo, vx, r):
    """Every outside corner an arc of r."""
    return -closed(-f, lo, vx, r)


def section(s, a, B, D, soft):
    """A wall's edge: its face (a = 0), a band B wide and D deep, the side (s = 0). B, D: numbers or arrays."""
    c = (s / B + a / D + 1) / np.sqrt(1 / B ** 2 + 1 / D ** 2)
    return smax(smax(a, c, soft), s, soft)


ring = lambda n: n.get("ring", P["ring"])


def widths(nodes, members):
    for m in members:
        m.setdefault("deep", P["deep"] if m["section"] >= P["heavy"] else P["light"])     # (light members are not as deep as the wall)
        if "w" not in m:
            m["w"] = float(np.clip(P["fill"] * m["section"] / m["deep"], P["least"], P["most"]))


def corners(R, s, r, share):
    """Every inside corner of the outline rounded to r, in an opening too small for that to `share` of its inscribed circle's."""
    lab, n = ndimage.label(s > 0); big = ndimage.maximum(s, lab, np.arange(1, n + 1)); least = P["least_open"]
    for i in range(1, n + 1):
        if big[i - 1] < least:
            q = R.distance(np.where(lab == i, -np.abs(s), np.abs(s) + 1e-3))
            s = np.maximum(s, least - big[i - 1] - q) if big[i - 1] > least - P["grow_open"] else np.where(lab == i, -np.abs(s), s)
    s = R.distance(s); lab, n = ndimage.label(s > 0); out = s.copy(); big = ndimage.maximum(s, lab, np.arange(1, n + 1)); done = {}
    for i in range(1, n + 1):
        q = round(min(r, share * float(big[i - 1])), 1)
        if q < 0.4: continue
        if q not in done: done[q] = R.closed(s, q)
        near = ndimage.binary_dilation(lab == i, iterations=2); out[near] = done[q][near]
    return R.distance(out)


def outline(k, walls, nodes, members, inside, level=0.0):
    """Wall k's solid outline as distances on a raster: strips, the eyes' rings, and square ends into the corner joints."""
    W = walls[k]; a, b = W.a, W.b; T = W.T
    mine = [m for m in members if k in m["walls"] and m["deep"] > level - 0.01]; own = [n for n in nodes if k in n["walls"]]
    if not mine and not own:
        return None
    lo, hi = np.array([-90.0, -48.0, -118.0]), np.array([90.0, 48.0, 48.0])     # (room for the ball outside)
    R = Raster((lo[a], lo[b]), (hi[a], hi[b]), 0.4); s = np.full(R.n, 1e3)
    wide, ends = {}, []
    for m in members:
        for q in "ab": wide[m[q]] = max(wide.get(m[q], 0), m["w"])
    next_ = {}                                            # (the widest member at a joint in the wall comes to it as wide as the next)
    for i in range(len(nodes)):
        w = sorted(m["w"] for m in members if i in (m["a"], m["b"])); next_[i] = w[-2] if len(w) > 1 else 1e3
    for m in mine:
        A, B = nodes[m["a"]], nodes[m["b"]]; r = m["w"] / 2; f = P["flare"]
        L = np.linalg.norm(A["p"] - B["p"]); at = []
        for q, n in (("a", A), ("b", B)):                 # at an eye a member widens; a short one is the eye's lug, its sides tangents
            at.append((wide[m[q]] / 2 if len(n["walls"]) > 1 else min(r, next_[m[q]] / 2)) if n["eye"] is None else max(r + f, P["lug"] * (n["r"] + ring(n)) if L < P["short"] * (n["r"] + ring(n)) else 0))
        s = np.minimum(s, R.capsule(A["p"][[a, b]], at[0], B["p"][[a, b]], at[1] + 1e-6))
    for i, n in enumerate(nodes):
        if k not in n["walls"]: continue
        c = n["p"][[a, b]]
        if n["eye"] is not None:
            s = np.minimum(s, np.hypot(R.X - c[0], R.Z - c[1]) - n["r"] - ring(n)); continue
        for j in n["walls"] - {k}:                        # into the other wall's column, as wide as the joint's widest member
            V = walls[j]; e = np.zeros(3); e[V.k] = V.s
            q = n["p"].copy(); q[V.k] = V.mid; q[W.k] = W.mid; q = q + 6.5 * e
            convex = not inside(q[None])[0]
            d = e[[a, b]] * (1 if convex else -1); L = T / 2; back = max(0.0, -float((n["p"][V.k] - V.mid) * V.s) * (1 if convex else -1))
            c = n["p"].copy(); c[V.k] = V.mid; c = c[[a, b]]; w = wide[i] / 2; x = np.array([-d[1], d[0]])
            h = max(T / 2, back)                          # (back to where the joint is)
            s = np.minimum(s, R.polygon([c + x * w - d * h, c - x * w - d * h, c - x * w + d * L, c + x * w + d * L]))
            if convex: ends.append((d, float(c @ d) + L, x, float(c @ x), w + P["bend"] + 1))
    s = corners(R, R.distance(s), P["bend"], P["open"])
    if P["soft"]: s = R.soft(s, P["soft"])
    R.s0 = s
    if ends:
        Q = np.zeros(R.n + (3,)); Q[..., a] = R.X; Q[..., b] = R.Z; Q[..., W.k] = W.mid; out = ~inside(Q)
    for d, at, x, c, near in ends:                                    # past an edge the outline goes on as it is there
        far = np.maximum(R.X * d[0] + R.Z * d[1] - (at - 0.6), 0)
        s = np.where(out & (far > 0) & (far < 5) & (np.abs(R.X * x[0] + R.Z * x[1] - c) < near), R.at(s, R.X - far * d[0], R.Z - far * d[1]), s)
    return R, s


def build(nodes, members, walls, design, say=tick):
    """(values, lo, voxel): the part on samples, negative inside."""
    vx = P["voxel"]; lo = np.array([-72.6, -30.6, -100.6]); shape = tuple(int(np.ceil(n / vx)) for n in (145.2, 61.2, 131.2))
    ax = [lo[k] + vx * np.arange(shape[k]) for k in range(3)]
    grid = Grid.block(lo, vx, (0, 0, 0), shape); xp = backend.cupy() if backend.use_gpu_for(np.prod(shape)) else np
    D = np.array(to_host(F.Context(grid, xp=xp).eval_full(design)), np.float32)
    inside = lambda p: ndimage.map_coordinates(D, np.moveaxis((np.asarray(p) - lo) / vx, -1, 0), order=1, mode="nearest") < -0.3
    widths(nodes, members)
    X = [ax[k].astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)]) for k in range(3)]
    box = lambda h, c: np.maximum(np.maximum(np.abs(X[0] - c[0]) - h[0], np.abs(X[1] - c[1]) - h[1]), np.abs(X[2] - c[2]) - h[2])
    beam, leg = box((80, 28, 28), (0, 0, 0)), box((28, 28, 100), (0, 0, -40))
    outers = {0: leg, 1: np.minimum(beam, box((28, 28, 60), (0, 0, -50))), 2: beam}      # each wall's own outside, on through concave corners
    if P["B"] > 0:                                         # the band runs out before a corner joint, as a stopped chamfer
        near = np.full(shape, 1e3, np.float32)
        for n in nodes:
            if len(n["walls"]) > 1:
                near = np.minimum(near, np.sqrt(sum((X[k] - n["p"][k]) ** 2 for k in range(3))))
        q = np.clip((near - P["stop"]) / P["run"], 0, 1); q = np.maximum(q * q * (3 - 2 * q), 0.02) if P["stop"] >= 0 else 1.0
        band = (P["B"] * q, P["D"] * q)
    f = np.full(shape, 9.0, np.float32); keep = np.zeros(shape, np.float32)
    for k, W in enumerate(walls):
        z = ax[W.k].astype(np.float32).reshape([-1 if i == W.k else 1 for i in range(3)]); p = W.out - W.s * z
        depths = sorted({m["deep"] for m in members if k in m["walls"]} | {W.T})
        for deep in depths:                                # everything as deep as the lightest member, the heavier ones deeper
            got = outline(k, walls, nodes, members, inside, deep)
            if got is None: continue
            R, s = got; sh = [1, 1, 1]; sh[W.a], sh[W.b] = shape[W.a], shape[W.b]
            s = R.at(s, ax[W.a], ax[W.b]).astype(np.float32).reshape(sh)
            if deep == depths[0]:                         # (the small openings in this wall)
                lab, n = ndimage.label(R.s0 > 0); r_ = ndimage.maximum(R.s0, lab, np.arange(1, n + 1))
                small = np.isin(lab, 1 + np.flatnonzero(r_ < 1.5 * P["fillet"]))
                if small.any():
                    q = np.clip(R.at(R.soft(np.where(small, np.clip(R.s0 / 1.0 + 0.5, 0, 1), 0.0), 0.4), ax[W.a], ax[W.b]), 0, 1).astype(np.float32).reshape(sh)
                    keep = np.maximum(keep, q * ((p > -1) & (p < W.T + 3)))
            side = section(s, outers[W.k], *band, P["crisp"]) if P["B"] > 0 else smax(s, D, 1.0)
            f = np.minimum(f, np.maximum(smax(side, p - deep, 1.0), -p))      # (edges a hair soft: sharp ones alias on the samples)
    f = np.maximum(f, D).astype(np.float32); say("walls")
    f = np.where(f == 0, 1e-4, f)
    big = closed(f, lo, vx, P["fillet"])
    if keep.max() > 0 and P["small"] < P["fillet"]:       # an opening the big ball would close keeps the small one's corners
        big = big + keep * (closed(f, lo, vx, P["small"]) - big)
    f = big.astype(np.float32); say("inside corners")
    if P["strict"]:
        f = np.maximum(f, D)
    if P["round"] > 0:
        hole = f.copy(); f = opened(f, lo, vx, P["round"]); say("edges")
    if not P["strict"]:                                    # (only fillets may leave the design space: the eyes' bores stay open)
        for n in nodes:
            if n["eye"] is not None:
                c = walls[min(n["walls"])]
                f = np.maximum(f, n["r"] - np.sqrt((X[c.a] - n["p"][c.a]) ** 2 + (X[c.b] - n["p"][c.b]) ** 2) - 50.0 * (np.abs(X[c.k] - c.mid) > 7))
    if P["smooth"] > 0:
        f = ndimage.gaussian_filter(f, P["smooth"] / vx)
    lab, n = ndimage.label(f < 0); size = np.bincount(lab.ravel())[1:]
    say(f"{n} piece(s) {sorted((size * vx ** 3).round().astype(int).tolist())[::-1][:4]}, {float(size.max()) * vx ** 3 / 1000:.1f} cm3, outside the design space by {float((D * (f < 0)).max()):.2f} mm")
    return f, lo, vx


def pictures(f, lo, vx, out, views=((-60, 22), (30, 18), (-125, 14), (130, -12)), size=(700, 650), colour=(0.45, 0.78, 0.73), **k):
    from PIL import Image
    v, t, n = view.surface(f, lo, vx); o = Image.new("RGB", (size[0] * 2, size[1] * ((len(views) + 1) // 2)))
    for i, (az, el) in enumerate(views):
        view.picture(v, t, n, out + "_t.png", az=az, el=el, size=size, colour=colour, **{"zoom": 1.12, "fov": 26, **k}); o.paste(Image.open(out + "_t.png"), (size[0] * (i % 2), size[1] * (i // 2)))
    o.save(out + ".png")


if __name__ == "__main__":
    d = G.load("br.pkl"); raw, eyes = N.read("brnet.pkl"); W = N.tee(); nodes, members = N.graph(raw, eyes, W, say=lambda *a: None); tick(f"{len(nodes)} joints, {len(members)} members")
    if SIZES.get("sizes"):
        sized(nodes, members, SIZES["sizes"], P["more"])
    f, lo, vx = build(nodes, members, W, d["body"])
    np.savez(sys.argv[1] + ".npz", body=f, lo=lo, voxel=vx)
    if P["pictures"]: pictures(f, lo, vx, sys.argv[1]); tick("pictures")

    # close-ups of the joints where walls meet
    from PIL import Image
    v, t, n = view.surface(f, lo, vx); o = Image.new("RGB", (1500, 1000))
    spots = [((-24, -24, -24), -120, -18), ((-24, 24, -24), 140, 12), ((24, -24, -24), -50, -14), ((-51, -24, 24), -115, 28), ((9, 24, -20), 100, 8), ((31, -24, -5), -70, 10)]
    for i, (c, az, el) in enumerate(spots):
        c = np.array(c, float); view.picture(v, t, n, sys.argv[1] + "_t.png", az=az, el=el, size=(500, 500), focus=(*(c - 17), *(c + 17)), zoom=1.0, colour=(0.45, 0.78, 0.73), fov=26)
        o.paste(Image.open(sys.argv[1] + "_t.png"), (500 * (i % 3), 500 * (i // 3)))
    o.save(sys.argv[1] + "_close.png"); tick("close-ups")
