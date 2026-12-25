"""polish.py out [key=value]: a part of flat walls drawn on its rounded skin (skin.py) from its traced members: each member a strip along
a fair curve, all strips and eye rings one outline on the skin, its inside corners arcs, its depth one smooth field and its edges
rounded (or bevelled) where outline and faces meet. Nothing is joined, so there are no joints to show."""
import sys, time, json
import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
import brgen2 as B, graph2d as G, net as N, view
from skin import Skin, WORK
P = dict(voxel=0.4, R=10.0, out=5.0, deep=7.0, eye=8.0, ramp=4.0, axis=5.0, least=4.5, most=9.0, fill=1.0, ring=4.0, bend=7.0, open=0.75, least_open=3.0, round=1.3,
         inner=1.0, bore=0.7, B=0.0, D=0.0, crisp=0.5, turn=55.0, soft=0.012, short=1.65, blend=8.0, thin=4.5, merge=11.0, cav=2.5, smooth=0.4, pictures=1)
NAMES = dict(state="br.pkl", net="brnet.pkl", sizes="")


def rmax(a, b, r):
    """a and b both, the edge between them an arc of r."""
    return np.minimum(np.maximum(a, b) + r, 0) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) - r


def cavity(p):
    """The tubes' inside, its edges where they meet rounded."""
    p = np.asarray(p); r = P["cav"]
    a = np.maximum(np.abs(p[..., 1]), np.abs(p[..., 2])) - 20.0
    b = np.maximum(np.maximum(np.abs(p[..., 0]), np.abs(p[..., 1])) - 20.0, p[..., 2] - 20.0)
    return np.maximum(np.minimum(a, b), r) - np.hypot(np.minimum(a - r, 0), np.minimum(b - r, 0))


def chains(S, nodes, members):
    """[(node numbers, member numbers)]: members that run on through a joint within `turn` degrees of straight are one chain."""
    way = {}
    for q, m in enumerate(members):
        x, _ = S.line(np.array([nodes[m["a"]]["q"], nodes[m["b"]]["q"]]), 1.0, rounds=8); m["line"] = x; k = max(2, min(6, len(x) // 3))
        for e, d in (("a", x[k] - x[0]), ("b", x[-1 - k] - x[-1])):
            n = S.normal(x[0 if e == "a" else -1][None])[0]; d = d - (d @ n) * n; way[q, e] = d / np.linalg.norm(d)
    angle = lambda u, v: np.degrees(np.arccos(np.clip(-way[u] @ way[v], -1, 1)))
    on = {}
    for i, n in enumerate(nodes):
        if n["eye"] is not None: continue
        ends = [(q, e) for q, m in enumerate(members) for e in "ab" if m[e] == i]
        pairs = sorted((angle(u, v) - 0.4 * min(members[u[0]]["section"], members[v[0]]["section"]), u, v) for j, u in enumerate(ends) for v in ends[j + 1:])
        for _, u, v in pairs:
            if angle(u, v) < P["turn"] and u not in on and v not in on: on[u], on[v] = v, u
    out, left = [], set(range(len(members)))
    while left:
        q = min(left); e = "a"; seen = {q}
        while (q, e) in on and on[q, e][0] not in seen:    # back to the chain's start
            q, f = on[q, e]; e = "b" if f == "a" else "a"; seen.add(q)
        ns, ms = [members[q][e]], []
        while True:
            o = "b" if e == "a" else "a"; ms.append(q); left.discard(q); ns.append(members[q][o])
            if (q, o) not in on or on[q, o][0] not in left: break
            q, e = on[q, o]
        out.append((ns, ms))
    return out


def layout(S, nodes, members, say=print):
    """Every chain's fair curve with its widths: [(points, half widths)]; the joints move with the heaviest chain through them."""
    for n in nodes: n["q"] = S.onto(n["p"]); n["set"] = n["eye"] is not None
    strips = []; weight = lambda c: sum(members[m]["section"] * len(members[m]["line"]) for m in c[1])
    for ns, ms in sorted(chains(S, nodes, members), key=weight, reverse=True):
        p = np.array([nodes[i]["q"] for i in ns]); soft = [0.3 if nodes[i]["set"] else P["soft"] for i in ns[1:-1]]
        x, at = S.line(p, soft)
        for i, j in zip(ns, at):
            if not nodes[i]["set"]: nodes[i]["q"], nodes[i]["set"] = x[j].copy(), True
        w = np.zeros(len(x)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        for m, a, b in zip(ms, at, at[1:]): w[a:b + 1] = members[m]["w"]; members[m]["pts"] = x[a:b + 1]
        w = ndimage.gaussian_filter1d(w, P["blend"] / max(s[-1] / (len(x) - 1), 1e-6), mode="nearest")
        for first, i, m in ((True, ns[0], ms[0]), (False, ns[-1], ms[-1])):   # an eye close to its joint: a lug, its sides from the ring to the bar
            n = nodes[i]
            if n["eye"] is None: continue
            j = at[1] if first else at[-2]; L = s[j] if first else s[-1] - s[j]; r = n["r"] + n["ring"]; d = s if first else s[-1] - s
            much = np.clip((members[m]["w"] - P["thin"]) / 2.5, 0, 1)      # (a thin bar just runs into the ring)
            if L < P["short"] * r and much > 0:
                w = np.where(d < L, np.maximum(w, w[j] + much * (2 * r - w[j]) * (1 - d / L)), w)
        w = ndimage.gaussian_filter1d(w, 1.5 / max(s[-1] / (len(x) - 1), 1e-6), mode="nearest")
        strips.append((x, w / 2)); say(f"   chain {ns}: {s[-1]:.0f} mm, {w.min():.1f}-{w.max():.1f} wide")
    return strips


def dense(x, w, h=0.2):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; q = np.linspace(0, s[-1], int(s[-1] / h) + 2)
    return CubicSpline(s, x)(q), np.interp(q, s, w)


def outline(S, nodes, strips, W):
    """The solid's outline on the skin's vertices, and what the voxels need to work it out exactly: [(points of a core's edge, radius)]."""
    s = np.full(len(S.v), 99.0)
    for x, w in strips:
        x, w = dense(x, w); a = np.gradient(w, np.linalg.norm(x[1] - x[0])); c = np.sqrt(1 - np.clip(a, -0.7, 0.7) ** 2)      # (the hull of its discs: a taper's sides are tangents)
        d, i = cKDTree(x).query(S.v, workers=WORK, distance_upper_bound=30.0); ok = np.isfinite(d); i = i[ok]; d = d[ok]; L = np.linalg.norm(x[1] - x[0])
        t = i * L + np.where(np.abs(a[i]) > 0.05, a[i], 0) / c[i] * d; past = (t < 0) | (t > (len(x) - 1) * L); s[ok] = np.minimum(s[ok], np.where((i == 0) | (i == len(x) - 1), d - w[i], np.where(past, 99.0, d * c[i] - w[i])))
    for n in nodes:
        if n["eye"] is not None:
            k = W[min(n["walls"])].k; o = [j for j in range(3) if j != k]; side = S.v[:, k] * n["p"][k] > 0
            d = np.hypot(S.v[:, o[0]] - n["p"][o[0]], S.v[:, o[1]] - n["p"][o[1]]) - n["r"] - n["ring"]; s = np.where(side, np.minimum(s, d), s)
    s = S.distance(s); lab, n = S.areas(s > 0); big = np.array([s[lab == i].max() for i in range(n)])
    for i in np.flatnonzero(big < P["least_open"]): s[lab == i] = -0.5
    s = S.distance(s); lab, n = S.areas(s > 0); big = [float(s[lab == i].max()) for i in range(n)]
    q = np.array([max(round(min(P["bend"], P["open"] * b) * 4) / 4, 0.25) for b in big])
    cores = []; best = np.full(len(s), 99.0)
    for r in np.unique(q):                                 # the biggest disc that rolls round each opening: its corners' radius
        mine = np.isin(lab, np.flatnonzero(q == r)); g = np.where(mine, s, -np.abs(s)); p = S.contour(g, r)
        if not len(p): continue
        d = cKDTree(p).query(S.v, workers=WORK)[0]; cores.append((p, r)); best = np.minimum(best, np.where(mine & (s >= r), -d, d) - r)
    return -best, cores, [(round(b, 1), float(r)) for b, r in zip(big, q)]


def body(S, nodes, strips, W, box=((-70, 70), (-28, 28), (-98, 28)), say=print):
    """(values, lo, voxel), negative inside."""
    vx = P["voxel"]; lo = np.array([-72.0, -30.0, -100.0]) - 0.13; shape = tuple(int(np.ceil(e / vx)) for e in (144.3, 60.3, 130.3))
    s, cores, sizes = outline(S, nodes, strips, W); say(f"outline; openings (inscribed radius, fillet) {sorted(sizes)[::-1]}")
    ax = [lo[k] + vx * np.arange(shape[k]) for k in range(3)]; f = np.full(int(np.prod(shape)), 5.0, np.float32)
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    cav = cavity(X); on = np.flatnonzero(cav > -1.5); X, cav = X[on], cav[on]
    top = S.depth(X); k = top < 4.5; on, X, cav, top = on[k], X[k], cav[k], top[k]; out, base = S.faces(X)
    q = S.onto(X, 2)
    for m in nodes:                                         # round an eye straight along its axis: its ring is a cylinder, also beside an inside corner, where the skin's normals fan out
        if m["eye"] is None: continue
        w = W[min(m["walls"])]; o = [j for j in range(3) if j != w.k]; d = np.hypot(X[:, o[0]] - m["p"][o[0]], X[:, o[1]] - m["p"][o[1]]) - m["r"] - m["ring"]
        i = np.flatnonzero((X[:, w.k] * w.s > 12) & (d < P["axis"])); a = X[i].astype(float); u = np.zeros(3); u[w.k] = w.s; a[:, w.k] = m["p"][w.k]
        for _ in range(6): a = a - (S.depth(a) / np.maximum(S.normal(a) @ u, 0.35))[:, None] * u
        h = 1 - np.clip(d[i] / P["axis"], 0, 1); h = (h * h * h * (h * (6 * h - 15) + 10))[:, None]; h[np.abs(S.depth(a)) > 0.3] = 0; q[i] = S.onto(h * a + (1 - h) * q[i], 2)
    near = S.tree.query(q, workers=WORK)[1]; e = s[near].copy(); close = np.flatnonzero(np.abs(e) < 4.0); qc = q[close]; best = np.full(len(close), 99.0)
    for p, r in cores: best = np.minimum(best, cKDTree(p).query(qc, workers=WORK)[0] - r)
    e[close] = np.where(e[close] > 0.6, np.maximum(e[close], 0.3), -best)     # (well inside an opening its own value does)
    eye = np.full(len(X), 99.0); bore = np.full(len(X), -99.0)
    for m in nodes:
        if m["eye"] is None: continue
        w = W[min(m["walls"])]; o = [j for j in range(3) if j != w.k]; d = np.hypot(X[:, o[0]] - m["p"][o[0]], X[:, o[1]] - m["p"][o[1]]); side = X[:, w.k] * w.s > 12
        eye = np.where(side, np.minimum(eye, d - m["r"] - m["ring"]), eye); bore = np.where(side, np.maximum(bore, m["r"] - d), bore)
    t = np.clip(eye / P["ramp"], 0, 1); t = t * t * t * (t * (6 * t - 15) + 10); deep = P["eye"] + (P["deep"] - P["eye"]) * t
    under = np.maximum(-cav, -base - deep)                  # the inner face: the hollow's, or the bars' own depth under the skin
    side = B.section(e, out, P["B"], P["D"], P["crisp"]) if P["B"] > 0 else rmax(e, out, P["round"])
    g = np.maximum(rmax(side, under, P["inner"]), rmax(bore, np.maximum(out, under), P["bore"]))
    for k, (a, b) in enumerate(box): g = np.maximum(g, np.maximum(a - X[:, k], X[:, k] - b))
    f[on] = g; f = f.reshape(shape)
    if P["smooth"] > 0: f = ndimage.gaussian_filter(f, P["smooth"] / vx)
    f[f == 0] = 1e-5
    lab, k = ndimage.label(f < 0); size = np.sort(np.bincount(lab.ravel())[1:])[::-1]
    say(f"{k} piece(s) {(size[:4] * vx ** 3).round().astype(int).tolist()} mm3, {size[0] * vx ** 3 / 1000:.1f} cm3"); return f, lo, vx


def setup(say=print):
    d = G.load(NAMES["state"]); raw, eyes = N.read(NAMES["net"]); W = N.tee(); nodes, members = N.graph(raw, eyes, W, merge=P["merge"], say=lambda *a: None)
    for m in members: m["w"] = float(np.clip(P["fill"] * m["section"] / P["deep"], P["least"], P["most"]))
    for n in nodes: n["ring"] = P["ring"]
    if NAMES["sizes"]:
        z = json.load(open(NAMES["sizes"]))
        for m, w in zip(members, z["w"]): m["w"] = w
        for n in nodes:
            if n["eye"] is not None: n["ring"] = z["ring"][n["eye"]]
    return d, W, nodes, members, Skin(d["body"], cavity, eyes, P["R"], P["out"], cache=f"skin_{P['R']:g}_{P['out']:g}.npz", say=say)


def arguments(a):
    for x in a:
        k, v = x.split("=")
        if k in NAMES: NAMES[k] = v
        else: assert k in P, k; P[k] = float(v)


SPOTS = [((-24, -24, -24), -120, -18), ((-24, 24, -24), 140, 12), ((24, -24, -24), -50, -14), ((-51, -24, 24), -115, 28), ((9, 24, -20), 100, 8), ((31, -24, -5), -70, 10)]


def joints(f, lo, vx, out, spots=SPOTS, colour=(0.45, 0.78, 0.73), half=17):
    """Close-ups of joints, the same ones as brgen2's."""
    from PIL import Image
    v, t, n = view.surface(f, lo, vx); o = Image.new("RGB", (1500, 500 * ((len(spots) + 2) // 3)))
    for i, (c, az, el) in enumerate(spots):
        c = np.array(c, float); view.picture(v, t, n, out + "_t.png", az=az, el=el, size=(500, 500), focus=(*(c - half), *(c + half)), colour=colour, fov=26)
        o.paste(Image.open(out + "_t.png"), (500 * (i % 3), 500 * (i // 3)))
    o.save(out + "_close.png")


if __name__ == "__main__":
    arguments(sys.argv[2:]); t0 = time.time(); say = lambda x: print(f"  {time.time() - t0:5.1f} s  {x}", flush=True)
    d, W, nodes, members, S = setup(say); say(f"{len(nodes)} joints, {len(members)} members, {len(S.v)} points on the skin")
    strips = layout(S, nodes, members, say); f, lo, vx = body(S, nodes, strips, W, say=say); name = sys.argv[1]
    np.savez(name + ".npz", body=f, lo=lo, voxel=vx)
    if P["pictures"]: B.pictures(f, lo, vx, name); joints(f, lo, vx, name); say("pictures")
