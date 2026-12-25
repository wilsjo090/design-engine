"""trace3.py state.pkl out.pkl: the engine's own trace of the members (3D graph) and the eyes (cylinders of supports and loads)."""
import sys, pickle, time
import numpy as np, graph2d as G
t = time.time(); d = G.load(sys.argv[1])
from engine.fea import bars as B
from engine.frame import geometry as FG
from engine.graph import nodes_fea as NF
class Got(Exception): pass
nets = {}
real = B.trace
def grab(*a, **k):
    for follow in (False, True):
        k["follow"] = follow; k["size"] = 0.0
        nets[follow] = real(*a, **k)
    raise Got()
B.trace = grab
kw = {k: d[k] for k in ("smoothing", "avoid_body", "min_thickness", "check", "skin", "trim", "even", "walls", "mirror", "fillet", "edge", "edge_shape", "bar_form", "bar_joints", "bar_section") if k in d}
kw["members_as"] = "bars"
try:
    NF._result(d["key"], d["state"], d["body"], d["keep_body"], **kw)
except Got: pass
print("inputs", {k: d["inputs"][k] for k in sorted(d["inputs"])}); print({k: kw[k] for k in ("min_thickness", "walls", "skin", "fillet", "edge", "edge_shape")})
eyes = []
for c in d["check"][0]:
    P = c.triangles.reshape(-1, 3); 
    # pieces: connected by shared points
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    _, i = np.unique(P.round(3), axis=0, return_inverse=True); i = i.reshape(-1, 3); n = i.max() + 1
    m = sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), shape=(n, n)); _, lab = cg.connected_components(m, directed=False)
    for q in np.unique(lab):
        tr = c.triangles[lab[i[:, 0]] == q]; p = tr.reshape(-1, 3); N = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]); A = np.linalg.norm(N, axis=1)
        w, V = np.linalg.eigh((N.T / np.maximum(A, 1e-12)) @ N); ax = V[:, 0]; k = int(np.abs(ax).argmax())
        o = [j for j in range(3) if j != k]; M = np.c_[2 * p[:, o], np.ones(len(p))]; s = np.linalg.lstsq(M, (p[:, o] ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2); mid = np.zeros(3); mid[o] = s[:2]; mid[k] = (p[:, k].min() + p[:, k].max()) / 2
        eyes.append((c.kind, c.load, mid.round(2), k, round(float(r), 2), p[:, k].min().round(2), p[:, k].max().round(2)))
        print(c.kind, c.load, c.amount, c.vector, "case", c.case, "axis", "xyz"[k], "mid", mid.round(1), "r", round(float(r), 2), "from", p[:, k].min().round(1), "to", p[:, k].max().round(1))
for f, n in nets.items():
    print("follow", f, "joints", len(n.joints), "members", n.members, "pieces", len(n.a))
n = nets[False]
def walls(p):
    q = 28 - np.abs(p); q[2] = min(28 - p[2], abs(p[2] + 28)) if True else 0
    return p.round(1), q.round(1)
for m in np.unique(n.branch):
    o = np.flatnonzero(n.branch == m); print(m, [tuple(n.a[j].round(1)) for j in o] + [tuple(n.b[o[-1]].round(1))], "w", n.width[o].round(1), "sec", n.section[o].round(0)[:1], "span", n.span[o].round(1)[:1])
pickle.dump(dict(nets={k: dict(vars(v)) for k, v in nets.items()}, eyes=eyes), open(sys.argv[2], "wb")); print(f"{time.time() - t:.0f} s")
