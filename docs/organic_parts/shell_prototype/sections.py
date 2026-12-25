"""sections.py NAME [key=value]: how much material every member really has along its line, beside what it should have."""
import sys, numpy as np, polish as Q
from scipy import ndimage
Q.arguments(sys.argv[2:]); d, W, nodes, members, S = Q.setup(lambda *a: None); Q.layout(S, nodes, members, lambda *a: None)
z = np.load(sys.argv[1] + ".npz"); f, lo, vx = z["body"], z["lo"], float(z["voxel"])
g = np.arange(-9, 9.01, 0.3); bad = 0
for q, m in enumerate(members):
    x = m["pts"]; t = np.gradient(x, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); n = S.normal(x); b = np.cross(n, t); A = []
    for k in range(len(x)):
        p = x[k] + g[:, None, None] * b[k] + (g - 5)[None, :, None] * n[k]
        on = ndimage.map_coordinates(f, ((p - lo) / vx).reshape(-1, 3).T, order=1, mode="nearest").reshape(len(g), len(g)) < 0
        lab, c = ndimage.label(on); r = np.hypot(g[:, None], g[None, :] - 5 + 3.5); near = lab[np.unravel_index(np.where(on, r, 99).argmin(), on.shape)] if on.any() else 0
        A.append((lab == near).sum() * 0.09 if near else 0.0)
    A = np.array(A); free = np.all([np.linalg.norm(x - o['q'], axis=1) > o['r'] + 2 for o in nodes if o['eye'] is not None], axis=0); x, A = x[free], A[free]
    if not len(A): continue
    bad += A.min() < 0.7 * m['w'] * Q.P['deep']; flag = "  <-- THIN" if A.min() < 0.7 * m["w"] * Q.P["deep"] else ""
    print(f"{q:2d} {m['a']:2d}-{m['b']:2d} {'/'.join(W[w].name for w in m['walls']):6s} w {m['w']:.1f}: should be {m['w'] * Q.P['deep']:.0f} mm2, thinnest {A.min():.0f} at {x[A.argmin()].round(0)}{flag}")
print(f"{sys.argv[1]}: {len(members)} members, {bad} thinner than they should be")
