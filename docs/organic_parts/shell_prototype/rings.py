"""rings.py NAME...: every eye's bore radius and its ring's thickness, by rays in the eye's middle plane"""
import sys, numpy as np
from scipy.ndimage import map_coordinates
E = {"L1": ((-24, 0, -73.6), 0), "L2": ((24, 0, -73.6), 0), "E1": ((-49, 0, 24), 2), "E2": ((49, 0, 24), 2), "E3": ((-49, 0, -24), 2), "E4": ((49, 0, -24), 2)}
for n in sys.argv[1:]:
    z = np.load(n + ".npz"); f, lo, vx = z["body"], z["lo"], float(z["voxel"]); out = []
    for e, (p, k) in E.items():
        a = np.radians(np.arange(0, 360, 5)); u = np.zeros((72, 3)); i, j = [q for q in range(3) if q != k]; u[:, i], u[:, j] = np.cos(a), np.sin(a)
        r = np.arange(9, 30, 0.05); x = np.array(p, float) + u[:, None] * r[None, :, None]
        s = map_coordinates(f, ((x - lo) / vx).reshape(-1, 3).T, order=1, cval=9).reshape(72, -1) < 0
        first = np.argmax(s, 1); gone = np.argmax(~s & (np.arange(len(r)) > first[:, None]), 1); ok = s.any(1)
        out.append(f"{e} bore {r[first[ok]].min():.2f} ring {np.percentile((r[gone] - r[first])[ok & (gone > 0)], 5):.1f}{'' if ok.all() else f' open {(~ok).sum() * 5} deg'}")
    print(n, "|", " | ".join(out))
