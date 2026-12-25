"""brgen.py out [key=value]: the table bracket as a shell: each flat wall's pattern cleaned, cut with a sloped band, all one skin."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(ROOT))
from plane import Raster
import graph2d as G, brwalls as W, view
P = dict(voxel=0.5, level=0.30, blur=1.0, grow=0.7, bend=3.6, soft=1.0, straight=2.2, least=60, B=2.4, D=3.4, back=1.0, crisp=0.8, k=3.5, edge=6.0, boss=3.0)
for a in sys.argv[2:]:
    q, x = a.split("="); P[q] = float(x)
t0 = time.time()
smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 3 / (6 * k * k)
smax = lambda a, b, k: -smin(-a, -b, k)
d = G.load("br.pkl"); st = d["state"]


def section(s, a, B, D, soft):
    c = (s / B + a / D + 1) / np.sqrt(1 / B ** 2 + 1 / D ** 2)
    return smax(smax(a, c, soft), s, soft)


vx = P["voxel"]; lo = np.array([-71.5, -29.5, -99.5]); shape = tuple(int(np.ceil(n / vx)) for n in (143, 59, 129))
ax = [lo[k] + vx * np.arange(shape[k]) for k in range(3)]
XYZ = [ax[k].astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)]) for k in range(3)]
f = np.full(shape, 9.0, np.float32)
for name, (u, v, m) in W.maps(st).items():
    k, s, a, b = W.WALLS[name]
    m = ndimage.gaussian_filter(m, P["blur"] / 0.5)
    lab, n = ndimage.label(m > P["level"])                  # (specks: other walls' members seen end on; those walls draw them)
    area = np.bincount(lab.ravel()) * 0.25; core = np.abs(u) < 19.0 if name[0] in "xyz" else None
    for q in range(1, n + 1):
        if area[q] < P["least"]:
            m = np.where(ndimage.binary_dilation(lab == q, iterations=3), 0.0, m)
    R = Raster((u[0] - 14, v[0] - 14), (u[-1] + 14, v[-1] + 14), 0.5)
    o = R.distance(np.pad(P["level"] - m, 28, constant_values=P["level"])[:R.n[0], :R.n[1]] if False else ndimage.map_coordinates(
        P["level"] - m, [(R.X - u[0]) / 0.5, (R.Z - v[0]) / 0.5], order=1, mode="nearest"))
    o = R.distance(R.soft(o, P["straight"]))                # wobbles shorter than a few widths even out
    o = R.closed(o - P["grow"], P["bend"])                  # fillets where members meet
    o = R.soft(o, P["soft"])
    sh = [1, 1, 1]; sh[a], sh[b] = shape[a], shape[b]
    s2 = R.at(o, ax[a], ax[b]).astype(np.float32).reshape(sh) if a < b else None
    depth = W.OUT - s * XYZ[k]                              # from the outer face in
    w = np.maximum(section(s2, -depth, P["B"], P["D"], P["crisp"]), section(s2, depth - W.T, P["back"], P["back"], P["crisp"]))
    if name[0] == "x":                                      # the leg's walls: only under the beam
        w = np.maximum(w, XYZ[2] + 11)
    f = smin(f, w.astype(np.float32), P["k"])
    print(name, n, "pieces of pattern")


def rbox(half, mid, r):
    q = [np.abs(XYZ[i] - mid[i]) - (half[i] - r) for i in range(3)]
    return np.sqrt(sum(np.maximum(c, 0) ** 2 for c in q)) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - r


r = P["edge"]
outer = np.minimum(rbox((90, 28, 28), (0, 0, 0), r), rbox((28, 28, 80), (0, 0, -40), r))
from engine import fields as F
from engine.fea import topology as T
from engine.grid import Grid
from engine.backend import to_host
grid = Grid.block(lo, vx, (0, 0, 0), shape)
ev = lambda b: np.array(to_host(F.Context(grid).eval_full(b)), np.float32)
conds = d["check"][0]; reach = T.skin_reach(2.5, d["min_thickness"], float(st["grid"][3]))
f = smax(f, outer.astype(np.float32), 0.8)
f = smin(f, ev(T.skin_body(conds, reach, beyond=6.0)), P["boss"])
f = np.maximum(f, ev(d["body"])).astype(np.float32)
lab, n = ndimage.label(f < 0); size = np.bincount(lab.ravel())[1:]
print("pieces", n, sorted((size * vx ** 3).round().astype(int).tolist())[::-1][:6])
f = np.where((lab > 0) & (lab != 1 + np.argmax(size)), 0.3, f).astype(np.float32)
print(f"{time.time() - t0:.0f} s, {float((f < 0).sum()) * vx ** 3 / 1000:.1f} cm3")
np.savez(sys.argv[1] + ".npz", body=f, lo=lo, voxel=vx)
v, t, nn = view.surface(f, lo, vx)
from PIL import Image
o = Image.new("RGB", (1400, 1300))
for i, (az, el) in enumerate(((-60, 22), (30, 18), (-125, 14), (130, -12))):
    view.picture(v, t, nn, sys.argv[1] + "_tmp.png", az=az, el=el, size=(700, 650), zoom=1.12, fov=26, colour=(0.45, 0.78, 0.73))
    o.paste(Image.open(sys.argv[1] + "_tmp.png"), (700 * (i % 2), 650 * (i // 2)))
o.save(sys.argv[1] + ".png"); print(f"{time.time() - t0:.0f} s in all")
