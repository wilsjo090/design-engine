"""gen.py state.pkl out [key=value ...]: the part as a smooth shell from the optimizer's member lines."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(ROOT))
from plane import Raster
import graph2d as G
P = dict(voxel=0.4, leg=3.4, edge=5.8, clear=7.0, eye=11.8, T=9.0, B=3.0, D=4.8, back=1.4, crisp=0.9, corner=2.4, bow=3.2, bend=16.0, band=7.4,
         rec=5.2, ct=7.0, cw=4.2, cb=3.0, cd=3.0, rib=3.4, kr=5.0, kc=1.6, end=15.0, sag=0.0, top=4.0, post=3.1, tie=1)
LAYOUT = sys.argv[1]
for a in sys.argv[3:]:
    k, x = a.split("=")
    if k == "layout":
        LAYOUT = x
    else:
        P[k] = float(x)
t0 = time.time()
EYES = [(21.0, 15.0), (101.5, 26.0), (182.0, 15.0)]; PLATE, H, L, DEPTH = 49.0, 57.0, 203.0, 28.0
d = G.load(sys.argv[1]); st = d["state"]; h = float(st["grid"][3])
TRACED = [(21.0, 15.0), (101.5, 24.0), (182.0, 15.0)] if LAYOUT != sys.argv[1] else EYES
st = G.load(LAYOUT)["state"]
smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 3 / (6 * k * k)
smax = lambda a, b, k: -smin(-a, -b, k)

# --- the layout: legs from the front wall, posts from the back wall -------------------------------------------------
legs = [(e, p[0]) for e, p in G.members(G.wall(st, "front"), h, TRACED, PLATE) if e != "?" and p[1] == PLATE]
posts = [(e, p[0]) for e, p in G.members(G.wall(st, "back"), h, TRACED, PLATE) if e != "?" and p[1] == PLATE]
feet = sorted({x for _, x in legs})
move = {}
for x in feet:
    e = next(q for q, y in legs if y == x)
    near = [y for q, y in legs if q != e and abs(y - x) < 45]
    move[x] = (x + near[0]) / 2 if near else (0.0 if x < 25 else L if x > L - 25 else x)   # legs of two eyes meet at the plate; end legs at its ends
legs = [(e, move[x]) for e, x in legs]
posts = [(e, EYES[e][0] if abs(x - EYES[e][0]) < 6 else x) for e, x in posts]
print("legs", [(e, round(x, 1)) for e, x in legs], "posts", [(e, round(x, 1)) for e, x in posts])

# --- the front layer's outline (x, z) ----------------------------------------------------------------------------------
R = Raster((-30, -30), (L + 30, H + 24))
zb = H - P["band"]                                     # the band under the plate's top: its lower edge
r = P["end"]
front = R.polygon([(0, H), (0, zb), (L, zb), (L, H)])
for e, x in legs:
    if x in (0.0, L):                                  # an end leg: from the corner's round to the eye's
        front = np.minimum(front, R.capsule(EYES[e], P["eye"], (r if x == 0 else L - r, H - r), r))
    else:
        front = np.minimum(front, R.capsule(EYES[e], P["eye"], (x, zb - 2.0), P["leg"]))
front = R.closed(front, P["bend"])
# the corners at the ends round
box = R.opened(np.maximum(np.maximum(-R.X, R.X - L), R.Z - H), r)
hull = np.minimum.reduce([R.capsule(EYES[0], P["eye"], (r, H - r), r), R.capsule(EYES[2], P["eye"], (L - r, H - r), r),
                          np.maximum(np.maximum(EYES[0][0] - R.X, R.X - EYES[2][0]), -26 - R.Z), R.polygon([(r, H), (r, H - r), (L - r, H - r), (L - r, H)])])
hull = R.soft(np.maximum(R.distance(hull), R.Z - H), 0.5)       # the part's outline seen from the front (open below)
front = np.maximum(front, box)
u = np.minimum(front, -hull)
u = np.where((np.abs(hull) < 0.8) & (front < 0.8), np.minimum(u, -0.4), u)    # (no line where the two outlines coincide)
sheet = R.distance(u)                    # the front layer; towards the plate its outer edges are the
own = R.soft(R.distance(front), 0.4)                              # hull's, rounded with it, and from there down get a band

zt_ = lambda v: v + 0.2
# --- its openings: the outline moved in by a leg's width, less the band, the posts and the eyes, corners round --------
most = lambda a, b: smax(a, b, P["bow"])                 # (a blend instead of a corner: sides gently bowed)
inner = most(hull + P["edge"], R.Z - zt_(zb))
for (e, x) in legs:                                    # an inner leg: its whole width between the void under it and the opening
    if x not in (0.0, L):
        inner = most(inner, -R.capsule(EYES[e], P["leg"] + 1.6, (x, zb - 2.0), P["leg"]))
inner = np.maximum(inner, front + 6.0)                 # (over the legs only, not the void under them)
for e, px in posts:                                   # a post from the eye up, as the back wall's stands
    ex, ez = EYES[e]
    inner = most(inner, -R.capsule((ex, ez), P["clear"], (px, zb + 9), P["post"] - 0.6))     # flared into its eye
throat = R.opened(inner, P["corner"])
solid = np.maximum(sheet, -throat)
solid = R.soft(R.distance(R.soft(solid, 0.5)), 0.4)

# --- the chord behind, eye to eye --------------------------------------------------------------------------------------
x0, z0 = EYES[0]; xm, zm = EYES[1]
line = lambda x: (zm - 9.5 - (z0 - 1.5)) * (1 - ((x - xm) / (xm - x0)) ** 2) + z0 - 1.5
xs = np.linspace(x0, EYES[2][0], 61)
chord = np.min([R.capsule((a, line(a)), P["cw"] + 1.6 * abs((a - xm) / (xm - x0)) ** 4, (b, line(b)), P["cw"] + 1.6 * abs((b - xm) / (xm - x0)) ** 4)
                for a, b in zip(xs, xs[1:])], axis=0)
chord = np.maximum(R.distance(chord), hull + 2.5)

# --- the ribs, seen from the side (y, z) ------------------------------------------------------------------------------
Q = Raster((-10, -10), (40, 70), 0.2)
def rib(ez):
    t = np.linspace(0, 1, 40)[:, None]
    c = [np.array(p) for p in ((DEPTH - 1.0, PLATE + 2), (DEPTH - 9.5, PLATE - 5.5), (P["T"] + 5.5, ez + 14), (P["T"] + 3.2, ez - 13))]
    curve = (1 - t) ** 3 * c[0] + 3 * t * (1 - t) ** 2 * c[1] + 3 * t * t * (1 - t) * c[2] + t ** 3 * c[3]
    out = Q.polygon(np.vstack([[(4.5, PLATE + 2)], [(4.5, ez - 13)], curve[::-1]]))
    hole = -Q.closed(-np.maximum(np.maximum(out + 3.9, P["T"] - 0.8 - Q.X), Q.Z - (PLATE - 2.0)), 2.2)
    s = np.maximum(out, -hole) if (hole < -1.5).any() else out
    return Q.soft(Q.distance(s), 0.4)


def section(s, a, B, D, soft):
    """s: distance to the outline, a: to the face (both < 0 in the solid): the face, a sloped band B wide and D deep, the wall."""
    c = (s / B + a / D + 1) / np.sqrt(1 / B ** 2 + 1 / D ** 2)
    return smax(smax(a, c, soft), s, soft)


vx = P["voxel"]; lo = np.array([-1.5, -1.5, -1.5]); shape = tuple(int(np.ceil(n)) for n in np.array([206, 31, 60]) / vx)
x, y, z = (lo[k] + vx * np.arange(shape[k]) for k in range(3))
sF = R.at(solid, x, z).astype(np.float32)[:, None, :]; Y = y[None, :, None].astype(np.float32)
f = np.maximum(section(sF, -Y, P["B"], P["D"], P["crisp"]), section(sF, Y - P["T"], P["back"], P["back"], P["crisp"]))
sO = R.at(R.soft(np.maximum(front, hull), 0.4), x, z).astype(np.float32)[:, None, :]
t = np.clip((46.0 - z) / 34.0, 0, 1); t = (t * t * (3 - 2 * t))[None, None, :].astype(np.float32)      # none at the plate, whole at the eyes
sE = R.at(own, x, z).astype(np.float32)[:, None, :]
f = np.maximum(f, section(sE, -Y, 0.05 + P["B"] * t, 0.05 + P["D"] * t, P["crisp"]) - 0.02)
for (e, px) in posts:
    ex, ez = EYES[e]
    s = Q.at(rib(ez), y, z).astype(np.float32)[None]
    a = np.abs(x - ex)[:, None, None] - P["rib"]
    f = smin(f, smax(section(s, a, 2.0, 1.6, P["crisp"]), sO + 3.2, 3.0), P["kr"])      # (its foot inside the eye)
from engine import fields as F
from engine.grid import Grid
from engine.backend import to_host
grid = Grid.block(lo, vx, (0, 0, 0), shape)
space = np.array(to_host(F.Context(grid).eval_full(d["body"])), np.float32)
f = smin(f, np.maximum(PLATE - z[None, None, :], 3.5 - Y).astype(np.float32), 4.0)
if P["tie"]:
    sC = R.at(chord, x, z).astype(np.float32)[:, None, :]
    c = np.maximum(section(sC, P["rec"] - Y, P["cb"], P["cd"], P["crisp"]), section(sC, Y - P["rec"] - P["ct"], 1.2, 1.2, P["crisp"]))
    f = smin(f, c, (P["kc"] + 3.4 * np.clip((Y - P["rec"] - 1.5) / 3.0, 0, 1)).astype(np.float32))    # crisp in front, a fillet behind
# the outer form: the front view's outline and the side view's; their edge crisp along the middle, sweeping wide at the ends
sB = R.at(hull, x, z).astype(np.float32)[:, None, :]
Zz = z[None, None, :].astype(np.float32)
e = np.clip((44.0 - np.minimum(x, L - x)) / 44.0, 0, 1)[:, None, None]
wide = (2.6 + 11.0 * e * e * (3 - 2 * e)).astype(np.float32)          # how far the top-front edge is rounded
side = smax(-Y, Zz - H, wide)
side = np.maximum(side, Y - DEPTH)
outer = smax(np.broadcast_to(sB, f.shape), side, 5.0)
f = smax(f, outer, 1.0)
near = np.zeros((shape[0], shape[1], 1), bool)          # the CAD's own holes: exact; its outer faces are the shell's
for i in range(6):
    near |= (np.hypot(x[:, None] - (22.0 + 31.8 * i), y[None] - 14.0) < 8.6)[..., None]
eye = np.zeros((shape[0], 1, shape[2]), bool)
for ex, ez in EYES:
    eye |= (np.hypot(x[:, None] - ex, z[None] - ez) < 8.0)[:, None]
over = np.where((near & (z > 40)) | eye, -9.0, space)[f < 0]
print("outside the design space at most %.2f mm, %.3f%% of the volume" % (over.max(), 100 * (over > 0.15).mean()))
f = np.where((near & (z > 40)) | eye, np.maximum(f, space), f).astype(np.float32)
lab, n = ndimage.label(f < 0)
print(f"{time.time() - t0:.0f} s, {float((f < 0).sum()) * vx ** 3 / 1000:.1f} cm3, pieces {n}")
np.savez(sys.argv[2] + ".npz", body=f, lo=lo, voxel=vx)
import view
v, t, nn = view.surface(f, lo, vx)
shots = dict(a=dict(az=-107, el=23, size=(1300, 600), zoom=1.72, fov=30), b=dict(az=-90, el=0, size=(1300, 440), zoom=1.75), c=dict(az=62, el=10, size=(1300, 560), zoom=1.75),
             d=dict(az=-112, el=16, size=(650, 520), focus=[0, 0, 0, 62, 20, 57], zoom=1.5), e=dict(az=-100, el=16, size=(650, 520), focus=[70, 0, 0, 135, 20, 57], zoom=1.5),
             f=dict(az=165, el=8, size=(650, 520), focus=[0, 0, 0, 40, 28, 57], zoom=1.4), g=dict(az=70, el=-12, size=(650, 520), focus=[70, 0, 0, 135, 28, 57], zoom=1.5))
from concurrent.futures import ThreadPoolExecutor
for k, q in shots.items():
    view.picture(v, t, nn, f"{sys.argv[2]}_{k}.png", **q)
from PIL import Image
I = {k: Image.open(f"{sys.argv[2]}_{k}.png") for k in shots}
o = Image.new("RGB", (1300, 620 + 440 + 560)); yy = 0
for k in "abc":
    o.paste(I[k], (0, yy)); yy += I[k].height
o.save(sys.argv[2] + ".png")
o = Image.new("RGB", (1300, 1040))
for n, k in enumerate("defg"):
    o.paste(I[k], (650 * (n % 2), 520 * (n // 2)))
o.save(sys.argv[2] + "_close.png"); print(f"{time.time() - t0:.0f} s in all")
