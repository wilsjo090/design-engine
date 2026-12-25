"""brwalls.py: the bracket's six walls, each seen from outside: the material across its 8 mm."""
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw
import graph2d as G
T = 8.0
# name: (axis across, side, axis u, axis v)
WALLS = {"y+": (1, 1, 0, 2), "y-": (1, -1, 0, 2), "z+": (2, 1, 0, 1), "z-": (2, -1, 0, 1), "x+": (0, 1, 1, 2), "x-": (0, -1, 1, 2)}
OUT = 28.0


def maps(st, step=0.5):
    g, rho = st["grid"], st["density"].astype(np.float32); h = g[3]
    out = {}
    for name, (k, s, a, b) in WALLS.items():
        lo = np.array([-72.0, -30.0, -100.0]); hi = np.array([72.0, 30.0, 30.0])
        u = np.arange(lo[a], hi[a], step); v = np.arange(lo[b], hi[b], step)
        U, V = np.meshgrid(u, v, indexing="ij"); m = 0
        # past its borders a wall goes on as it is there: members run out over the corner into the next wall
        lim = {0: (-69.4, 69.4), 1: (-27.4, 27.4), 2: (-97.4, 27.4)}
        U = np.clip(U, *lim[a]); V = np.clip(V, *lim[b])
        if name[0] == "y":
            V = np.where(np.abs(U) > 27.4, np.maximum(V, -27.4), V)
        if name[0] == "x":
            V = np.minimum(V, -20.6)
        for depth in np.linspace(1.2, T - 1.2, 5):
            p = np.zeros(U.shape + (3,)); p[..., a] = U; p[..., b] = V; p[..., k] = s * (OUT - depth)
            m = m + ndimage.map_coordinates(rho, np.moveaxis((p - g[:3]) / h - 0.5, -1, 0), order=1, mode="constant") / 5
        out[name] = (u, v, m)
    return out


if __name__ == "__main__":
    st = G.load("br.pkl")["state"]; print(st["grid"], st["density"].shape)
    M = maps(st); im = Image.new("L", (1240, 1200), 70); d = ImageDraw.Draw(im)
    spots = {"y+": (10, 30), "y-": (630, 30), "z+": (10, 590), "z-": (630, 590), "x+": (10, 860), "x-": (330, 860)}
    for n, (u, v, m) in M.items():
        t = Image.fromarray((np.clip(m, 0, 1).T[::-1] * 255).astype(np.uint8)).resize((2 * len(u), 2 * len(v)))
        im.paste(t, spots[n]); d.text((spots[n][0], spots[n][1] - 14), n, fill=255)
    im.save("brwalls.png")
