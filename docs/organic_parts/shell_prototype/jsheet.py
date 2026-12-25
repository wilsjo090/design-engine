"""jsheet.py out.png net columns NAME=label ...: every joint of three or more members seen straight on from outside, a row per body.
The joints and the views come from the network alone, the same for every body."""
import sys, numpy as np, view, polish as Q, net as N
from PIL import Image, ImageDraw, ImageFont
out, net, cols = sys.argv[1], sys.argv[2], int(sys.argv[3]); raw, eyes = N.read(net); W = N.tee(); nodes, members = N.graph(raw, eyes, W, say=lambda *a: None)
deg = [sum(i in (m["a"], m["b"]) for m in members) for i in range(len(nodes))]; pick = [i for i in np.argsort([-d for d in deg], kind="stable") if nodes[i]["eye"] is None and deg[i] >= 3][:cols]
size, half = 430, 15.0; font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 26); rows = [a.split("=", 1) for a in sys.argv[4:]]
G = 14; o = Image.new("RGB", ((size + G) * len(pick), (size + 44) * len(rows)), (10, 10, 12)); d = ImageDraw.Draw(o)
for r, (name, label) in enumerate(rows):
    z = np.load(name + ".npz"); v, t, n = view.surface(z["body"], z["lo"], float(z["voxel"])); mid = v[t].mean(1); d.text((14, (size + 44) * r + 5), label, font=font, fill=(235, 238, 240))
    for c, i in enumerate(pick):
        p = nodes[i]["p"]; u = np.zeros(3)
        for w in nodes[i]["walls"]: u[W[w].k] += W[w].s
        u /= np.linalg.norm(u); az = np.degrees(np.arctan2(u[1], u[0])) + 14; el = np.clip(np.degrees(np.arcsin(u[2])) + 8, -60, 60)
        keep = (np.abs(mid - p).max(1) < 1.7 * half) & ((mid - p) @ u > -16)      # (nothing of the far walls behind it)
        view.picture(v, t[keep], n, out + "_t.png", az=az, el=el, size=(size, size), focus=(*(p - half), *(p + half)), colour=(0.45, 0.78, 0.73), fov=26); o.paste(Image.open(out + "_t.png"), ((size + G) * c, (size + 44) * r + 44))
o.save(out); print("joints", [(i, deg[i], nodes[i]["p"].round(0).tolist()) for i in pick])
