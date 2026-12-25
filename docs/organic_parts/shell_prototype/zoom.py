"""zoom.py NAME x y z half az el [...]: close-ups side by side -> NAME_zoom.png"""
import sys, numpy as np, view
from PIL import Image
z = np.load(sys.argv[1] + ".npz"); v, t, n = view.surface(z["body"], z["lo"], float(z["voxel"]))
a = np.array(sys.argv[2:], float).reshape(-1, 6); o = Image.new("RGB", (700 * len(a), 650))
for i, (x, y, w, h, az, el) in enumerate(a):
    c = np.array([x, y, w]); view.picture(v, t, n, sys.argv[1] + "_z.png", az=az, el=el, size=(700, 650), focus=(*(c - h), *(c + h)), colour=(0.45, 0.78, 0.73), fov=26); o.paste(Image.open(sys.argv[1] + "_z.png"), (700 * i, 0))
o.save(sys.argv[1] + "_zoom.png")
