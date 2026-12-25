"""stl.py NAME OUT.stl: the body as a file, read back and checked"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
import numpy as np, trimesh
sys.path.insert(0, str(ROOT))
from engine.grid import Grid
from engine import meshing as M
z = np.load(sys.argv[1] + ".npz"); vx = float(z["voxel"]); f = z["body"].astype(np.float32); f[f == 0] = 1e-5
m = M.field_to_mesh(f, Grid.block(z["lo"], vx, (0, 0, 0), f.shape))
v, t = M.reduce(np.asarray(m.vertices), np.asarray(m.faces), 0.01)[:2]
M.snap_float32(trimesh.Trimesh(v, t, process=False)).export(sys.argv[2])
r = trimesh.load(sys.argv[2]); print("STL", sys.argv[1], len(r.faces), "triangles, watertight", r.is_watertight, "bodies", r.body_count, "volume", round(r.volume / 1000, 1))
