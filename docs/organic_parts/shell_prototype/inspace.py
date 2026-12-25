"""inspace.py state.pkl NAME [optimized]: how far a body reaches outside the design space; with "optimized", the mass of the optimizer's own shape"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
import numpy as np
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    import cloudpickle, trimesh
    from engine.sdf import MeshQuery
    r = trimesh.load(sys.argv[2] + ".stl"); d = {k: cloudpickle.loads(x) for k, x in cloudpickle.load(open(sys.argv[1], "rb")).items()}
    from engine import fields as F
    from engine.grid import Grid
    from scipy.ndimage import map_coordinates
    lo = np.array([-74.0, -32.0, -102.0]); g = Grid.block(lo, 0.5, (0, 0, 0), (297, 129, 269)); D = np.asarray(F.Context(g).eval_full(d["body"]))
    s = map_coordinates(D, ((r.vertices - lo) / 0.5).T, order=1); print(sys.argv[2], f"farthest outside the design space {s.max():.2f} mm, {np.mean(s > 0.1) * 100:.2f}% of its surface points over 0.1 mm", r.vertices[s.argmax()].round(1))
    if "optimized" in sys.argv:
        from engine.graph import nodes_fea as NF
        kw = {k: d[k] for k in ("smoothing", "avoid_body", "min_thickness", "check", "skin", "trim", "even", "walls", "mirror", "fillet", "edge", "edge_shape") if k in d}
        got = NF._result(d["key"], d["state"], d["body"], d["keep_body"], **kw)
        for x in got: 
            r = getattr(x, "report", None)
            if r: print("optimized mass", r["mass"], "SF", d["check"][1].strength / r["max_away"] if hasattr(d["check"][1], "strength") else "")
        g = Grid.block(lo, 0.5, (0, 0, 0), (297, 129, 269)); print("optimized volume", (np.asarray(F.Context(g).eval_full(got[0])) < 0).sum() * 0.125 / 1000, "cm3")
