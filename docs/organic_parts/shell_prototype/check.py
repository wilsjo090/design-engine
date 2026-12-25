"""check.py state.pkl what: Static Analysis of a shell (NAME.npz) or of the optimizer's own shape ("optimized"), same loads."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, time
import numpy as np
sys.path.insert(0, str(ROOT))


def main(state, what):
    import cloudpickle
    from types import SimpleNamespace
    from engine import fields as F
    from engine.graph import nodes_fea as NF
    d = {k: cloudpickle.loads(x) for k, x in cloudpickle.load(open(state, "rb")).items()}
    t = time.time()
    cond, mat, detail = d["check"][:3]
    if what == "optimized":
        kw = {k: d[k] for k in ("smoothing", "avoid_body", "min_thickness", "check", "skin", "trim", "even", "walls", "mirror") if k in d}
        if "walls" in d and d["walls"] <= 0:              # (a part without Walls: its own settings)
            kw.update({k: d[k] for k in ("fillet", "edge", "edge_shape") if k in d})
        else:
            kw.update(fillet=5.0, edge=1.5, edge_shape="chamfer")
        got = NF._result(d["key"], d["state"], d["body"], d["keep_body"], **kw)
        print("optimized:", got[2][0], *got[2][1]); return
    import trimesh, view
    z = np.load(what + ".npz")
    v, f, _ = view.surface(z["body"], z["lo"], float(z["voxel"]))
    body = F.body_from_mesh(trimesh.Trimesh(v, f, process=False), 3.0)
    res, text, warn = NF._check(body, cond, mat, detail)
    r = res.report
    print(f"{what}: {text}", *warn)
    print(f"   mass {r['mass']:.1f} g, peak {r['max_away']:.2f} MPa at", np.round(r["max_away_at"], 1), f"{time.time() - t:.0f} s")
    for c in r["cases"]:
        print(f"   {c['name']:22s} {c['max_away']:.2f} MPa, {c['max_displacement']:.3f} mm")


if __name__ == "__main__":
    main(*sys.argv[1:3])
