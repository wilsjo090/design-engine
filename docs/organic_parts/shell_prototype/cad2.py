"""cad2.py: the hanger's design space with the reference's proportions: hanger2.step (0 = space, 1 = plate) and its
recipe hanger2.json (the sample's loads, held by the outer countersinks)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, json, os
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import numpy as np
import make_hanger_sample as M
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
HERE = os.path.dirname(os.path.abspath(__file__))
M.PLATE, M.SINK_D, M.PLATE_CORNER, M.PLATE_TOP = 8.0, 15.0, 1.0, 0.8
M.SHAFTS = [(21.0, 15.0), (101.5, 26.0), (182.0, 15.0)]
M.WEB_BOTTOM, M.ENDS, M.WEB_CORNER, M.WEB_EDGE = 10.0, (7.0, -2.5), 7.0, 0.8
M.UNDER = M.HEIGHT - M.PLATE; M.TOP = M.UNDER + 1.0
DISH, DEEP = 14.0, 4.0            # the front of every shaft hole: a wide cone
L, D, H = M.LENGTH, M.DEPTH, M.HEIGHT

plate = M._box((0, 0, M.UNDER), (L, D, H))
plate = M._fillet(plate, M.PLATE_CORNER, lambda a, b: abs(a[2] - b[2]) > 1)
plate = M._fillet(plate, M.PLATE_TOP, lambda a, b: min(a[2], b[2]) > H - 1e-6)
holes = []
for x, y in M.SCREWS:
    holes.append(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, M.UNDER - 1), gp_Dir(0, 0, 1)), M.SCREW_D / 2, M.PLATE + 2).Shape())
    deep = (M.SINK_D - M.SCREW_D) / 2
    holes.append(BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(x, y, H - deep), gp_Dir(0, 0, 1)), M.SCREW_D / 2, M.SINK_D / 2 + 0.01, deep + 0.01).Shape())
for hole in holes:
    plate = M._cut(plate, hole)
web = M._prism([(0, 0, 0), (0, M._back(0), 0), (0, M._back(M.TOP), M.TOP), (0, 0, M.TOP)], (L, 0, 0))
lean = (M.ENDS[0] - M.ENDS[1]) / M.UNDER
for sign, x0 in ((1.0, 0.0), (-1.0, L)):
    at = lambda z: x0 + sign * (M.ENDS[0] - lean * z)
    web = M._cut(web, M._prism([(x0 - 30 * sign, -1, -1), (at(-1), -1, -1), (at(M.TOP + 1), -1, M.TOP + 1), (x0 - 30 * sign, -1, M.TOP + 1)], (0, D + 2, 0)))
web = M._fillet(web, M.WEB_CORNER, lambda a, b: abs(a[1] - b[1]) > 1 and max(a[2], b[2]) < 1e-6)
on = lambda p: abs(p[1]) < 1e-6 or abs(p[1] - M._back(p[2])) < 1e-6
web = M._fillet(web, M.WEB_EDGE, lambda a, b: on(a) and on(b) and abs(a[1] - b[1]) < 1e-3 and min(a[2], b[2]) < M.TOP - 1)
outline = M._fillet(M._box((0, 0, -1), (L, D, M.TOP + 0.5)), M.PLATE_CORNER, lambda a, b: abs(a[2] - b[2]) > 1)
web = BRepAlgoAPI_Common(web, outline).Shape()          # (as round at its ends as the plate, seen from above)
for x, z in M.SHAFTS:
    web = M._cut(web, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, -1, z), gp_Dir(0, 1, 0)), M.SHAFT_D / 2, D + 2).Shape())
    web = M._cut(web, BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(x, -0.01, z), gp_Dir(0, 1, 0)), DISH / 2, M.SHAFT_D / 2 + 1.0, DEEP).Shape())
space = BRepAlgoAPI_Fuse(plate, web).Shape()
u = ShapeUpgrade_UnifySameDomain(space, True, True, False); u.Build(); space = u.Shape()
for hole in holes:
    space = M._cut(space, hole)
out = os.path.join(HERE, "hanger2.step")
w = STEPControl_Writer(); w.Transfer(space, STEPControl_AsIs); w.Transfer(plate, STEPControl_AsIs); w.Write(out)
from engine.cad_import import load_step, tessellate
m = tessellate(load_step(out)[0], 0.01, 0.5)
ids, tri = m.face_attributes["cad_face"], m.vertices[m.faces]
shafts = M.faces_round(m, 1, M.SHAFTS, M.SHAFT_D / 2)
start = H - (M.SINK_D - M.SCREW_D) / 2
sinks = []
for x, y in M.SCREWS:
    r, z = np.hypot(tri[:, :, 0] - x, tri[:, :, 1] - y), tri[:, :, 2]
    sinks.append(sorted({int(i) for i in ids[((np.abs(r - (M.SCREW_D / 2 + z - start)) < 0.03) & (z > start - 1e-3)).all(1)]}))
print("bounds", m.bounds.round(2).tolist(), "shafts", shafts, "sinks", sinks)
r = json.load(open(ROOT / "recipes" / "topo_hanger.json", encoding="utf-8"))
r["nodes"]["import"]["inputs"]["path"] = out
old = {"23": 0, "22": 1, "24": 2}
for n in r["nodes"].values():
    f = n["inputs"].get("faces")
    if f in old:
        n["inputs"]["faces"] = ", ".join(map(str, shafts[old[f]]))
r["nodes"]["screws"]["inputs"]["faces"] = ", ".join(str(i) for k in (0, 1, 4, 5) for i in sinks[k])
json.dump(r, open(os.path.join(HERE, "hanger2.json"), "w", encoding="utf-8"), indent=1)
print(r["nodes"]["screws"]["inputs"]["faces"])
