import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from engine import sdf
from engine.graph import ARRAY_CACHE, Evaluator, Graph, GraphError, Many, link, node_catalog

ROOT = Path(__file__).resolve().parents[1]
TEST_STEP = ROOT / "samples" / "test_part.step"


@pytest.fixture(autouse=True)
def fresh_cache():
    ARRAY_CACHE.clear()


def wave_graph(tmp_path, amplitude=0.3, voxel=0.5):
    g = Graph()
    g.add("import", "input.import_step", path=str(TEST_STEP))
    g.add("part", "input.pick_body", bodies=link("import.bodies"))
    g.add("sdf", "implicit.from_cad", cad=link("part.body"), band=1.5)
    g.add("x", "field.coordinate", axis="x")
    g.add("cos", "math.cos", x=link("x.out"))
    g.add("tri", "math.acos", x=link("cos.out"))
    g.add("amp", "input.number", value=amplitude)
    g.add("wave", "math.multiply", a=link("tri.out"), b=link("amp.out"))
    g.add("offset", "implicit.offset", body=link("sdf.out"), distance=link("wave.out"))
    g.add("mesh", "mesh.from_implicit", body=link("offset.out"), voxel=voxel, padding=1.5)
    return g


def count_sdf_calls(monkeypatch):
    calls = []
    real = sdf.mesh_to_sdf

    def spy(*a, **kw):
        calls.append(1)
        return real(*a, **kw)
    monkeypatch.setattr("engine.fields.mesh_to_sdf", spy)
    return calls


def test_runs_and_produces_watertight_mesh(tmp_path):
    out = Evaluator(wave_graph(tmp_path), log=None).run()
    mesh = out["mesh"]["mesh"]
    assert mesh.is_watertight
    assert mesh.volume > 60 * 40 * 15 * 0.8  # offset only grows the part


def test_exported_stl_stays_watertight(tmp_path):
    # STL has no connectivity; readers (and slicers) re-merge vertices by position.
    g = wave_graph(tmp_path, voxel=0.4)
    g.add("export", "output.export", mesh=link("mesh.mesh"), path=str(tmp_path / "out.stl"))
    Evaluator(g, log=None).run()
    assert trimesh.load(tmp_path / "out.stl").is_watertight


def test_parameter_change_reuses_upstream_work(tmp_path, monkeypatch):
    calls = count_sdf_calls(monkeypatch)
    g = wave_graph(tmp_path)
    ev = Evaluator(g, log=None)
    first = ev.run()["mesh"]["mesh"].volume
    assert len(calls) == 1

    g.set("amp", "value", 0.6)
    second = ev.run()["mesh"]["mesh"].volume
    assert "import" not in ev.computed          # STEP file not re-read
    assert set(ev.computed) == {"amp", "wave", "offset", "mesh"}
    assert len(calls) == 1                       # distance field reused from the array cache
    assert second > first

    ev.run()
    assert ev.computed == []                     # nothing changed, nothing recomputed


def test_json_round_trip(tmp_path):
    g = wave_graph(tmp_path)
    path = tmp_path / "recipe.json"
    g.save(path)
    loaded = Graph.load(path)
    assert loaded.to_dict() == json.loads(json.dumps(g.to_dict()))


def test_validation_reports_problems(tmp_path):
    g = wave_graph(tmp_path)
    g.set("offset", "body", link("import.bodies"))   # cad into implicit
    g.set("wave", "a", link("nowhere.out"))
    g.add("bad", "math.nonexistent")
    with pytest.raises(GraphError) as err:
        g.validate()
    msg = str(err.value)
    assert "cannot connect cad" in msg and "nowhere" in msg and "unknown node type" in msg


def test_cycle_detected():
    g = Graph()
    g.add("a", "math.add", a=link("b.out"), b=1)
    g.add("b", "math.add", a=link("a.out"), b=1)
    with pytest.raises(GraphError, match="cycle"):
        g.validate()


def test_lists_map_through_nodes(tmp_path):
    boxes = Many(trimesh.creation.box((4, 4, 4)).apply_translation((10 * i, 0, 0)) for i in range(3))
    g = Graph()
    g.add("sdf", "implicit.from_cad", cad=link("src.bodies"), band=1.0)
    g.add("off", "implicit.offset", body=link("sdf.out"), distance=0.5)
    g.add("mesh", "mesh.from_implicit", body=link("off.out"), voxel=0.25, padding=1.0)
    # Feed a list directly by caching a fake source node.
    g.add("src", "input.import_step", path="unused")
    ev = Evaluator(g, log=None)
    original = ev._call

    def fake_call(node_id, ntype, kwargs):
        if ntype.type_id == "input.import_step":
            return {"bodies": boxes}
        return original(node_id, ntype, kwargs)
    ev._call = fake_call
    try:
        meshes = ev.run()["mesh"]["mesh"]   # 3 items -> runs in worker processes
    finally:
        ev.close()
    assert isinstance(meshes, Many) and len(meshes) == 3
    for i, m in enumerate(meshes):
        assert m.is_watertight
        assert np.allclose(m.centroid[0], 10 * i, atol=0.05)
        assert 5 ** 3 * 0.9 < m.volume < 5 ** 3  # 4 mm box grown 0.5 mm, rounded edges


def test_preview_of_many_bodies_gets_the_detail_of_the_group(monkeypatch):
    # 144 petals at Final once got 512 voxels each (finer than the export) and ran out of memory
    import engine.graph.nodes as nodes
    boxes = Many(trimesh.creation.box((4, 4, 4)).apply_translation((10 * i, 0, 0)) for i in range(20))
    voxels = []
    real = nodes._mesh
    monkeypatch.setattr(nodes, "_mesh", lambda body, bounds, voxel, *a, **kw: voxels.append(voxel) or real(body, bounds, voxel, *a, **kw))
    g = Graph()
    g.add("src", "input.import_step", path="unused")
    g.add("sdf", "implicit.from_cad", cad=link("src.bodies"), band=1.0)
    g.add("view", "mesh.view", body=link("sdf.out"), cells=128, padding=2.0)
    ev = Evaluator(g, workers=1, log=None)
    original = ev._call
    ev._call = lambda node_id, ntype, kwargs: ({"bodies": boxes} if ntype.type_id == "input.import_step"
                                               else original(node_id, ntype, kwargs))
    meshes = ev.run()["view"]["mesh"]
    assert len(meshes) == 20 and all(m.is_watertight for m in meshes)
    assert voxels == [pytest.approx(8.0 / nodes.VIEW_MIN_CELLS)] * 20  # 40 per box, not 128 each

    voxels.clear()  # a single body: `cells` along its own longest side, as before
    g.add("pick", "input.pick_body", bodies=link("src.bodies"))
    g.add("sdf1", "implicit.from_cad", cad=link("pick.body"), band=1.0)
    g.add("view1", "mesh.view", body=link("sdf1.out"), cells=128, padding=2.0)
    ev.run(["view1"])
    assert voxels == [pytest.approx(8.0 / 128)]


def test_catalog_is_complete():
    types = {t["type"] for t in node_catalog()}
    for required in ["input.import_step", "implicit.offset", "implicit.smoothen", "mesh.from_implicit",
                     "output.export", "math.acos"]:
        assert required in types


def shipped_recipes():
    """The recipes git tracks (work in progress beside them is not the repo's to check); every recipe file
    where git is not there."""
    import subprocess
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "recipes"], cwd=ROOT, capture_output=True, timeout=30,
                                check=True).stdout.decode("utf-8").split("\0")
    except (OSError, subprocess.SubprocessError):
        listed = []
    found = [ROOT / name for name in listed if name.endswith(".json") and (ROOT / name).exists()]
    return found or sorted((ROOT / "recipes").glob("*.json"))


def test_skip_duplicates_keeps_a_different_body_with_the_same_box(tmp_path):
    # a cylinder that fills a block's box is not the block again (the box alone decided: the cylinder went,
    # and every later body's number moved); a real double still goes
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopoDS import TopoDS_Compound
    box = lambda: BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 10).Shape()
    cylinder = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 5, 0), gp_Dir(0, 0, 1)), 5, 10).Shape()
    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    for shape in (box(), cylinder, box()):
        builder.Add(compound, shape)
    writer = STEPControl_Writer()
    writer.Transfer(compound, STEPControl_AsIs)
    writer.Write(str(tmp_path / "twins.step"))
    g = Graph()
    g.add("import", "input.import_step", path=str(tmp_path / "twins.step"))
    bodies = Evaluator(g, log=None).run()["import"]["bodies"]
    assert [round(abs(b.volume), -1) for b in bodies] == [1000, 780]      # the block, the (faceted) cylinder
    g.set("import", "skip_duplicates", 0)
    assert len(Evaluator(g, log=None).run()["import"]["bodies"]) == 3
    g.set("import", "path", "")
    with pytest.raises(GraphError, match="choose a STEP file"):
        Evaluator(g, log=None).run()


def _box_graph():
    g = Graph()
    g.add("a", "implicit.box", centre="0, 0, 0", size="20, 20, 20")
    g.add("b", "implicit.box", centre="60, 0, 0", size="20, 20, 20")
    return g


@pytest.mark.parametrize("node, kind, inputs, message", [
    ("n", "field.noise", {"octaves": 0}, "Octaves must be between 1 and 12"),
    ("n", "field.noise", {"roughness": -1.0}, "Roughness must be between 0 and 1"),
    ("n", "field.noise", {"seed": -5}, "Seed must be 0 or more"),
    ("c", "math.clamp", {"x": 0.5, "low": 2.0, "high": 1.0}, "Low (2) is above High (1)"),
    ("s", "implicit.shell", {"body": link("a.out"), "thickness": 0.0}, "Thickness must be greater than 0"),
    ("s", "implicit.smoothen", {"body": link("a.out"), "iterations": -1}, "Iterations must be at least 1"),
    ("i", "implicit.intersect", {"a": link("a.out"), "b": link("b.out")}, "the bodies do not overlap"),
    ("l", "lattice.struts", {"thickness": 0.0}, "Thickness must be greater than 0"),
    ("m", "mesh.from_implicit", {"body": link("a.out"), "voxel": 1.0, "keep": 1.5}, "Keep triangles must be above 0"),
    ("m", "mesh.from_implicit", {"body": link("a.out"), "voxel": 1.0, "tolerance": -1.0}, "must be 0 or more"),
])
def test_settings_that_cannot_work_say_what_is_wrong(node, kind, inputs, message):
    # each of these was a raw Python error, a silent wrong result, or the same text as something else
    g = _box_graph()
    g.add(node, kind, **inputs)
    with pytest.raises(GraphError) as err:
        Evaluator(g, log=None, workers=1).run([node])
    assert message in str(err.value), str(err.value)


def test_typed_values_are_checked_before_a_run():
    g = _box_graph()
    g.add("x", "field.coordinate", axis="w")
    g.add("u", "implicit.union", a=link("a.out"), b=link("b.out"), edge="zzz")
    g.add("ball", "implicit.ball", radius="abc")
    g.add("n", "field.noise", octaves=3.7)
    g.add("scale", "cad.scale", scale=float("nan"))
    g.add("out", "output.export", mesh=link("a.out"), path="part.step")
    said = dict(g.problems())
    assert said["x"] == "Axis: 'w' is not one of x, y, z"
    assert said["u"].startswith("Edge: 'zzz' is not one of sharp")
    assert said["ball"] == "Radius needs a number, not 'abc'"
    assert said["n"] == "Octaves needs a whole number, not 3.7"
    assert "needs a number" in dict((n, m) for n, m in g.problems() if "Scale" in m)["scale"]
    assert any(n == "out" and "must end in .stl" in m for n, m in g.problems())
    # a bypassed node only needs the input it passes on
    g = _box_graph()
    g.add("cut", "implicit.subtract", a=link("a.out"))
    assert [m for n, m in g.problems() if n == "cut"] == ["B is not connected (a required input)"]
    g.nodes["cut"]["bypass"] = True
    assert not [m for n, m in g.problems() if n == "cut"]
    # an empty number input has a field on the card: typing is as good as a wire
    g.add("sum", "math.add", a=1.0)
    assert [m for n, m in g.problems() if n == "sum"] == ["B is empty: type a number or connect a wire"]


def test_face_lists_take_ranges_and_refuse_what_they_cannot_read():
    from engine.facemask import FaceListError, faces_for_body, faces_on, parse_faces
    assert faces_for_body("10-13, 2", 0) == [2, 10, 11, 12, 13] and faces_for_body("1:3-5; 7", 1) == [3, 4, 5, 7]
    assert faces_for_body("1 : 3 - 5", 0) == [] and parse_faces("4, 2:9-10") == [4, 9, 10]
    for text in ("-1", "5.5", "3,,x!", "1:2:3"):
        with pytest.raises(FaceListError):
            parse_faces(text)
    with pytest.raises(FaceListError, match="no face selection named 'wall'"):
        parse_faces("wall, 3")
    body = Evaluator(Graph.from_dict({"version": 1, "nodes": {
        "import": {"type": "input.import_step", "inputs": {"path": str(TEST_STEP)}}}}), log=None).run()["import"]["bodies"][0]
    assert body.metadata["cad_bodies"] == 1 and faces_on("0:3, 4", body) == [3, 4]
    with pytest.raises(FaceListError, match="body 5 does not exist"):
        faces_on("5:10", body)
    # in a list the node was given, the bodies that are there count (they may come from several files)
    import copy
    other = copy.deepcopy(body)
    other.metadata["cad_body"] = 1
    assert faces_on("1:6", body, among=[body, other]) == [] and faces_on("1:6", other, among=[body, other]) == [6]
    with pytest.raises(FaceListError, match="body 2 does not exist"):
        faces_on("2:6", body, among=[body, other])


def test_a_domain_cuts_the_mesh_at_its_own_box_and_exports_name_their_formats(tmp_path):
    g = Graph()
    g.add("import", "input.import_step", path=str(TEST_STEP))
    g.add("ball", "implicit.ball", centre="30, 20, 7", radius=100.0)
    g.add("m", "mesh.from_implicit", body=link("ball.out"), voxel=0.5, domain=link("import.bodies"), padding=0.0)
    out = Evaluator(g, log=None, workers=1).run(["m", "import"])
    mesh, room = out["m"]["mesh"][0], out["import"]["bodies"][0].bounds
    assert np.abs(mesh.bounds - room).max() < 0.05          # (it went 2 voxels on, 1 mm past the box)
    from engine.meshing import export
    with pytest.raises(ValueError, match="cannot write a '.step' mesh file"):
        export(mesh, tmp_path / "part.step")
    with pytest.raises(ValueError, match="without an extension"):
        export(mesh, tmp_path / "part")
    export(mesh, tmp_path / "part.obj")
    assert (tmp_path / "part.obj").stat().st_size > 1000


def test_recipes_are_valid():
    for recipe in shipped_recipes():
        try:
            Graph.load(recipe).validate()
        except GraphError as err:
            raise AssertionError(f"{recipe.name}: {err}") from err


def test_events_report_progress_and_cache(tmp_path):
    events = []
    g = wave_graph(tmp_path)
    ev = Evaluator(g, log=None, on_event=events.append)
    ev.run()
    assert {"type": "node_start", "node": "mesh"} in events
    assert any(e["type"] == "node_done" and e["node"] == "mesh" and not e["cached"] for e in events)
    events.clear()
    ev.run()
    assert all(e["type"] == "node_done" and e["cached"] for e in events)


def test_results_and_list_items_are_passed_on_as_they_come():
    # the server shows each view as soon as its node is done, and a list's items (the lamp's 144 petals)
    # one by one while they are made
    g = Graph()
    g.add("import", "input.import_step", path=str(ROOT / "samples" / "two_blocks.step"))
    g.add("sdf", "implicit.from_cad", cad=link("import.bodies"), band=1.0)
    g.add("mesh", "mesh.from_implicit", body=link("sdf.out"), voxel=1.0)   # a node mapped over the list
    g.add("view", "mesh.view", body=link("sdf.out"), cells=32)               # parallel_map(parts=) inside one node
    for workers in (1, 2):  # one by one in this process, and in worker processes
        ev = Evaluator(g, workers=workers, log=None)
        items, results = [], []
        ev.on_item = lambda node, i, total, outputs: items.append((node, i, total, len(outputs["mesh"].faces)))
        ev.on_result = lambda node, outputs: results.append(node)
        try:
            out = ev.run(["mesh", "view"])
        finally:
            ev.close()
        for node in ("mesh", "view"):
            assert sorted(x[1:] for x in items if x[0] == node) == [(k, 2, len(m.faces)) for k, m in enumerate(out[node]["mesh"])]
        assert sorted(results) == ["import", "mesh", "sdf", "view"]


def test_cancel_stops_run(tmp_path):
    g = wave_graph(tmp_path)
    ev = Evaluator(g, log=None)
    ev.on_event = lambda e: ev.cancel() if e.get("node") == "sdf" else None
    with pytest.raises(GraphError, match="cancelled"):
        ev.run()
    assert "mesh" not in ev.computed


def test_unfinished_node_does_not_block_other_targets(tmp_path):
    g = wave_graph(tmp_path)
    g.add("half_wired", "implicit.offset")          # required 'body' not connected
    assert any(n == "half_wired" for n, _ in g.problems())
    Evaluator(g, log=None).run(["mesh"])            # still runs


def test_warnings_stay_with_the_node_while_it_is_cached():
    g = Graph()
    g.add("import", "input.import_step", path=str(ROOT / "samples" / "two_blocks.step"))
    g.add("sdf", "implicit.from_cad", cad=link("import.bodies"), band=1.0)
    g.add("z", "field.coordinate", axis="z")
    g.add("reach", "math.max", a=link("z.out"), b=3.0)      # at least 3 mm, but how far is not known
    g.add("offset", "implicit.offset", body=link("sdf.out"), distance=link("reach.out"))
    g.add("mesh", "mesh.from_implicit", body=link("offset.out"), voxel=1.0, padding=0.5)
    events = []
    ev = Evaluator(g, workers=1, log=None, on_event=events.append)
    ev.run(["mesh"])
    said = [(e["text"], e["level"]) for e in events if e["type"] == "message"]
    assert len(said) == 1 and said[0][1] == "warning"                 # two bodies, one line
    assert "cut flat" in said[0][0] and said[0][0].endswith("(x2)")
    done = next(e for e in events if e["type"] == "node_done" and e["node"] == "mesh")
    assert done["messages"] == [list(said[0])]
    events.clear()
    ev.run(["mesh"])                                                  # cached: nothing is logged again,
    done = next(e for e in events if e["type"] == "node_done" and e["node"] == "mesh")
    assert done["cached"] and done["messages"] == [list(said[0])]     # but the card keeps the warning
    assert not [e for e in events if e["type"] == "message"]


def test_equal_remap_values_are_an_error_not_nan():
    g = Graph()
    g.add("x", "field.coordinate", axis="x")
    g.add("flat", "math.remap", x=link("x.out"), from_low=1, from_high=1)
    with pytest.raises(GraphError, match="no range to stretch"):
        Evaluator(g, log=None).run(["flat"])


def test_math_on_numbers_gives_a_number_that_sets_number_inputs():
    g = Graph()
    g.add("size", "input.number", value=0.1)
    g.add("spacing", "math.multiply", a=link("size.out"), b=3)       # spacing = 3 x size
    g.add("sum", "math.add", a=link("spacing.out"), b=link("spacing.out"))
    g.add("noise", "field.noise", scale=link("sum.out"))             # a number input
    g.add("count", "cad.pattern", count=link("spacing.out"))         # an int input
    assert g.problems(["noise"]) == []
    assert [m for _, m in g.problems(["count"])] == ["Bodies is not connected (a required input)"]
    out = Evaluator(g, log=None).run(["noise"])
    assert type(out["sum"]["out"]) is float and out["sum"]["out"] == 0.1 * 3 * 2    # float64, not float32
    g.add("x", "field.coordinate", axis="x")
    g.set("spacing", "a", link("x.out"))                            # now it varies with position
    assert [n for n, m in g.problems(["noise"]) if "needs a plain number" in m] == ["noise"]
    g.add("ratio", "math.divide", a=link("size.out"), b=0.0)
    with pytest.raises(GraphError, match="B is 0"):
        Evaluator(g, log=None).run(["ratio"])


def test_keep_going_leaves_out_only_what_needs_a_failed_node():
    g = Graph()
    g.add("x", "field.coordinate", axis="x")
    g.add("flat", "math.remap", x=link("x.out"), from_low=1, from_high=1)   # fails
    g.add("after", "math.multiply", a=link("flat.out"), b=2.0)             # needs it
    g.add("other", "math.multiply", a=link("x.out"), b=2.0)                # does not
    g.add("half_wired", "implicit.offset")                                  # a problem: body not connected
    ev = Evaluator(g, log=None)
    with pytest.raises(GraphError, match="no range to stretch"):
        ev.run(["after", "other"])
    results = ev.run(["after", "other", "half_wired"], keep_going=True)
    assert set(results) == {"x", "other"}
    assert [n for err in ev.failed for n, _ in err.problems] == ["half_wired", "flat"]


def test_node_errors_name_the_node(tmp_path):
    g = wave_graph(tmp_path)
    g.set("mesh", "voxel", 0.0001)                  # absurd grid
    with pytest.raises(GraphError) as err:
        Evaluator(g, log=None).run(["mesh"])
    assert err.value.problems[0][0] == "mesh" and "too large" in err.value.problems[0][1]


def test_smoothen_looks_the_same_at_any_resolution():
    box = trimesh.creation.box((10, 10, 10))
    from engine import fields as F
    from engine.grid import Grid
    from engine.meshing import field_to_mesh
    body = F.smoothen(F.body_from_mesh(box, band=2.0), iterations=3, grid_size=0.5)
    vols = []
    for voxel in (0.2, 0.4):
        grid = Grid.from_bounds(box.bounds, voxel, 1.0)
        vols.append(field_to_mesh(F.Context(grid).eval_full(body), grid).volume)
    assert abs(vols[0] - vols[1]) / vols[0] < 0.01
    assert vols[0] < 1000 * 0.995                   # corners actually got rounded


def test_value_ranges_follow_the_formulas():
    from engine import fields as F
    wave = F.remap(F.acos(F.cos(F.noise(55, 3, 0.45, 3) * 140)), 0, 3.141593, 0, 1)
    height = F.remap(F.noise(20, 2, 0.5, 7), -1, 1, 0.6, 1.4)
    assert wave.range == pytest.approx((0, 1), abs=1e-5)
    assert (wave * (height * 0.63)).range == pytest.approx((0, 0.882), abs=1e-5)
    assert F.smoothstep(F.X, 0, 1).range == (0, 1)          # clamped, whatever goes in
    assert F.X.range is None and (1 / F.noise(5)).range is None  # depends on the part / divides by 0


def test_remap_auto_uses_the_input_range():
    g = Graph()
    g.add("noise", "field.noise", scale=10)
    g.add("auto", "math.remap", x=link("noise.out"), auto="yes", to_low=2, to_high=4)
    g.add("manual", "math.remap", x=link("noise.out"), from_low=-1, from_high=1, to_low=2, to_high=4)
    g.add("x", "field.coordinate", axis="x")
    events = []
    out = Evaluator(g, log=None, on_event=events.append).run(["auto", "manual"])
    assert out["auto"]["out"].range == out["manual"]["out"].range == (2, 4)
    done = {e["node"]: e for e in events if e["type"] == "node_done"}
    assert done["noise"]["range"] == [-1, 1] and done["auto"]["range"] == [2, 4]   # shown on the cards
    g.add("bad", "math.remap", x=link("x.out"), auto="yes")
    with pytest.raises(GraphError, match="cannot tell"):
        Evaluator(g, log=None).run(["bad"])


def _wave_group():
    # $in.x * amp (a Number node: the group's setting) -> output "out"
    return {"nodes": {"amp": {"type": "input.number", "inputs": {"value": 0.5}},
                      "m": {"type": "math.multiply", "inputs": {"a": {"link": "$in.x"}, "b": {"link": "amp.out"}}}},
            "inputs": [{"name": "x", "type": "scalar"}],
            "outputs": [{"name": "out", "type": "scalar", "link": "m.out"}]}


def _value(result):
    from engine.fields import Field, sample
    return sample(result, (0.0, 0.0, 0.0)) if isinstance(result, Field) else float(result)


def test_groups_expand_into_their_nodes():
    recipe = {"version": 1, "groups": {"wave": _wave_group()}, "nodes": {
        "n": {"type": "input.number", "inputs": {"value": 3.0}},
        "g": {"type": "group:wave", "inputs": {"x": {"link": "n.out"}, "amp": 2.0}},   # setting overridden
        "g2": {"type": "group:wave", "inputs": {"x": {"link": "n.out"}}},               # setting at its default
        "sum": {"type": "math.add", "inputs": {"a": {"link": "g.out"}, "b": {"link": "g2.out"}}}}}
    g = Graph.from_dict(recipe)
    assert "g" not in g.nodes and "g__m" in g.nodes and "g2__amp" in g.nodes
    assert g.nodes["sum"]["inputs"]["a"] == {"link": "g__m.out"}
    assert g.owners["g__m"] == "g" and g.aliases["g.out"] == "g__m.out" and g.groups["g"] == [("out", "scalar")]
    results = Evaluator(g, log=None).run(["sum"])
    assert _value(results["sum"]["out"]) == pytest.approx(3 * 2 + 3 * 0.5)


def test_bypassed_nodes_pass_their_input_on():
    recipe = {"version": 1, "nodes": {
        "n": {"type": "input.number", "inputs": {"value": 3.0}},
        "double": {"type": "math.multiply", "inputs": {"a": {"link": "n.out"}, "b": 2.0}, "bypass": True},
        "triple": {"type": "math.multiply", "inputs": {"a": {"link": "double.out"}, "b": 3.0}, "bypass": True},
        "use": {"type": "math.add", "inputs": {"a": {"link": "triple.out"}, "b": 1.0}},
        "plain": {"type": "input.number", "inputs": {"value": 1.0}, "bypass": True}}}   # nothing to pass on: runs
    g = Graph.from_dict(recipe)
    assert g.nodes["use"]["inputs"]["a"] == {"link": "n.out"}               # a chain of bypassed nodes is skipped
    assert g.bypassed == {"double.out": "n.out", "triple.out": "n.out"}
    assert _value(Evaluator(g, log=None).run(["use", "plain"])["use"]["out"]) == pytest.approx(4.0)
    recipe["nodes"]["triple"]["bypass"] = False
    assert _value(Evaluator(Graph.from_dict(recipe), log=None).run(["use"])["use"]["out"]) == pytest.approx(10.0)


def test_a_bypassed_node_inside_a_group_is_skipped_too():
    group = _wave_group()
    group["nodes"]["m"]["bypass"] = True
    recipe = {"version": 1, "groups": {"wave": group}, "nodes": {
        "n": {"type": "input.number", "inputs": {"value": 3.0}},
        "g": {"type": "group:wave", "inputs": {"x": {"link": "n.out"}}},
        "use": {"type": "math.add", "inputs": {"a": {"link": "g.out"}, "b": 0.0}}}}
    g = Graph.from_dict(recipe)
    assert g.nodes["use"]["inputs"]["a"] == {"link": "n.out"} and g.aliases["g.out"] == "n.out"


def test_groups_nest_and_unknown_groups_are_reported():
    outer = {"nodes": {"inner": {"type": "group:wave", "inputs": {"x": {"link": "$in.x"}, "amp": 4.0}}},
             "inputs": [{"name": "x", "type": "scalar"}],
             "outputs": [{"name": "out", "type": "scalar", "link": "inner.out"}]}
    recipe = {"version": 1, "groups": {"wave": _wave_group(), "outer": outer}, "nodes": {
        "n": {"type": "input.number", "inputs": {"value": 1.5}},
        "o": {"type": "group:outer", "inputs": {"x": {"link": "n.out"}}},
        "use": {"type": "math.add", "inputs": {"a": {"link": "o.out"}, "b": 0.0}},
        "bad": {"type": "group:missing"}}}
    g = Graph.from_dict(recipe)
    assert g.nodes["use"]["inputs"]["a"] == {"link": "o__inner__m.out"} and g.owners["o__inner__m"] == "o"
    assert any(n == "bad" and "unknown node type" in m for n, m in g.problems())
    assert _value(Evaluator(g, log=None).run(["use"])["use"]["out"]) == pytest.approx(6.0)


def test_face_selections_are_resolved_by_name():
    recipe = {"version": 1, "selections": {"top": "10, 11", "rim": "3"}, "nodes": {
        "m": {"type": "field.face_mask", "inputs": {"faces": "top, rim 7"}},
        "u": {"type": "field.face_mask", "inputs": {"faces": "nope"}}}}
    g = Graph.from_dict(recipe)
    assert g.nodes["m"]["inputs"]["faces"] == "10, 11, 3 7"
    assert g.nodes["u"]["inputs"]["faces"] == "nope"           # the node reports unknown names
    assert recipe["nodes"]["m"]["inputs"]["faces"] == "top, rim 7"   # the recipe itself is untouched


@pytest.mark.parametrize("settings", [dict(keep=0.4), dict(tolerance=0.01),
                                      dict(method="dual contouring", keep=0.5)])
def test_two_stage_meshing_gives_the_same_meshes(settings, monkeypatch):
    # GPU workers hand decimation, reduction and dual contouring to CPU workers (engine/stages.py); forced on
    # here on the CPU: the meshes must be the same bit for bit, in the same order
    from engine.graph import core
    monkeypatch.setattr(core, "CPU_WORKERS_MAX", 2)
    boxes =Many(trimesh.creation.box((4, 4, 4 + i)).apply_translation((10 * i, 0, 0)) for i in range(3))
    results, events = {}, {}
    for split in (False, True):
        g = Graph()
        g.add("src", "input.import_step", path="unused")
        g.add("sdf", "implicit.from_cad", cad=link("src.bodies"), band=1.0)
        g.add("noise", "field.noise", scale=3, octaves=1, seed=3)
        g.add("wave", "math.multiply", a=link("noise.out"), b=0.3)
        g.add("offset", "implicit.offset", body=link("sdf.out"), distance=link("wave.out"))
        g.add("mesh", "mesh.from_implicit", body=link("offset.out"), voxel=0.1, padding=1.0, **settings)
        events[split] = []
        ev = Evaluator(g, workers=2, log=None, on_event=events[split].append)
        ev.split = split
        original = ev._call
        ev._call = lambda node_id, ntype, kwargs: ({"bodies": boxes} if ntype.type_id == "input.import_step"
                                                   else original(node_id, ntype, kwargs))
        try:
            results[split] = ev.run()["mesh"]["mesh"]
            assert (ev._pool.cpu_started() > 0) == split
        finally:
            ev.close()
    assert len(results[True]) == 3
    for a, b in zip(results[False], results[True]):
        assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)
    progress = [e["done"] for e in events[True] if e["type"] == "progress" and e["node"] == "mesh"]
    assert progress == [1, 2, 3]
