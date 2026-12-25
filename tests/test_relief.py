"""Relief Pattern (engine/designs.py, engine/relief.py), Two-sided Grille (engine/grille.py) and Surface Pattern's
domed and pointed studs."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from engine import designs as D
from engine import fields as F
from engine import generated as G2
from engine import grille as G
from engine import holes as H
from engine import offset_faces as OF
from engine import pattern2d as P2
from engine import relief as R
from engine.design_tools import _rolls
from engine.graph import Evaluator, Graph, GraphError, link
from engine.graph.core import REGISTRY
from engine.grid import Grid
from engine.meshing import field_to_mesh
from test_holes import _box, _cut, _cylinder, face_where, genus, mesh_of, top_face

ROOT = Path(__file__).resolve().parent.parent
VENT_CASE = ROOT / "samples" / "vent_case.step"


@pytest.fixture(scope="module")
def plate():
    return mesh_of(_box(0, 0, 0, 60, 40, 4))


@pytest.fixture(scope="module")
def tube():
    return mesh_of(_cut(_cylinder(0, 0, 0, 15, 30), _cylinder(0, 0, -1, 12, 32)))


def outer_face(mesh, radius):
    return face_where(mesh, lambda c, n: np.abs(np.hypot(c[:, 0], c[:, 1]) - radius) < 0.2)


def laid(mesh, face, design, spacing=10.0, **settings):
    """(chart, patch, strand in mm) of a design on a face."""
    kind = D.DESIGNS[design]
    chart = R.Chart(mesh, [face], kind, spacing, **settings)
    return chart, OF.Patch(mesh, mesh.face_attributes["cad_face"], [face]), kind.strand * spacing


def values(field, points):
    """A field read exactly at points."""
    return H.read_at(field, np.asarray(points, dtype=np.float64), None)


# --- the designs -----------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(D.DESIGNS))
def test_designs_repeat_and_stay_between_0_and_1(name):
    def drawn(seed, wrap=(0.0, 0.0)):
        q = D.Params(design.strand, 0.03, seed, wrap)
        if design.prepare is not None:
            q.tile, q.start, q.size = design.prepare(q, (-10.0, -10.0), (16.0, 10.0))
        return q
    design = D.DESIGNS[name]
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-3, 3, (2, 60_000)) * (3 if design.random else 1)
    p = drawn(5)
    h = design.height(x, y, p, np)
    assert h.min() >= 0 and h.max() <= 1 + 1e-9
    assert h.max() > 0.85 and h.min() < 0.35                    # uses the height it is given
    if not design.random:
        w, t = design.cell
        assert np.allclose(design.height(x + 3 * w, y - 2 * t, p, np), h, atol=1e-9)
    else:
        assert np.array_equal(design.height(x, y, drawn(5), np), h)
        assert np.abs(design.height(x, y, drawn(6), np) - h).mean() > 0.04       # another Seed, another pattern
        if design.closes:                                        # closes around faces 6 Spacings or so round, both ways
            w, t = (c * round(6 / c) for c in design.cell)
            closed = drawn(5, (w, t))
            again = design.height(x, y, closed, np)
            assert np.allclose(design.height(x + w, y, closed, np), again, atol=1e-9)
            assert np.allclose(design.height(x, y - t, closed, np), again, atol=1e-9)


@pytest.mark.parametrize("name", [n for n, d in D.DESIGNS.items() if d.random])
def test_random_designs_have_no_breaks(name):
    # their cells, tiles and layers meet: no point where the height jumps (Softness slopes every step)
    design = D.DESIGNS[name]
    p = D.Params(design.strand, 0.1, 3)
    if design.prepare is not None:
        p.tile, p.start, p.size = design.prepare(p, (-8.0, -8.0), (8.0, 8.0))
    rng = np.random.default_rng(4)
    x, y = rng.uniform(-7, 7, (2, 400_000))
    e = 1e-6
    jump = np.abs(design.height(x + e, y + 0.7 * e, p, np) - design.height(x, y, p, np))
    assert (jump > 2e-3).sum() <= (4 if name in ("leaf veins", "arcs", "tangle") else 0)      # (round cords' upright sides)


def test_cells_edges_are_exact():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-5, 5, (2, 4000))
    p = D.Params(seed=3)
    for jitter in (0.0, 0.45):
        points = G2._points(x, y, p, np, jitter=jitter)
        near = G2._nearest(points, np)
        d = G2._least(G2._edges(points, near, np), np)
        # against every point of the lattice around
        j, i = (g.ravel() for g in np.meshgrid(np.arange(-11.0, 12), np.arange(-11.0, 12)))
        half = 0.5 * (j % 2)
        a, b, _ = _rolls(2 * (i + half), j, 3, np)
        at = np.column_stack([i + half + jitter * (2 * a - 1), j * G2.ROW + jitter * (2 * b - 1)])
        far = np.linalg.norm(np.column_stack([x, y])[:, None] - at[None], axis=2)
        mine = far.argmin(axis=1)
        assert np.allclose(np.hypot(near[0], near[1]), far.min(axis=1))
        side = at[None] - at[mine][:, None]
        long = np.linalg.norm(side, axis=2)
        long[np.arange(len(x)), mine] = 1.0
        edge = (((at[None] + at[mine][:, None]) / 2 - np.column_stack([x, y])[:, None]) * side).sum(axis=2) / long
        edge[np.arange(len(x)), mine] = np.inf
        assert np.allclose(d, edge.min(axis=1))


def test_penrose_tiles_fill_the_plane_once():
    def covers(x, y, seed, low, high):
        table, start, _ = G2._lay_penrose(D.Params(seed=seed), low, high)
        i, j = (np.floor((v - s) * 2).astype(int) for v, s in zip((x, y), start))
        r = table[i, j].reshape(len(x), -1, 5).astype(np.float64)
        turn = 2 * math.pi / 5 * r[..., 2:4]
        dx, dy = x[:, None] - r[..., 0], y[:, None] - r[..., 1]
        area = np.abs(np.sin(turn[..., 1] - turn[..., 0]))
        d = np.minimum(area / 2 - np.abs(dx * np.sin(turn[..., 1]) - dy * np.cos(turn[..., 1])),
                       area / 2 - np.abs(dx * np.sin(turn[..., 0]) - dy * np.cos(turn[..., 0])))
        return d, r[..., 4]
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-14, 14, (2, 60_000))
    window = [covers(x[:3000] / 2, y[:3000] / 2, seed, (-7, -7), (7, 7))[0].max(axis=1) for seed in range(12)]
    assert min(np.abs(a - b).mean() for k, a in enumerate(window) for b in window[:k]) > 0.05      # every Seed another part
    for seed in (0, 5):
        d, wide = covers(x, y, seed, (-14, -14), (14, 14))
        assert (d.max(axis=1) > -1e-5).all()                     # no point without a tile
        assert ((d > 1e-5).sum(axis=1) <= 1).all()               # and none under two
        share = wide[np.arange(len(x)), d.argmax(axis=1)].mean()
        golden = (1 + math.sqrt(5)) / 2                          # as many wide ones as narrow ones, times the golden ratio
        both = [golden * math.sin(math.radians(72)), math.sin(math.radians(36))]
        assert share == pytest.approx(both[0] / sum(both), abs=0.02)
        # a tiling of its own, whatever part of it is laid
        assert np.allclose(covers(x, y, seed, (-31, -20), (17, 40))[0].max(axis=1), d.max(axis=1), atol=1e-4)


@pytest.mark.parametrize("name", [n for n, d in D.DESIGNS.items() if d.gaps is not None])
def test_gaps_lie_where_the_design_has_nothing(name):
    design, step = D.DESIGNS[name], 7.0
    strand = min(design.strand, 0.8)                             # (a twill's own strands leave hardly any gap)
    shape, places, cell = design.gaps(strand, step)
    n = 400
    x, y = (g.ravel() for g in np.meshgrid((np.arange(n) + 0.5) / n * design.cell[0],
                                            (np.arange(n) + 0.5) / n * design.cell[1], indexing="ij"))
    h = design.height(x, y, D.Params(strand, 0.0), np)
    inside = np.zeros(len(x), dtype=bool)
    for px, py, turn in places:
        u, v = x - px, y - py
        u, v = u - cell[0] * np.round(u / cell[0]), v - cell[1] * np.round(v / cell[1])
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        inside |= shape.sdf((u * c + v * s) * step, (v * c - u * s) * step) < 0
    assert h[inside].max() < 1e-12                              # no strand hangs into a gap
    assert (h[~inside] == 0).mean() < 0.02 or name == "hemp leaf"   # and the gaps are all there is
    share = shape.area() * len(places) / (cell[0] * cell[1] * step * step)
    assert inside.mean() == pytest.approx(share, rel=0.03)       # the share the card gives


@pytest.mark.parametrize("shape", [D.DESIGNS["trefoil weave"].gaps(0.24, 10.0)[0], D.DESIGNS["hemp leaf"].gaps(0.1, 16.0)[0]],
                         ids=["trefoil", "hemp"])
def test_gap_shapes_are_distances(shape):
    axis = np.linspace(-1.5 * shape.circumradius(), 1.5 * shape.circumradius(), 401)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    d = shape.sdf(x, y)
    gx, gy = np.gradient(d, axis[1] - axis[0])
    steep = np.hypot(gx, gy)[2:-2, 2:-2]
    assert steep.max() < 1.02 and np.median(steep) == pytest.approx(1, abs=0.01)
    assert -d.min() == pytest.approx(shape.size / 2, abs=0.03)   # Size: the largest pin that fits


# --- on faces --------------------------------------------------------------------------------------
def test_a_chart_reads_the_right_way_round_on_every_side():
    box = mesh_of(_box(0, 0, 0, 30, 24, 18))
    ids = box.face_attributes["cad_face"]
    V, Fc = np.asarray(box.vertices), np.asarray(box.faces)
    for face in range(6):
        chart = R.Chart(box, [face], D.DESIGNS["fish scales"], 5.0)
        for t in np.flatnonzero(ids == face):
            xy = chart.xy[chart.row[t]]
            e, f = V[Fc[t]][1:] - V[Fc[t]][0], xy[1:] - xy[0]
            assert abs(np.linalg.det(f)) * 25 == pytest.approx(np.linalg.norm(np.cross(*e)), rel=1e-6)
            assert np.linalg.det(f) > 0                          # x to the right, y up, seen from outside


@pytest.mark.parametrize("level", R.LEVELS)
def test_a_relief_keeps_its_height_and_a_plain_frame(plate, level):
    top = top_face(plate)
    chart, patch, strand = laid(plate, top, "trefoil weave")
    body = R.moved(F.body_from_mesh(plate, 3.0), plate, chart, patch, "trefoil weave", 1.5, level, 3.0, strand=strand,
                   spacing=10.0, softness=0.3)
    grid = Grid.from_bounds(np.array(plate.bounds) + [[0, 0, -0.5], [0, 0, 2]], 0.25, 1.0)
    f = F.Context(grid).eval_full(body)
    z = grid.axes()[2]
    x, y = grid.axes()[0], grid.axes()[1]
    height = np.where((f < 0).any(axis=2), z[f.shape[2] - 1 - np.argmax(f[:, :, ::-1] < 0, axis=2)], np.nan)
    inner = np.ix_((x > 3.5) & (x < 56.5), (y > 3.5) & (y < 36.5))
    low, high = (4.0, 5.5) if level == "raised" else (2.5, 4.0)
    assert np.nanmin(height[inner]) == pytest.approx(low, abs=0.26)
    assert np.nanmax(height[inner]) == pytest.approx(high, abs=0.26)
    frame = height[np.ix_((x > 0.3) & (x < 2.7), (y > 0.3) & (y < 39.7))]
    assert np.allclose(frame, 4.0, atol=0.26)                    # the frame stays where the face was


def test_the_gaps_line_up_with_the_strands_and_open_the_wall(plate):
    top = top_face(plate)
    chart, patch, strand = laid(plate, top, "trefoil weave", angle=20.0)
    cut = R.gaps_cut(plate, chart, patch, "trefoil weave", strand, 10.0, margin=3.0, over=1.5)
    look = R.relief(plate, chart, patch, "trefoil weave", strand, 10.0, 0.0)
    rng = np.random.default_rng(2)
    on = np.column_stack([rng.uniform(3.2, 56.8, 600), rng.uniform(3.2, 36.8, 600), np.full(600, 4.0)])
    gap, high = values(cut, on), values(look, on)
    assert 0.23 < (gap < 0).mean() < 0.36
    assert high[gap < -0.02].max() == 0 and (high[gap > 0.02] > 0).all()
    under = on * [1, 1, 0] + [0, 0, -0.2]
    assert np.array_equal(values(cut, under) < 0, gap < 0)       # straight through the wall
    outside = np.column_stack([rng.uniform(0, 60, 100), rng.uniform(0, 2.9, 100), np.full(100, 2.0)])
    assert values(cut, outside).min() > 0                        # none in the frame

    whole = R.gaps_whole(plate, [top], "trefoil weave", strand, 10.0, 3.0, angle=20.0)
    assert len(whole) > 20
    assert values(cut, whole.centre).max() < -1.5                # the same gaps, those cut by the frame left out
    part = F.subtract(F.body_from_mesh(plate, 3.0), H.cutter(whole))
    grid = Grid.from_bounds(plate.bounds, 0.4, 1.5)
    mesh = field_to_mesh(F.Context(grid).eval_full(part), grid)
    assert genus(mesh) == len(whole)


@pytest.mark.parametrize("name", ["trefoil weave", "dragon scales", "arcs"])
def test_designs_close_around_a_tube(tube, name):
    chart, patch, strand = laid(tube, outer_face(tube, 15), name)
    look = R.relief(tube, chart, patch, name, strand, 10.0, 0.5, seed=4)
    angle = np.linspace(-0.002, 0.002, 5)[:, None] + np.arange(0, 360, 15)[None, :] * math.pi / 180
    for z in (9.3, 15.1, 21.7):
        at = np.stack([15 * np.cos(angle), 15 * np.sin(angle), np.full(angle.shape, z)], axis=-1)
        h = values(look, at.reshape(-1, 3)).reshape(angle.shape)
        assert np.abs(np.diff(h, axis=0)).max() < 0.25           # no step anywhere, also at the seam
    if name != "arcs":                                           # a whole number of cells: every cell the same
        cells = round(2 * math.pi * 15 / (10 * D.DESIGNS[name].cell[0]))
        a = np.linspace(0, 2 * math.pi, 60)
        ring = lambda t: np.column_stack([15 * np.cos(t), 15 * np.sin(t), np.full(len(t), 14.2)])
        assert np.allclose(values(look, ring(a)), values(look, ring(a + 2 * math.pi / cells)), atol=0.06)


def test_reliefs_gaps_and_grilles_are_the_same_in_blocks(plate):
    top = top_face(plate)
    chart, patch, strand = laid(plate, top, "cane weave", angle=10.0)
    body = R.moved(F.body_from_mesh(plate, 3.0), plate, chart, patch, "cane weave", 1.2, "sunk", 2.0, strand=strand,
                   spacing=10.0)
    cut = R.gaps_cut(plate, chart, patch, "cane weave", strand, 10.0, margin=2.0)
    bowls = G.grille(plate, [top], size=6, spacing=6.6).field
    base = np.asarray(plate.bounds[0]) - 2.0
    whole = Grid.block(base, 0.25, (0, 0, 0), (121, 97, 33))
    part = Grid.block(base, 0.25, (48, 24, 0), (49, 49, 33))
    for field in (body, cut, bowls):
        a, b = F.Context(whole).eval_full(field), F.Context(part).eval_full(field)
        assert np.array_equal(a[48:97, 24:73], b)


def test_generated_designs_on_faces(plate, tube):
    # the same in blocks bit for bit; every face a pattern of its own; closed round a tube
    box = mesh_of(_box(0, 0, 0, 30, 24, 18))
    ids = box.face_attributes["cad_face"]
    chart = R.Chart(box, list(range(6)), D.DESIGNS["basalt"], 5.0)
    patch = OF.Patch(box, ids, list(range(6)))
    whole = Grid.block(np.asarray(box.bounds[0]) - 1.0, 0.25, (0, 0, 0), (129, 105, 81))
    part = Grid.block(np.asarray(box.bounds[0]) - 1.0, 0.25, (48, 24, 24), (49, 49, 49))
    for name in ("cracked earth", "brain coral", "Penrose tiles", "wood grain", "craters"):
        chart = R.Chart(box, list(range(6)), D.DESIGNS[name], 5.0)
        field = R.relief(box, chart, patch, name, 5 * D.DESIGNS[name].strand, 5.0, band=1.0)
        a = F.Context(whole).eval_full(field)
        assert np.array_equal(a[48:97, 24:73, 24:73], F.Context(part).eval_full(field))
        top, bottom = a[8:-8, 8:-8, -5], a[8:-8, 8:-8, 4]
        assert top.std() > 0.05 and np.abs(top - bottom).mean() > 0.05 and np.abs(top - bottom[:, ::-1]).mean() > 0.05
    face = outer_face(tube, 15)
    for name in ("fingerprint", "leaf veins", "hull panels"):
        chart, patch, strand = laid(tube, face, name)
        field = R.relief(tube, chart, patch, name, strand, 10.0, band=1.0)
        tris = np.flatnonzero(chart.row >= 0)                    # the seam: where the chart starts and ends
        u = chart.xy[chart.row[tris], :, 0]
        at = np.asarray(tube.vertices)[np.asarray(tube.faces)[tris]].reshape(-1, 3)[np.argmin(u)]
        a = math.atan2(at[1], at[0])
        z = np.linspace(4, 26, 150)
        left, right = (values(field, np.column_stack([15 * np.full(150, math.cos(t)), 15 * np.full(150, math.sin(t)), z]))
                       for t in (a - 1e-5, a + 1e-5))
        assert (left.std() > 0.05 or name == "hull panels") and np.abs(left - right).max() < 0.06


# --- masks and fades -------------------------------------------------------------------------------
def test_a_fade_closes_the_gaps_with_the_design(plate):
    top = top_face(plate)
    chart, patch, strand = laid(plate, top, "trefoil weave", angle=20.0)
    along = F.smoothstep(F.AXES["x"], 20.0, 40.0)
    sizes = R.GapSizes(plate, chart, patch, "trefoil weave", strand, 10.0, along, least=0.5)
    faded, full = (R.gaps_cut(plate, chart, patch, "trefoil weave", strand, 10.0, margin=3.0, sizes=s) for s in (sizes, None))
    assert faded.key != full.key and 0.3 < sizes.share < 0.7
    rng = np.random.default_rng(5)
    on = np.column_stack([rng.uniform(3.2, 56.8, 900), rng.uniform(3.2, 36.8, 900), np.full(900, 3.0)])
    a, b = values(faded, on), values(full, on)
    assert a[on[:, 0] < 19].min() > 0                            # whole where the fade is 0
    far = on[:, 0] > 46
    assert np.allclose(a[far], b[far], atol=1e-6)                # the same gaps where it is 1
    assert (b[a < 0] < 1e-6).all()                               # between: smaller ones, inside the full ones
    middle = R.gaps_whole(plate, [top], "trefoil weave", strand, 10.0, 3.0, angle=20.0).centre
    size = H.read_at(along, middle, None)
    size = np.where(size * 3.4 < 0.52, 0.0, size)
    deep = -values(faded, middle - [0, 0, 2.0])
    assert np.allclose(deep[size > 0], np.minimum(size[size > 0] * D.DESIGNS["trefoil weave"].gaps(strand / 10, 10)[0].size / 2, 2.0),
                       atol=2e-3)                                # each as large as the fade at its middle says
    nothing = R.gaps_cut(plate, chart, patch, "trefoil weave", strand, 10.0, sizes=R.GapSizes(
        plate, chart, patch, "trefoil weave", strand, 10.0, 0.0))
    assert values(nothing, on).min() > 0


def test_faded_gaps_and_grilles_are_the_same_in_blocks(plate):
    top = top_face(plate)
    chart, patch, strand = laid(plate, top, "cane weave", angle=10.0)
    along = F.smoothstep(F.AXES["x"], 10.0, 40.0)
    cut = R.gaps_cut(plate, chart, patch, "cane weave", strand, 10.0, margin=2.0,
                     sizes=R.GapSizes(plate, chart, patch, "cane weave", strand, 10.0, along))
    bowls = G.grille(plate, [top], size=6, spacing=6.6, size_scale=along).field
    base = np.asarray(plate.bounds[0]) - 2.0
    whole, part = Grid.block(base, 0.25, (0, 0, 0), (121, 97, 33)), Grid.block(base, 0.25, (48, 24, 0), (49, 49, 33))
    for field in (cut, bowls, cut.regrow(1.0)):
        a, b = F.Context(whole).eval_full(field), F.Context(part).eval_full(field)
        assert np.array_equal(a[48:97, 24:73], b)


def test_a_faded_gap_on_a_tubes_seam_is_one_gap(tube):
    face = outer_face(tube, 15)
    chart, patch, strand = laid(tube, face, "trefoil weave", offset=(3.0, 0.0))
    fade = F.smoothstep(F.AXES["z"], 2.0, 28.0)            # the same all round
    cut = R.gaps_cut(tube, chart, patch, "trefoil weave", strand, 10.0,
                     sizes=R.GapSizes(tube, chart, patch, "trefoil weave", strand, 10.0, fade))
    cells = round(2 * math.pi * 15 / 10)
    a = np.linspace(0, 2 * math.pi, 90, endpoint=False)
    ring = lambda t, z: np.column_stack([14 * np.cos(t), 14 * np.sin(t), np.full(len(t), z)])
    for z in (12.0, 17.0, 22.0):
        one = values(cut, ring(a, z))
        assert (one < 0).any()
        assert np.allclose(one, values(cut, ring(a + 2 * math.pi / cells, z)), atol=0.06)
        # and the distances of the unfaded gaps wherever the fade is 1
    same = R.gaps_cut(tube, chart, patch, "trefoil weave", strand, 10.0,
                      sizes=R.GapSizes(tube, chart, patch, "trefoil weave", strand, 10.0, F.smoothstep(F.AXES["z"], -2.0, -1.0)))
    full = R.gaps_cut(tube, chart, patch, "trefoil weave", strand, 10.0)
    assert np.allclose(values(same, ring(a, 15.0)), values(full, ring(a, 15.0)), atol=1e-6)


# --- the grille ------------------------------------------------------------------------------------
def test_a_bowl_is_an_exact_ball():
    rng = np.random.default_rng(3)
    r, z = rng.uniform(0, 8, 5000), rng.uniform(-6, 0, 5000)
    for depth in (3.0, 5.0, 6.0):                                # flatter than a half ball, a half ball, deeper
        value = G.hollow(r - 5.0, z, 5.0, depth, "bowl")
        ball = 5.0 if depth >= 5 else (25 + depth * depth) / (2 * depth)
        middle = ball - depth if depth < 5 else 5.0 - depth
        exact = np.where(z < middle, np.hypot(r, z - middle) - ball, r - ball)
        assert np.allclose(value, exact, atol=1e-12)
        assert G.hollow(np.array([-5.0]), np.array([-depth]), 5.0, depth, "bowl")[0] == pytest.approx(0)
        assert G.hollow(np.array([0.0]), np.array([0.0]), 5.0, depth, "bowl")[0] == pytest.approx(0)


@pytest.mark.parametrize("settings", [dict(shape="round", profile="bowl"), dict(shape="hexagon", profile="tapered"),
                                      dict(shape="square", profile="straight", layout="grid")], ids=lambda s: s["shape"])
def test_a_grille_opens_and_stays_in_one_piece(settings):
    wall = mesh_of(_box(0, 0, 0, 60, 45, 6))
    found = G.grille(wall, [top_face(wall)], size=9, spacing=9.9, margin=2.0, **settings)
    assert found.front > 10 and found.back > 6 and not [t for t, level in found.lines if "loose" in t]
    assert found.wall == pytest.approx(6, abs=1e-3) and 3.0 < found.depth < 6.0
    assert found.wide > 1.0 and 0.05 < found.share < 0.7
    part = F.subtract(F.body_from_mesh(wall, 3.0), found.field)
    grid = Grid.from_bounds(wall.bounds, 0.2, 1.0)
    f = F.Context(grid).eval_full(part)
    mesh = field_to_mesh(f, grid)
    assert len([p for p in mesh.split(only_watertight=False) if abs(p.volume) > 0.01]) == 1
    # the share that is open straight through, over the middle of the grille
    x, y, z = grid.axes()
    middle = (f[np.ix_((x > 20.1) & (x < 39.9), (y > 14) & (y < 31.15), (z > 0) & (z < 6))] > 0).all(axis=2)
    assert middle.mean() == pytest.approx(found.share, abs=0.05)
    assert not (f[np.ix_((x > 0.3) & (x < 1.8), (y > 0.3) & (y < 44.7), (z > 0.3) & (z < 5.7))] > 0).any()   # the edge margin


def test_a_size_scale_fades_the_grille(plate):
    top = top_face(plate)
    along = F.smoothstep(F.AXES["x"], 10.0, 45.0)
    full = G.grille(plate, [top], size=6, spacing=6.6)
    assert G.grille(plate, [top], size=6, spacing=6.6, size_scale=1.0).field.key == full.field.key
    found = G.grille(plate, [top], size=6, spacing=6.6, size_scale=along)
    assert 10 < found.front < full.front and found.share == pytest.approx(full.share, abs=0.01)
    grid = Grid.from_bounds(plate.bounds, 0.25, 0.5)
    f = F.Context(grid).eval_full(F.subtract(F.body_from_mesh(plate, 3.0), found.field))
    x, y, z = grid.axes()
    inside = (z > 0) & (z < 4)
    left, right = (f[np.ix_((x > lo) & (x < hi), (y > 5) & (y < 35), inside)] for lo, hi in ((1, 12), (46, 55)))
    assert (left < 0).all() and (right > 0).all(axis=2).mean() > 0.15     # plain at one end, open at the other
    half = G.grille(plate, [top], size=6, spacing=6.6, size_scale=0.5)
    assert half.depth == pytest.approx(full.depth / 2) and half.share == 0


def test_a_grille_on_a_tube_and_what_it_warns_of(tube, plate):
    found = G.grille(tube, [outer_face(tube, 15)], size=6, spacing=7, margin=1.5)
    assert found.front > 20 and found.wall == pytest.approx(3, abs=0.05) and found.share > 0
    # the hollows behind lie on the inner wall, in line with the axis' distance
    lo, hi = found.field.bounds
    assert lo[2] > 0 and hi[2] < 30
    loose = G.grille(plate, [top_face(plate)], size=9.5, spacing=10, depth=5)          # deeper than the wall
    assert any("loose pieces" in text for text, _ in loose.lines)
    assert G.grille(plate, [top_face(plate)], size=4, spacing=10).share == 0
    with pytest.raises(H.HoleError):
        G.grille(plate, [0], shape="star")
    assert G.grille(plate, [top_face(plate)], size=39, spacing=40).field is None


def test_no_hollow_is_left_without_an_opening(plate):
    # with this margin some hollows at the border have no room for one behind them
    for size, margin in ((9, 2.0), (12, 3.0), (7, 5.0)):
        found = G.grille(plate, [top_face(plate)], size=size, spacing=1.08 * size, margin=margin)
        data = found.field
        assert data is not None
        centres = [H.place(plate, [top_face(plate)], P2.Shape("round", size), margin=margin, cell=G._cell("staggered", 1.08 * size)[0],
                           basis=places, fit=G._cell("staggered", 1.08 * size)[1] + G._cell("staggered", 1.08 * size)[2]).centre
                   for places in G._cell("staggered", 1.08 * size)[1:]]
        gap = np.linalg.norm(centres[0][:, None] - centres[1][None], axis=2)
        near = 1.1 * 1.08 * size / math.sqrt(3)
        assert found.front == int((gap.min(axis=1) < near).sum())
        assert gap.min() == pytest.approx(1.08 * size / math.sqrt(3), abs=1e-6)       # in the middle of three


# --- domed and pointed studs -----------------------------------------------------------------------
def test_domes_and_pyramids(plate):
    top = top_face(plate)
    place = lambda shape: H.place(plate, [top], shape, "grid", 8.0, margin=1.0, surface=True)
    flat, dome = (H.relief(place(P2.Shape("round", 6.0)), 0.5, 2.0, profile) for profile in ("flat", "dome"))
    pyramid = H.relief(place(P2.Shape("square", 6.0)), 0.5, 2.0, "pyramid")
    centre = place(P2.Shape("round", 6.0)).centre[0]
    along = np.linspace(0, 3.5, 36)
    points = centre + along[:, None] * [1.0, 0, 0]
    t = np.clip(along / 3, 0, 1)
    assert np.allclose(values(dome, points), np.sqrt(1 - t * t), atol=1e-2)     # an ellipsoid
    assert np.allclose(values(pyramid, points), 1 - t, atol=1e-3)
    assert len({flat.key, dome.key, pyramid.key}) == 3
    assert H.relief(place(P2.Shape("round", 6.0)), 0.9, 2.0, "dome").key == dome.key     # Softness does nothing there
    # domes may meet at their feet; flat studs that close leave a groove that is hard to print
    near = lambda **k: H.place(plate, [top], P2.Shape("round", 6.0), "grid", 6.2, margin=1.0, surface=True, **k).lines
    assert any(level == "warning" and "gap" in text for text, level in near())
    assert not any(level == "warning" for _, level in near(tapering=True))
    side_by_side = lambda size: H.place(plate, [top], P2.Shape("square", size), "grid", 6.0, margin=1.0, surface=True, tapering=True).lines
    assert not any(level != "info" for _, level in side_by_side(6.0))
    assert any("overlap" in text for text, _ in side_by_side(6.1))


# --- the nodes -------------------------------------------------------------------------------------
def graph(node_type, **inputs):
    g = Graph()
    g.add("import", "input.import_step", path=str(VENT_CASE))
    g.add("part", "implicit.from_cad", cad=link("import.bodies"), band=3.0)
    wires = {"body": link("part.out")} if node_type == "pattern.relief" else {}
    g.add("pattern", node_type, cad=link("import.bodies"), faces="0", **wires, **inputs)
    return g


def run(g):
    out = Evaluator(g, log=None).run()["pattern"]
    return {name: value[0] if isinstance(value, (list, tuple)) else value for name, value in out.items()}


def test_the_relief_node():
    out = run(graph("pattern.relief", spacing=8.0, height=1.0))
    assert "trefoil weave" in out["out"].note and "open" in out["out"].note
    assert out["pattern"].range == (0.0, 1.0) and out["pattern"].surface_band == 2.0
    closed = run(graph("pattern.relief", spacing=8.0, height=1.0, gaps="closed"))
    assert "open" not in closed["out"].note and closed["holes"].key == out["holes"].key
    whole = run(graph("pattern.relief", spacing=8.0, height=1.0, gaps="whole only"))
    assert whole["out"].key != out["out"].key
    twill = run(graph("pattern.relief", design="twill weave", spacing=6.0))
    assert "closed" in twill["out"].note                         # 0.24 mm gaps are not cut
    for bad, words in ((dict(spacing=0.0), "Spacing"), (dict(height=-1.0), "0 or more"), (dict(design="tartan"), "Design|design"),
                       (dict(gaps="open"), "Gaps|gaps")):
        with pytest.raises(GraphError, match=words):
            run(graph("pattern.relief", **bad))
    g = graph("pattern.relief")
    g.set("pattern", "faces", "")
    assert run(g)["out"].key == run(graph("pattern.relief", height=0.0, gaps="closed"))["out"].key     # the part itself


def test_face_masks_work_on_the_new_nodes():
    # as on the other patterns: a Face Mask of another face in Fade / Size scale leaves this one plain
    g = graph("pattern.relief", spacing=8.0, height=1.0)
    g.add("mask", "field.face_mask", cad=link("import.bodies"), faces="0", fade=10.0, band=4.0)
    g.set("pattern", "fade", link("mask.out"))
    out = run(g)
    assert "up to" in out["out"].note
    for gaps in ("whole only", "cut at the edge"):
        g.set("pattern", "gaps", gaps)
        g.set("mask", "faces", "0")
        some = run(g)["holes"]
        g.set("mask", "faces", "3")                              # (the bottom)
        none = run(g)
        grid = Grid.from_bounds(some.extent, 1.0, 0.0)
        assert F.Context(grid).eval_full(some).min() < 0 < F.Context(grid).eval_full(none["holes"]).min()
    g = graph("pattern.grille", size=5.0, spacing=5.6)
    g.add("mask", "field.face_mask", cad=link("import.bodies"), faces="0", fade=10.0, band=4.0)
    everything = run(g)["out"].note
    g.set("pattern", "size_scale", link("mask.out"))
    assert run(g)["out"].note != everything
    g.set("mask", "faces", "3")
    assert run(g)["out"].note == "none placed"


def test_the_node_draws_random_designs(monkeypatch, plate, tube):
    from engine.graph import nodes_pattern as N
    said = []
    monkeypatch.setattr(N, "report_message", lambda text, level="info": said.append(text))
    make = lambda mesh, face, **k: N.relief_pattern(F.body_from_mesh(mesh, 3.0), mesh, str(face), **{
        **dict(design="cracked earth", spacing=10.0, strand=0.0, height=1.0, level="raised", frame=2.0,
               gaps="closed", softness=0.3, seed=0, randomness=0.7), **k})["out"].key
    top = top_face(plate)
    first = make(plate, top)
    assert first == make(plate, top)
    assert len({first, make(plate, top, seed=1), make(plate, top, randomness=0.2)}) == 3
    assert make(plate, top, design="knit") == make(plate, top, design="knit", randomness=0.2)      # (has none)
    for bad in (-0.1, 1.5):
        with pytest.raises(GraphError, match="between 0 and 1"):
            make(plate, top, randomness=bad)
    make(plate, top, design="Penrose tiles")
    assert not any("seam" in text for text in said)
    make(tube, outer_face(tube, 15), design="Penrose tiles")
    assert any("seam" in text for text in said)                  # they never repeat, so they cannot close round it
    said.clear()
    make(tube, outer_face(tube, 15), design="fingerprint")
    assert not any("seam" in text for text in said)
    with pytest.raises(GraphError, match="use more Spacing"):
        make(plate, top, design="Penrose tiles", spacing=0.07)


def test_the_relief_node_warns(monkeypatch, plate):
    from engine.graph import nodes_pattern as N
    said = []
    monkeypatch.setattr(N, "report_message", lambda text, level="info": said.append((level, text)))
    top = top_face(plate)
    bottom = face_where(plate, lambda c, n: n[:, 2] < -0.99)
    make = lambda faces, **k: N.relief_pattern(F.body_from_mesh(plate, 3.0), plate, faces, **{
        **dict(design="trefoil weave", spacing=10.0, strand=0.0, height=1.5, level="raised", frame=2.0,
               gaps="cut at the edge", softness=0.3), **k})
    warned = lambda words: any(words in text for level, text in said if level == "warning")
    make(str(top))
    assert not [t for level, t in said if level == "warning"]
    make(f"{top},{bottom}")
    assert warned("both sides of the same wall")
    make(str(top), level="sunk", height=3.5)
    assert warned("0.5 mm of it is left")
    make(str(top), level="sunk", height=5.0)
    assert warned("go through it")
    make(str(top), strand=9.0)
    assert warned("at most 5.5 mm wide")
    make(str(top), design="basket weave", spacing=7.0)
    assert warned("hardly print")


def test_the_grille_node():
    out = run(graph("pattern.grille", size=5.0, spacing=5.6))["out"]
    assert "hollows in front" in out.note and "open" in out.note
    with pytest.raises(GraphError, match="Edge Margin"):
        run(graph("pattern.grille", margin=-1.0))
    g = graph("pattern.grille")
    g.set("pattern", "faces", "")
    assert run(g)["out"].note == "none placed"


@pytest.mark.parametrize("path", sorted((ROOT / "presets").glob("*.json")), ids=lambda p: p.stem)
def test_presets_fit_the_nodes(path):
    clip = json.loads(path.read_text(encoding="utf-8"))
    ids = {n["id"] for n in clip["nodes"]}
    for n in clip["nodes"]:
        ports = {p.name: p for p in REGISTRY[n["type"]].inputs}
        for name, value in n["inputs"].items():
            assert name in ports, f"{n['type']} has no input {name}"
            if ports[name].choices and not isinstance(value, dict):
                assert value in ports[name].choices, f"{name} = {value}"
        for name, wire in n["links"].items():
            assert name in ports and wire.split(".")[0] in ids


def test_every_design_has_its_picture_and_a_preset():
    pictures = {p.stem for p in (ROOT / "frontend" / "src" / "assets" / "designs").glob("*.png")}
    assert pictures == set(D.DESIGNS)
    used = {n["inputs"].get("design") for p in (ROOT / "presets").glob("*.json")
            for n in json.loads(p.read_text(encoding="utf-8"))["nodes"] if n["type"] == "pattern.relief"}
    assert used == set(D.DESIGNS)
