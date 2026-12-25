"""Members as bars, Joints folded (engine/fea/folded.py): the outside of a part of walls as one sheet, and bars drawn
on it."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from engine import fields as F
from engine.cad_import import tessellate
from engine.fea import folded as FO
from engine.fea.model import Condition
from engine.grid import Grid

LONG, SIDE, WALL = 100.0, 40.0, 5.0      # the tube: along x, its middle on the x axis


def _box(lo, hi):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRepPrimAPI_MakeBox(gp_Pnt(*[float(v) for v in lo]), gp_Pnt(*[float(v) for v in hi])).Shape()


def _pin(centre, way, r, long):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    start = np.asarray(centre, float) - 0.5 * long * np.asarray(way, float)
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*start.tolist()), gp_Dir(*[float(v) for v in way])), r, long).Shape()


def _cut(a, *others):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    for b in others:
        a = BRepAlgoAPI_Cut(a, b).Shape()
    return a


def _fuse(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    return BRepAlgoAPI_Fuse(a, b).Shape()


def _mesh(shape):
    return tessellate(shape, 0.01, 0.2)


def _tube():
    """A square tube with an eye through its top wall at each end and one through its front wall."""
    h = SIDE / 2
    return _cut(_box((0, -h, -h), (LONG, h, h)), _box((-1, WALL - h, WALL - h), (LONG + 1, h - WALL, h - WALL)),
                _pin((20, 0, h), (0, 0, 1), 4.0, 12.0), _pin((LONG - 20, 0, h), (0, 0, 1), 4.0, 12.0),
                _pin((50, -h, 0), (0, 1, 0), 4.0, 12.0))


def _closed(o):
    edges = np.sort(o.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    return bool((count == 2).all())


def _volume(o):
    a, b, c = (o.vertices[o.triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def test_the_outside_of_a_tube_is_the_box_round_it():
    o = FO.outside(_mesh(_tube()))
    assert _closed(o)
    assert _volume(o) == pytest.approx(LONG * SIDE * SIDE, rel=1e-6)      # (eyes and ends closed level with the walls)
    assert o.thick == pytest.approx(WALL, abs=0.01)
    assert sorted(round(float(n[0])) for n, *_ in o.ends) == [-1, 1]      # (its two rims are no edges of the sheet)


def test_a_hollow_without_an_opening_has_walls_and_a_solid_body_none():
    hollow = FO.outside(_mesh(_cut(_box((0, 0, 0), (40, 30, 20)), _box((3, 3, 3), (37, 27, 17)))))
    assert _closed(hollow) and _volume(hollow) == pytest.approx(40 * 30 * 20, rel=1e-6)
    assert hollow.thick == pytest.approx(3.0, abs=0.01) and hollow.ends == []
    solid = FO.outside(_mesh(_cut(_box((0, 0, 0), (40, 30, 20)), _pin((20, 15, 10), (0, 0, 1), 5.0, 30.0))))
    assert _closed(solid) and _volume(solid) == pytest.approx(40 * 30 * 20, rel=1e-6)
    assert solid.thick == 0


def test_a_blind_holes_bottom_is_no_body_of_its_own():
    """Its flat bottom with a lid over it is a closed shell of no volume (or a rounding error's)."""
    for turn in np.radians((0.0, 33.0, 90.0, 180.0, 217.0)):
        way = np.array((math.cos(turn), math.sin(turn), 0.0))
        o = FO.outside(_mesh(_cut(_pin((0, 0, 20), (0, 0, 1), 25.0, 40.0), _pin((*(24 * way[:2]), 20), way, 4.0, 22.0))))
        assert _volume(o) == pytest.approx(math.pi * 25 ** 2 * 40, rel=2e-3)
        # (nothing left near the hole's bottom, 13 mm from the axis)
        p = o.vertices[np.unique(o.triangles)] - (0, 0, 20)
        assert np.linalg.norm(p - 13 * way, axis=1).min() > 8


def test_a_boss_on_a_face_is_no_hole_in_it():
    o = FO.outside(_mesh(_fuse(_box((0, 0, 0), (40, 30, 10)), _pin((20, 15, 12), (0, 0, 1), 5.0, 14.0))))
    assert _closed(o)
    assert _volume(o) == pytest.approx(40 * 30 * 10 + math.pi * 25 * 9, rel=2e-3)


def test_a_hole_cut_into_an_edge_is_closed_too():
    """Its mouth lies across two faces: neither has a border loop of its own there."""
    o = FO.outside(_mesh(_cut(_box((0, 0, 0), (40, 30, 20)), _pin((20, 0.0, 20.0), (0, 1, 1), 4.0, 20.0))))
    assert _closed(o)
    assert _volume(o) == pytest.approx(40 * 30 * 20, rel=0.02)


def test_an_implicit_body_and_a_mesh_without_faces_are_refused():
    import trimesh
    with pytest.raises(FO.Unfit, match="CAD body"):
        FO.outside(trimesh.creation.box((1, 1, 1)))


@pytest.fixture(scope="module")
def coarse():
    """Half the resolution: the tests measure shapes, not finish."""
    patch = pytest.MonkeyPatch()
    patch.setattr(FO, "SKIN_VOXEL", 1.0)
    patch.setattr(FO, "BODY_VOXEL", 0.6)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def skin(coarse):
    import trimesh
    o = FO.outside(_mesh(_tube()))
    of = np.unique(o.triangles)
    body = F.body_from_mesh(trimesh.Trimesh(o.vertices[of], np.searchsorted(of, o.triangles), process=False), 3.0)
    return FO.Skin(body, (o.vertices[of].min(axis=0), o.vertices[of].max(axis=0)), o.ends, o.thick)


def test_the_skin_lies_on_the_walls_and_goes_round_their_edges(skin):
    h, r = SIDE / 2, FO.ROUND * WALL / FO.WALL
    assert skin.share == 1.0
    on = np.array([(50.0, 0, h), (20.0, 0, h), (30.0, h, 5.0), (70.0, -3.0, -h)])      # (the second: in an eye, closed)
    assert np.abs(skin.depth(on)).max() < 0.03
    assert np.allclose(skin.normal(on), [(0, 0, 1), (0, 0, 1), (0, 1, 0), (0, 0, -1)], atol=0.01)
    edge = skin.onto(np.array([(50.0, h, h)]))[0]
    assert edge[1] == pytest.approx(edge[2], abs=0.02)
    off = np.linalg.norm(edge[1:] - (h, h)) - (math.sqrt(2) - 1) * r      # (an arc of ROUND, or a little more:
    assert -0.05 < off < 0.6 * FO.SKIN_VOXEL * 1.5 * WALL / FO.WALL      # the samples cut the rounding's own corner)
    # an end is no edge: the skin goes straight on past it
    past = np.array([(-3.0, 0, h), (LONG + 3.0, 5.0, h)])
    assert np.abs(skin.depth(past)).max() < 0.08
    assert np.abs(skin.depth(skin.v)).max() < 0.02


def test_a_curve_round_an_edge_is_straight_on_the_unfolded_sheet(skin):
    h, r = SIDE / 2, FO.ROUND * WALL / FO.WALL
    a, b = np.array((30.0, 0.0, h)), np.array((60.0, h, 0.0))
    t = np.linspace(0, 1, 40)[:, None]
    x = skin.line(skin.onto(np.where(t < 0.5, a + 2 * t * (np.array((45.0, h, h)) - a),
                                     np.array((45.0, h, h)) + (2 * t - 1) * (b - np.array((45.0, h, h))))), [0, 39], [])[0]
    flat = 2 * (h - r) + 0.5 * math.pi * r      # (over the top, round the arc and down the side)
    long = np.linalg.norm(np.diff(x, axis=0), axis=1).sum()
    assert long == pytest.approx(math.hypot(30.0, flat), rel=0.01)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
    assert np.abs(x[:, 0] - (30.0 + 30.0 * s / s[-1])).max() < 0.4      # (even along x: no bend in the sheet)


def test_a_joint_beside_an_edge_sits_on_it(skin):
    h = SIDE / 2
    walls = skin.walls(np.array((50.0, h - 6.0, h - 2.5)), FO.FOLD)
    assert sorted(tuple(np.round(n).astype(int).tolist()) for n, _ in walls) == [(0, 0, 1), (0, 1, 0)]
    q = skin.corner(np.array((50.0, h - 6.0, h - 2.5)), FO.FOLD)
    assert abs(q[1] - q[2]) < 0.6 and q[0] == pytest.approx(50.0, abs=0.3)      # (the middle of the edge's arc)
    q = skin.corner(np.array((50.0, 2.0, h - 2.5)), FO.FOLD)
    assert np.allclose(q, (50.0, 2.0, h), atol=0.1)      # (beside none: straight over it)


def test_a_rounding_that_would_eat_a_thin_part_gives_way(coarse):
    """A web 9 mm thick with walls of 5: arcs of 6.25 mm on both its edges do not fit in it."""
    import trimesh
    m = trimesh.creation.box((60, 9, 30))
    s = FO.Skin(F.body_from_mesh(m, 3.0), (np.array((-30, -4.5, -15.0)), np.array((30, 4.5, 15.0))), [], 5.0)
    assert s.share < 1.0
    assert abs(float(s.depth(np.array([(0.0, 0.0, 15.0)]))[0])) < 0.6


def _hole(centre, way, kind="load", r=4.0, wall=WALL):
    """The wall of an eye as a condition's faces (facing its axis)."""
    n = 48
    t = 2 * math.pi * np.arange(n + 1) / n
    way = np.asarray(way, float)
    e = np.array((1.0, 0, 0))
    f = np.cross(way, e)
    rim = [np.asarray(centre, float) + z * way + r * (np.cos(t)[:, None] * e + np.sin(t)[:, None] * f)
           for z in (-wall, 0.0)]
    lo, up = rim
    tri = np.concatenate([np.stack([lo[:-1], up[:-1], lo[1:]], axis=1), np.stack([lo[1:], up[:-1], up[1:]], axis=1)])
    return Condition(kind, tri, kind, amount=100.0, direction="vector", vector=(1.0, 0, 0))


def _net(*lines):
    """Traced members (`bars.trace`'s namespace) along lines of points, `section` mm2 each."""
    a, b, branch, section = [], [], [], []
    for i, (points, mm2) in enumerate(lines):
        p = np.asarray(points, float)
        a.append(p[:-1])
        b.append(p[1:])
        branch += [i] * (len(p) - 1)
        section += [mm2] * (len(p) - 1)
    return SimpleNamespace(a=np.concatenate(a), b=np.concatenate(b), branch=np.array(branch), section=np.array(section, float))


@pytest.fixture(scope="module")
def drawing(coarse):
    """The tube's three eyes, joined over the edge by a member each to a joint on the front wall's upper edge."""
    h = SIDE / 2
    m = h - 0.5 * WALL
    conditions = [_hole((20, 0, h), (0, 0, 1), "fixed"), _hole((80, 0, h), (0, 0, 1)), _hole((50, -h, 0), (0, -1, 0))]
    joint = (50.0, 5 - h, m)
    net = _net([[(20, 0, m), (35, -8, m), joint], 30.0], [[(80, 0, m), (65, -8, m), joint], 30.0],
               [[joint, (50, -m, 8), (50, -m, 0)], 45.0], [[(20, 0, m), (50, 3, m), (80, 0, m)], 20.0])
    return FO.Drawing([_mesh(_tube())], net, conditions, lambda p: np.zeros(len(p), dtype=bool), least=3.0, ring=2.5)


def test_rings_and_joints_are_found_from_the_parts_faces(drawing):
    h = SIDE / 2
    assert drawing.thick == pytest.approx(WALL, abs=0.01) and drawing.inner == 0 and not drawing.rest
    assert len(drawing.rings) == 3 and not len(drawing.sleeves(drawing.widths()[1]))
    assert [e["held"] for e in drawing.rings] == [True, False, False]
    assert np.allclose(drawing.rings[2]["q"], (50, -h, 0), atol=0.05) and np.allclose(drawing.rings[2]["axis"], (0, -1, 0))
    free = [n["q"] for n in drawing.nodes if n["eye"] is None]
    assert len(free) == 1 and abs(-free[0][1] - free[0][2]) < 0.8      # (on the edge, not beside it)
    assert len(drawing.members) == 4
    w, g = drawing.widths()
    deep = FO.DEEP * WALL / FO.WALL
    assert np.allclose(sorted(w), sorted(np.clip(np.array([30, 30, 45, 20]) / deep, 3.0, FO.WIDEST * WALL)), atol=0.05)
    assert np.allclose(drawing.widths(4.0)[0], 4.0)


@pytest.mark.parametrize("chamfer", [False, True])
def test_the_bars_are_one_piece_as_deep_as_the_walls_with_round_eyes(drawing, chamfer):
    from scipy import ndimage
    h, deep = SIDE / 2, FO.DEEP * WALL / FO.WALL
    got = drawing.draw(np.full(4, 5.0), np.full(3, 2.5), chamfer=chamfer)

    def at(points):
        return ndimage.map_coordinates(got.values, ((np.asarray(points, float) - got.start) / got.voxel).T, order=1)
    assert ndimage.label(got.values < 0)[1] == 1
    solid = got.start + got.voxel * np.argwhere(got.values < 0)
    on = (solid[:, 0] > 0) & (solid[:, 0] < LONG)
    assert np.abs(solid[on, 1:]).max() < h + 0.1      # (in the design space's outside)
    assert (np.abs(solid[on, 1:]).max(axis=1) > h - WALL - 0.3).all()      # (and in its walls)
    # the bar on the top wall, across: 5 wide, `deep` deep
    y, z = np.arange(-8, 14, 0.05), np.arange(h - 8, h + 2, 0.05)
    row = at([(50.0, v, h - 0.5 * deep) for v in y])
    assert (row[np.abs(y - 1.5) < 8] < 0).sum() * 0.05 == pytest.approx(5.0, abs=0.5)
    middle = float(y[row < 0].mean())
    column = at([(50.0, middle, v) for v in z])
    assert (column < 0).sum() * 0.05 == pytest.approx(deep, abs=0.25)
    assert z[column < 0].max() == pytest.approx(h, abs=0.1)
    # an eye: its hole and its ring are circles round the hole's axis, as deep as the wall
    t = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    for rho, inside in ((4.0 - 0.4, False), (4.0 + 0.6, True), (6.5 - 0.5, True)):
        ring = at([(20 + rho * math.cos(a), rho * math.sin(a), h - 0.5 * deep) for a in t])
        assert ((ring < 0) == inside).all(), rho
    assert (at([(20 + 7.2 * math.cos(a), 7.2 * math.sin(a), h - 0.5 * deep) for a in t[8:17]]) > 0).all()


def test_a_drawing_is_kept_as_it_was(drawing):
    w, g = drawing.widths()
    values = np.random.default_rng(0).normal(size=(5, 6, 7)).astype(np.float32)
    one = SimpleNamespace(values=values, start=np.array((0.1, 1 / 3, -7.7)), voxel=0.31)
    got = FO.unpacked(FO.packed(drawing, one, w, g))
    assert np.array_equal(got.values, values) and np.array_equal(got.start, one.start) and got.voxel == one.voxel
    assert got.bars == 4 and got.width == (w.min(), w.max()) and got.k == drawing.skin.k
    assert got.ringed.tolist() == [True] * 3 and got.sleeves.shape == (0, 12)


def test_a_sleeve_is_a_tube_with_flat_ends():
    body, room = FO.tubes([[0, 0, 1.0, 0, 0, 9.0, 0, 0, 1.0, 3.0, 1.7, 5.2]])
    assert float(F.sample(room, (0, 0, 5))) < -3.9 and float(F.sample(room, (5.0, 0, 5))) == pytest.approx(-0.2, abs=1e-3)
    read = lambda *p: float(F.sample(body, p))
    assert read(3.85, 0, 5) == pytest.approx(-0.85, abs=1e-3) and read(0, 0, 5) == pytest.approx(3.0, abs=1e-3)
    assert read(0, 6.7, 5) == pytest.approx(2.0, abs=1e-3) and read(3.85, 0, 11) == pytest.approx(2.0, abs=1e-3)


def test_openings_have_arcs_for_corners(drawing):
    strips, rings, _ = drawing.layout(np.full(4, 5.0), np.full(3, 2.5))
    s, middles, openings = FO.outline(drawing.skin, strips, rings)
    k = drawing.skin.k
    assert openings and all(r <= FO.BEND * k + 0.13 and r >= FO.OPEN * FO.OPEN_LEAST * k - 0.25 for _, r in openings)
    # on every opening's border a ball of its radius fits: no point of the solid's border is nearer its middles
    border = drawing.skin.contour(s)
    for points, r in middles:
        d = np.linalg.norm(border[::7, None] - points[None, ::9], axis=2).min(axis=1)
        assert d.min() > r - 0.35


def test_an_eye_takes_nothing_of_the_wall_beside_it(coarse, monkeypatch):
    """An eye 7 mm from the part's edge: its ring goes through its own wall, not on down inside the next one."""
    import trimesh
    skin = FO.Skin(F.body_from_mesh(trimesh.creation.box((40, 40, 40)), 3.0), (np.full(3, -20.0), np.full(3, 20.0)), [], 5.0)
    eye = dict(q=np.array([0, 13.0, 20.0]), axis=np.array([0, 0, 1.0]), r=3.0, ring=3.0, deep=5.0, hole=0, held=False)

    def deepest():
        f, start, voxel, _ = FO.solid(skin, [], [eye], (np.full(3, -20.0), np.full(3, 20.0)))
        return 20.0 - float((start + voxel * np.argwhere(f < 0)).min(axis=0)[2])
    assert 4.0 < deepest() < 7.8      # (what is left under it is the outline's own, folded round the edge)
    monkeypatch.setattr(FO, "EYE_PAST", (8.0, 9.0))
    assert deepest() > 9.2      # (as it was: a ledge under every eye near an edge)


def test_a_sleeves_ends_are_rounded():
    tube = FO._tube((0, 0, 0), (0, 0, 10), (0, 0, 1), 3.0, 2.0, 0.5)
    at = np.array([(4.0, 0, 5.0), (5.5, 0, 5.0), (2.5, 0, 5.0), (4.0, 0, 11.0), (5.0, 0, 10.0), (3.0, 0, 0.0)])
    got = [float(np.asarray(F.Context(Grid.block(p, 1.0, (0, 0, 0), (1, 1, 1))).eval_full(tube)).ravel()[0]) for p in at]
    corner = 0.5 * (math.sqrt(2) - 1)
    assert np.allclose(got, (-1.0, 0.5, 0.5, 1.0, corner, corner), atol=1e-6)


def test_two_rings_close_together_are_one_drum(coarse):
    """A hole through two walls with next to nothing between them: level with its rings; farther apart, a thinner tube."""
    import trimesh
    for deep, drum in ((9.0, True), (20.0, False)):
        b = np.array((-20.0, 0.0, -20.0)), np.array((20.0, deep, 20.0))
        box = _mesh(_cut(_box(*b), _pin((0, 0.5 * deep, 0), (0, 1, 0), 2.0, 2 * deep)))
        conditions = [_hole((0, deep, 0), (0, 1, 0), "fixed", r=2.0, wall=deep)]
        net = _net([[(0, 2.0, 0), (0, 2.0, 15.0)], 16.0], [[(0, deep - 2.0, 0), (0, deep - 2.0, 15.0)], 16.0])
        d = FO.Drawing([box], net, conditions, lambda p: np.zeros(len(p), dtype=bool), thick=4.0, least=3.0, ring=3.0)
        assert len(d.rings) == 2
        (row,) = d.sleeves(np.array([3.0, 3.5]))
        assert row[10] == pytest.approx(0.0 if drum else 3.0 * FO.SLEEVE) and row[11] > 5.5
        assert (FO.tubes([row])[0] is None) == drum
        one = d.draw(d.widths()[0], np.array([3.0, 3.5]))
        assert [e["ring"] for e in one.rings] == ([3.5, 3.5] if drum else [3.0, 3.5])
        at = lambda *p: one.values[tuple(np.rint((np.array(p) - one.start) / one.voxel).astype(int))]
        assert (at(0, 0.5 * deep, -4.0) < -0.5) == drum and at(0, 0.5 * deep, 0) > 0      # (solid to the middle, or not)
        assert at(0, 0.5 * deep, -8.0) > 0.5 and at(0, 0.5 * deep, 14.0) > 0      # (and only the drum)


def test_the_values_are_distances_all_the_way_out():
    """A ball whose values stop 5 mm out: right again beyond it (as far as a fillet reads), untouched inside."""
    a = [np.arange(n) * 0.5 - 20 for n in (80, 71, 76)]
    x = np.sqrt(sum(v ** 2 for v in np.meshgrid(*a, indexing="ij"))) - 6.0
    f = np.minimum(x, 5.0).astype(np.float32)
    FO._far_out(f, 0.5, 3.0)
    assert np.abs(f - x)[x < 2.0].max() < 1e-6
    here = np.zeros(x.shape, dtype=bool)
    here[3:-3, 3:-3, 3:-3] = True
    assert np.abs(f - x)[here].max() < 0.35 and np.abs(f - x)[here].mean() < 0.2      # (cut off at 5: 20)


def test_a_chamfered_rim_is_flat():
    a = np.linspace(-3, 0.5, 200)
    x, y = np.meshgrid(a, a, indexing="ij")
    f = FO._rim(x, y, 1.0, True)
    assert np.allclose(np.diag(f)[np.abs(a + 0.5) < 0.05], math.sqrt(0.5) * (2 * a[np.abs(a + 0.5) < 0.05] + 1.0), atol=1e-6)
    assert np.allclose(f[a < -2.0][:, 190], a[190], atol=1e-6)
    assert (f >= np.maximum(x, y) - 1e-9).all()


def test_sizing_grows_what_is_stressed_and_keeps_the_mass(drawing):
    """A stress that is high on one member: its width grows and the others' shrink, at the mass asked for."""
    hot = 2
    seen = []

    def check(w, g, k):
        seen.append((w.copy(), g.copy()))
        strips, rings, members = drawing.layout(w, g)
        grid = np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), axis=-1)
        points = np.concatenate([m["points"] for m in members])
        start = points.min(axis=0) - 5
        voxel = float((points.max(axis=0) + 5 - start).max() / 39)
        near = np.full(grid.shape[:3], 9.0)
        for m in members:
            d = np.linalg.norm((start + voxel * grid)[:, :, :, None] - m["points"][None, None, None, ::4], axis=-1).min(axis=-1)
            near = np.minimum(near, d - 2.0)
        drawn = SimpleNamespace(values=near, start=start, voxel=voxel, members=members, rings=rings)

        def stress(x):
            d = [np.linalg.norm(x[:, None] - m["points"][None, ::4], axis=2).min(axis=1) for m in members]
            return np.where(np.argmin(d, axis=0) == hot, 100.0, 40.0)
        volume = float((w * drawing.length).sum()) * 0.85 * FO.DEEP * drawing.skin.k + float(
            (math.pi * ((4.0 + g) ** 2 - 16.0)).sum()) * FO.WALL * drawing.skin.k
        return volume / 1000 * 2.7, 1.0 + 0.1 * k, 1.0, stress, drawn
    grams = check(*drawing.widths(), 0)[0]
    seen.clear()
    kept = []
    state = FO.sized(drawing, check, grams, 2.7, 3, save=lambda s: kept.append({k: np.array(v) for k, v in s.items()}))
    assert len(seen) == 3 and len(state["w"]) == 3 and int(state["best"]) == 2      # (the safest near the mass)
    assert state["w"][2][hot] > 1.2 * state["w"][0][hot]
    assert np.allclose(state["history"][:, 0], grams, rtol=0.02)
    # stopped after a round and gone on from its state: the same
    again = FO.sized(drawing, check, grams, 2.7, 3, saved=kept[0])
    assert np.allclose(again["w"], state["w"]) and np.allclose(again["g"], state["g"])


def test_sizing_stops_once_no_width_changes(drawing):
    """The same stress everywhere, at the mass asked for: one round, and nothing left for another Optimize."""
    rounds = []

    def check(w, g, k):
        rounds.append(k)
        strips, rings, members = drawing.layout(w, g)
        points = np.concatenate([m["points"] for m in members])
        near = np.full((60, 60, 60), 9.0)
        start, voxel = points.min(axis=0) - 5, float((np.ptp(points, axis=0).max() + 10) / 59)
        at = np.rint((points - start) / voxel).astype(int)
        near[tuple(at.T)] = -0.1
        drawn = SimpleNamespace(values=near, start=start, voxel=voxel, members=members, rings=rings)
        return 30.0, 2.0, 1.0, lambda x: np.full(len(x), 50.0), drawn
    w, g = drawing.widths()
    saved = dict(w=np.zeros((0, len(w))), g=np.zeros((0, len(g))), history=np.zeros((0, 3)), next_w=np.full(len(w), 6.0),
                 next_g=g, best=np.array(-1), mass=np.array(30.0), settled=np.array(False))
    state = FO.sized(drawing, check, 30.0, 2.7, 6, saved=saved)
    assert rounds == [0] and bool(state["settled"]) and FO.sized_out(state, 6)
    assert not FO.sized_out(None, 6) and not FO.sized_out(saved, 6)
    FO.sized(drawing, check, 30.0, 2.7, 6, saved=state)
    assert rounds == [0]


def test_a_solid_part_without_walls_is_refused(coarse):
    mesh = _mesh(_cut(_box((0, 0, 0), (40, 30, 20)), _pin((20, 15, 10), (0, 0, 1), 5.0, 30.0)))
    with pytest.raises(FO.Unfit, match="Walls"):
        FO.Drawing([mesh], _net([[(5, 5, 5), (30, 20, 10)], 20.0]), [], lambda p: np.zeros(len(p), dtype=bool))


def test_the_skin_runs_straight_on_into_keep(coarse):
    """A web under a plate: where it meets the plate is no edge of the sheet."""
    import trimesh
    web = trimesh.creation.box((60, 20, 40))
    keep = F.box((0, 0, 24), (90, 40, 8))      # (its underside at z 20, the web's top)
    s = FO.Skin(F.body_from_mesh(web, 3.0), (np.array((-30, -10, -20.0)), np.array((30, 10, 20.0))), [], 4.0, keep=keep)
    ends = [n for n, *_ in s.ends]
    assert len(ends) == 1 and np.allclose(ends[0], (0, 0, 1), atol=0.02)
    assert np.abs(s.depth(np.array([(0, 10.0, 19.5), (10, 10.0, 21.0), (0, -10.0, 20.0)]))).max() < 0.05
    assert float(s.depth(np.array([(0, 10.0, -20.0)]))[0]) > 1.0      # (at its bottom it is)
    assert not s.shown[s.v[:, 2] > 20.1].any() and s.shown[s.v[:, 2] < 19.9].all()


def test_a_slit_under_keeps_edge_is_filled(coarse):
    """An opening counts by what shows of it: behind the plate it is wide, and one with the big opening beside it."""
    import trimesh
    web = trimesh.creation.box((60, 20, 40))
    s = FO.Skin(F.body_from_mesh(web, 3.0), (np.array((-30, -10, -20.0)), np.array((30, 10, 20.0))), [], 4.0,
                keep=F.box((0, 0, 24), (90, 40, 8)))
    assert not s.shown[s.v[:, 2] > 20.1].any() and s.shown[s.v[:, 2] < 19.9].all()
    # (the bar's upper edge at 18 or 14, the plate from 20 on: 1 or 3 mm of inscribed radius; a fillet of 5 to the
    # plate would close the second one too)
    for bottom, s.join, filled in ((15.0, 0.0, True), (11.0, 0.0, False), (11.0, 3.0, False), (11.0, 5.0, True)):
        path = np.array([(-12, 10, 19.9), (-12, 10, bottom), (12, 10, bottom), (12, 10, 19.9)], dtype=float)
        strips = [(np.linspace(a, b, 30), np.full(30, 3.0)) for a, b in zip(path, path[1:])]
        d = FO.outline(s, strips, [])[0]
        at = lambda *p: d[int(np.argmin(np.linalg.norm(s.v - p, axis=1)))]
        assert (at(0, 10.0, 19.0) < 0) == filled and (at(0, 10.0, 21.0) < 0) == filled
        assert at(-22, 10.0, 10.0) > 0 and at(0, 10.0, 0.0) > 0      # (the big one round it all)


def _step(shape, path):
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(path))
    return str(path)


def test_the_node_draws_folded_bars_and_sizes_them_on_optimize(coarse, monkeypatch, tmp_path):
    from scipy import ndimage

    from engine.fea import model
    from engine.graph import Evaluator, nodes_fea
    from engine.server import build_run_graph
    monkeypatch.setitem(model.DETAIL, "draft", (12_000, 400_000))
    monkeypatch.setattr(FO, "ROUNDS", 2)
    link = lambda ref: {"link": ref}
    mesh = _mesh(_tube())
    face = np.asarray(mesh.face_attributes["cad_face"])

    def hole(centre):
        middles = {i: mesh.vertices[mesh.faces[face == i]].reshape(-1, 3) for i in np.unique(face)}
        near = [i for i, p in middles.items() if np.abs(p.mean(axis=0) - centre).max() < 1.0 and np.ptp(p[:, 0]) < 9]
        return ", ".join(str(int(i)) for i in near)
    h = SIDE / 2
    recipe = {"version": 1, "nodes": {
        "import": {"type": "input.import_step", "inputs": {"path": _step(_tube(), tmp_path / "tube.step")}},
        "body": {"type": "input.pick_body", "inputs": {"bodies": link("import.bodies")}},
        "pla": {"type": "sim.material", "inputs": {"preset": "PLA"}},
        "fixed": {"type": "sim.fixed", "inputs": {"cad": link("body.body"), "faces": ", ".join(
            (hole((20, 0, h - 2.5)), hole((80, 0, h - 2.5))))}},
        "load": {"type": "sim.load", "inputs": {"cad": link("body.body"), "faces": hole((50, 2.5 - h, 0)), "amount": 50.0,
                                                "direction": "-Z", "add_to": link("fixed.conditions")}},
        "topo": {"type": "sim.topology", "inputs": {
            "space": link("body.body"), "material": link("pla.material"), "conditions": link("load.conditions"),
            "skin": 2.0, "keep": 25.0, "min_thickness": 4.0, "max_iterations": 40, "detail": "draft",
            "members_as": "bars", "bar_joints": "folded"}}}}
    inputs = recipe["nodes"]["topo"]["inputs"]
    grid = Grid((-0.75, -20.25, -20.25), (100.75, 20.25, 20.25), 0.5)

    def run(mode, stamp):
        graph, _, _, _ = build_run_graph(recipe, mode, "draft", ["topo"], "topo" if mode == "optimize" else None, stamp)
        events = []
        out = Evaluator(graph, workers=1, log=None, on_event=events.append).run(["topo"])["topo"]["body"]
        said = " ".join(str(m) for e in events if e["type"] in ("message", "node_done")
                        for m in (e.get("text"), *e.get("messages", ())) if m)
        return out, F.Context(grid).eval_full(out), said
    sized, v, said = run("optimize", 0)
    assert "drawn as" in sized.note and "press Optimize" not in sized.note, (sized.note, said)
    assert "round 2 of 2" in said and sized.finished
    assert ndimage.label(v < 0)[1] == 1
    at = lambda *p: v[tuple(int(round((c - o) / 0.5)) for c, o in zip(p, (-0.75, -20.25, -20.25)))]
    assert at(20, 0, 17) > 0 and at(20, 5, 17) < 0 and at(50, -17, 0) > 0 and at(50, -17, 5) < 0      # (holes and rings)
    x, y, z = np.meshgrid(*grid.axes(), indexing="ij")
    assert not (v[(np.abs(y) < 14.5) & (np.abs(z) < 14.5)] < 0).any()      # (the hollow stays one)
    # a preview reads the sizes back: the same body
    nodes_fea._TOPO_RESULTS.clear()
    again, v2, _ = run("preview", 1)
    assert again.key == sized.key and again.finished
    # one width for all: nothing to size; the bars weigh something else
    inputs["bar_size"] = 7.0
    wide, v3, said = run("preview", 2)
    assert wide.finished and "7 mm" in wide.note and "sizing" not in said and wide.key != sized.key
    assert ndimage.label(v3 < 0)[1] == 1
    # the settings changed: sizes of its own to work out, on the next Optimize
    inputs.update(bar_size=0.0, fillet=1.0)
    other, _, _ = run("preview", 3)
    assert "press Optimize to size the bars" in other.note and not other.finished


def test_the_node_says_why_a_solid_part_is_not_folded():
    from engine.graph import nodes_fea
    solid = _mesh(_cut(_box((0, 0, 0), (40, 30, 20)), _pin((20, 15, 10), (0, 0, 1), 5.0, 30.0)))
    values = np.ones((46, 36, 26), dtype=np.float32)
    values[4:40, 14:20, 10:16] = -1.0
    made = SimpleNamespace(values=values, start=np.array((-2.0, -2.0, -2.0)), voxel=1.0)
    space = F.box((20, 15, 10), (40, 30, 20))
    drawing, why = nodes_fea._folding(made, [solid], space, None, None, None, [], 2.0, 0.0, 4.0)
    assert drawing is None and "Walls" in why
    drawing, why = nodes_fea._folding(made, None, space, None, None, None, [], 2.0, 0.0, 4.0)
    assert drawing is None and "CAD body" in why
