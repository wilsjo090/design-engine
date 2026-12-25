"""Finite element analysis: element, matrix-free products, multigrid, and results checked against
textbook answers (uniform tension, a cantilever beam)."""
import numpy as np
import pytest

from engine import fields as F
from engine.fea import element as EL
from engine.fea.analysis import Model, build_model, element_stresses, solve, static_analysis
from engine.fea.materials import PRESETS, Material
from engine.fea.model import (Condition, ConditionError, Conditions, FEGrid, apply_conditions, plan_coarsenings,
                              sample_triangles)
from engine.fea.solver import Hierarchy, prolong, restrict


def test_element_stiffness_is_symmetric_with_six_rigid_modes():
    K = EL.stiffness(0.3)
    assert np.allclose(K, K.T)
    eig = np.linalg.eigvalsh(K)
    assert (np.abs(eig[:6]) < 1e-10).all() and (eig[6:] > 1e-3).all()
    assert np.allclose(K.sum(axis=1).reshape(8, 3).sum(axis=0), 0)   # a translation costs nothing


def _assembled(scale, KE):
    """Dense stiffness matrix of a grid, the plain way."""
    nx, ny, nz = scale.shape
    X, Y, Z = nx + 1, ny + 1, nz + 1
    K = np.zeros((X * Y * Z * 3,) * 2)
    for i, j, k in np.ndindex(scale.shape):
        nodes = [((i + cx) * Y + (j + cy)) * Z + (k + cz) for cx, cy, cz in EL.CORNERS]
        dofs = np.array([3 * n + d for n in nodes for d in range(3)])
        K[np.ix_(dofs, dofs)] += scale[i, j, k] * KE
    return K


@pytest.fixture(params=["slabs", "elements"])
def layout(request, monkeypatch):
    """Run a test with the whole-grid layout and with the element-by-element one."""
    from engine.fea import solver
    monkeypatch.setattr(solver, "DENSE_FILL", 0.0 if request.param == "slabs" else 1.01)
    return request.param


def test_matrix_free_product_equals_the_assembled_matrix(layout):
    rng = np.random.default_rng(1)
    scale = rng.uniform(0.1, 2.0, (3, 4, 2))
    scale[1, 2, 0] = 0.0   # an empty element
    KE = EL.stiffness(0.35)
    fixed = np.zeros((4, 5, 3, 3), dtype=bool)
    fixed[0, :, :, :] = True
    fixed[2, 1, 1, 2] = True
    H = Hierarchy(scale, KE, fixed, (0, 0, 0))
    u = rng.standard_normal((4, 5, 3, 3)) * H.free
    expect = (_assembled(scale, KE) @ u.ravel()).reshape(u.shape) * H.free
    assert np.allclose(H.apply(u), expect, rtol=1e-12, atol=1e-12)


def test_coarse_levels_are_galerkin_operators_of_the_fixed_fine_one(layout):
    rng = np.random.default_rng(2)
    scale = rng.uniform(0.01, 1.0, (4, 4, 8))
    scale[:2, :2, :3] = 0.0
    fixed = np.zeros((5, 5, 9, 3), dtype=bool)
    fixed[:, 0, :, 1] = True
    fixed[3, 3, 5, :] = True   # an odd node: only dilated coarse nodes can hold it
    H = Hierarchy(scale, EL.stiffness(0.3), fixed, (1, 2, 2))
    assert [lv.kind for lv in H.levels] == ["fine", "children", "stored"]
    for fine, coarse in zip(H.levels, H.levels[1:]):
        vc = rng.standard_normal(coarse.nodes + (3,)) * coarse.free
        galerkin = restrict(fine.apply(prolong(vc, fine.factors)), fine.factors) * coarse.free
        assert np.allclose(coarse.apply(vc), galerkin, rtol=1e-10, atol=1e-10 * np.abs(galerkin).max())


def test_coarsening_plan_pads_little():
    from engine.fea.model import MAX_COARSE, MAX_PADDING
    for shape in ((100, 10, 10), (203, 61, 33), (30, 10, 10)):
        ks, padded = plan_coarsenings(shape)
        assert all(n <= p <= MAX_PADDING * n and p % 2 ** k == 0 for p, n, k in zip(padded, shape, ks))
        assert np.prod([p // 2 ** k for p, k in zip(padded, ks)]) <= MAX_COARSE


def test_uniform_tension_is_exact():
    # a block pulled at x = L, held by sliding supports on three faces: uniform stress sigma, stretch
    # sigma L / E and contraction -nu sigma W / E, exactly, for hex8 at any element size
    h, shape, E, nu, sigma = 0.5, (8, 4, 4), 1000.0, 0.3, 2.0
    nodes = tuple(n + 1 for n in shape)
    fixed = np.zeros(nodes + (3,), dtype=bool)
    fixed[0, :, :, 0] = fixed[:, 0, :, 1] = fixed[:, :, 0, 2] = True
    force = np.zeros(nodes + (3,))
    for j in range(shape[1]):
        for k in range(shape[2]):
            for dj in (0, 1):
                for dk in (0, 1):
                    force[-1, j + dj, k + dk, 0] += sigma * h * h / 4
    ks, padded = plan_coarsenings(shape)
    model = Model(FEGrid(np.zeros(3), h, shape, ks), np.ones(shape), fixed, force)
    material = Material("test", E, nu, 1.0, 100.0)
    u, its, res = solve(model, material)
    L, W = shape[0] * h, shape[1] * h
    assert np.allclose(u[-1, :, :, 0], sigma * L / E, rtol=1e-6)
    assert np.allclose(u[:, -1, :, 1], -nu * sigma * W / E, rtol=1e-6)
    assert np.allclose(element_stresses(model, material, u), sigma, rtol=1e-6)


def test_multigrid_converges_with_holes_and_a_million_to_one_contrast():
    # solid and nearly empty blobs (as in a topology optimization), solid plates where it is held
    # and loaded. With damped Jacobi smoothing this stalled: lmax(D^-1 K) is 3.1 on a uniform part
    # but 4.2-4.9 where stiff meets soft (see solver.DEGREE)
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(3)
    blobs = gaussian_filter(rng.standard_normal((32, 32, 32)), 2.0)
    scale = np.where(blobs > np.median(blobs), 1.0, 1e-6)
    scale[:2] = scale[-2:] = 1.0
    fixed = np.zeros((33, 33, 33, 3), dtype=bool)
    fixed[0] = True
    force = np.zeros((33, 33, 33, 3))
    force[-1, :, :, 2] = -1.0
    H = Hierarchy(scale, EL.stiffness(0.3), fixed, plan_coarsenings((32, 32, 32))[0])
    x, y = rng.standard_normal((2,) + force.shape) * H.free
    assert np.isclose(np.vdot(y, H.precondition(x)), np.vdot(x, H.precondition(y)), rtol=1e-9)  # symmetric
    u, its, res = H.solve(force, tol=1e-6)
    assert res <= 1e-6 and its < 80, its   # 56 when written
    r = (force * H.free - H.apply(u))
    assert np.linalg.norm(r) <= 1.01e-6 * np.linalg.norm(force * H.free)


def test_a_strut_web_gets_as_fine_a_coarsest_level_as_the_fill_budget_allows():
    # a topology result of thin struts took 154 iterations with its grid's 4 coarse levels, whose elements grow
    # wider than the struts, and 28 with level 1 factorized directly (SuperLU without pivots: 1.2 s for 86k unknowns)
    from engine.fea import solver as S
    x, y, z = np.mgrid[0:32, 0:32, 0:32] % 8 < 2
    scale = ((y & z) | (x & z) | (x & y)).astype(float)   # a cubic lattice of struts 2 elements thick
    fixed = np.zeros((33, 33, 33, 3), dtype=bool)
    fixed[0] = True
    force = np.zeros((33, 33, 33, 3))
    force[-1, :, :, 2] = -1.0
    ks = plan_coarsenings((32, 32, 32))[0]
    old = Hierarchy(scale, EL.stiffness(0.3), fixed, ks)
    u_old, its_old, _ = old.solve(force, tol=1e-6)
    same = Hierarchy(scale, EL.stiffness(0.3), fixed, ks, direct_fill=1)    # (the coarsest is always factorized)
    assert len(same.levels) == len(old.levels)
    fewer = Hierarchy(scale, EL.stiffness(0.3), fixed, ks, direct_fill=300_000)
    u, its, _ = fewer.solve(force, tol=1e-6)
    assert 1 < len(fewer.levels) < len(old.levels) and its < its_old, (len(fewer.levels), its, its_old)
    assert np.abs(u - u_old).max() <= 1e-5 * np.abs(u_old).max()
    whole = Hierarchy(scale, EL.stiffness(0.3), fixed, ks, direct_fill=10**12)  # small enough to factorize whole
    u, its, _ = whole.solve(force, tol=1e-6)
    assert len(whole.levels) == 1 and its <= 3 and np.abs(u - u_old).max() <= 1e-5 * np.abs(u_old).max()
    A, free = S._assemble(old.levels[-1])   # without pivots, as with them
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    assert np.allclose(S._factorize(A, symmetric=True).solve(b), S._factorize(A).solve(b), rtol=1e-8, atol=1e-12)


def test_a_float32_multigrid_stays_float32_and_cg_stops_when_converged(monkeypatch):
    # lmax was a NumPy float64 scalar, which turns float32 arrays into float64 ones (NumPy 2, CuPy
    # 14): the GPU's float32 preconditioner ran in float64
    rng = np.random.default_rng(4)
    scale = rng.uniform(0.5, 2.0, (16, 8, 8))
    fixed = np.zeros((17, 9, 9, 3), dtype=bool)
    fixed[0] = True
    force = np.zeros((17, 9, 9, 3))
    force[-1, :, :, 2] = -1.0
    H = Hierarchy(scale, EL.stiffness(0.3), fixed, (2, 1, 1), np, np.float32)
    assert all(type(level.lmax) is float for level in H.levels[:-1])
    assert H.precondition((force * H.free).astype(np.float32)).dtype == np.float32
    cycles = []
    vcycle = H.precondition
    monkeypatch.setattr(H, "precondition", lambda r: cycles.append(1) or vcycle(r))
    u, its, res = H.solve(force, tol=1e-6)
    assert res <= 1e-6 and len(cycles) == its   # none for the residual that already meets the tolerance


# --- the whole analysis on CAD geometry ------------------------------------------------------------
def _box_step(path, size):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    writer = STEPControl_Writer()
    writer.Transfer(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), *size).Shape(), STEPControl_AsIs)
    writer.Write(str(path))
    return str(path)


@pytest.fixture(scope="module")
def beam_step(tmp_path_factory):
    return _box_step(tmp_path_factory.mktemp("fea") / "beam.step", (100, 10, 10))


@pytest.fixture(scope="module")
def beam(beam_step):
    """A 100 x 10 x 10 mm box as Import STEP gives it."""
    from engine.graph.nodes import import_step
    return import_step(beam_step, 0.01, 1, 0.5)[0]


def _face_id(mesh, axis, value):
    """The CAD face lying in the plane coordinate[axis] == value."""
    ids = mesh.face_attributes["cad_face"]
    on = np.abs(mesh.triangles_center[:, axis] - value) < 1e-6
    return int(np.bincount(ids[on]).argmax())


def _face_triangles(mesh, axis, value):
    return mesh.triangles[mesh.face_attributes["cad_face"] == _face_id(mesh, axis, value)]


def test_tessellated_faces_point_outward(beam):
    _, _, normals = sample_triangles(_face_triangles(beam, 2, 10.0), 5.0)
    assert np.allclose(normals, [0, 0, 1])
    _, _, normals = sample_triangles(_face_triangles(beam, 0, 0.0), 5.0)
    assert np.allclose(normals, [-1, 0, 0])


def test_loads_add_up_to_the_amount(beam):
    part = F.body_from_mesh(beam, 2.0)
    top = _face_triangles(beam, 2, 10.0)
    conds = Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                        Condition("load", top, load="pressure", amount=0.5),
                        Condition("load", top, load="force", amount=30.0, direction="custom", vector=(1, 0, 1))))
    model = build_model(part, conds, h=1.0)
    total = model.force.reshape(-1, 3).sum(axis=0)
    # the fixed end's nodes take the load that sits on them: none of the top face's load is lost
    # there except the strip within one element of the end (1 of 100 mm)
    expect = np.array([0, 0, -0.5 * 100 * 10]) + 30 * np.array([1, 0, 1]) / np.sqrt(2)
    assert np.allclose(total, expect, rtol=0.02)


def test_a_bearing_load_presses_only_on_the_contact_side():
    # a pin pulled down in the wall bracket's hole (axis along Y at x = 50, z = 40, radius 4): the
    # 200 N go on the bottom half only, square to the face, adding up to 200 N straight down
    from engine.fea.model import markers
    from engine.graph.nodes import import_step
    from pathlib import Path
    mesh = import_step(str(Path(__file__).resolve().parents[1] / "samples" / "wall_bracket_space.step"),
                       0.01, 1, 0.5)[0]
    ids = mesh.face_attributes["cad_face"]
    hole = Condition("load", mesh.triangles[ids == 6], load="bearing", amount=200.0, direction="-Z")
    pts, areas, normals = sample_triangles(hole.triangles, 0.5)
    t = hole.traction(normals)
    assert np.allclose((t * areas[:, None]).sum(axis=0), [0, 0, -200], atol=2.0)   # within 1%
    assert np.all(np.linalg.norm(t[pts[:, 2] > 40.01], axis=1) == 0)                # nothing on the top half
    bottom = np.argmin(pts[:, 2])
    assert t[bottom] @ [0, 0, -1] > 0.95 * np.linalg.norm(t, axis=1).max()        # most at the very bottom
    marker_points, _, sizes = markers(hole)
    assert len(marker_points) and np.all(marker_points[:, 2] <= 40.0 + 1e-6)
    low = np.argmax(marker_points[:, 2])                                          # nearest the hole's middle:
    assert sizes[low] < 0.5 < sizes.max() <= 1.0                                  # a short arrow
    with pytest.raises(ConditionError, match="needs a direction"):
        Condition("load", hole.triangles, load="bearing", amount=1.0, direction="into the face").traction(normals)
    # along the hole (its axis is Y) nothing presses: scaling the rounding noise up to 600 N gave 1.2e18 N sideways,
    # and the optimizer then left the part's real loads hanging in the air. 5 degrees off the axis is 11 x the force
    along = {"direction": "custom", "vector": (0.0, 1.0, -0.0875)}
    for settings in ({"direction": "+Y"}, {"direction": "-Y"}, along):
        with pytest.raises(ConditionError, match="along the hole"):
            Condition("load", hole.triangles, load="bearing", amount=600.0, **settings).check()
    Condition("load", hole.triangles, load="force", amount=600.0, direction="+Y").check()   # what it should be
    # a direction not square to the hole: only the part across its axis presses on the wall (a pin cannot push
    # along its hole). 200 N at 45 degrees pressed 283 N until 2026-11-10, with the arrow along the typed vector
    assert np.allclose(np.abs(hole.hole_axis), [0, 1, 0], atol=1e-3)
    assert hole.bearing_note() is None and hole.resultant() == pytest.approx([0, 0, -200])
    tilted = Condition("load", hole.triangles, load="bearing", amount=200.0, direction="custom", vector=(0.0, 1.0, -1.0))
    tilted.check()
    across = 200.0 * np.sqrt(0.5)
    assert np.allclose((tilted.traction(normals) * areas[:, None]).sum(axis=0), [0, 0, -across], atol=1.5)
    assert tilted.resultant() == pytest.approx([0, 0, -across], abs=0.2)
    assert tilted.arrow() == pytest.approx([0, 0, -1], abs=1e-3)
    assert "141 N of the 200 N" in tilted.bearing_note() and "45°" in tilted.bearing_note()
    assert tilted.key != Condition("load", hole.triangles, load="bearing", amount=200.0, direction="custom",
                                   vector=(0.0, 0.0, -1.0)).key
    square = Condition("load", hole.triangles, load="bearing", amount=200.0, direction="custom", vector=(0.0, 0.0, -1.0))
    assert square.bearing_note() is None and square.resultant() == pytest.approx([0, 0, -200])
    # a flat face is no hole's wall: the typed direction as before
    flat = Condition("load", mesh.triangles[ids == 0], load="bearing", amount=50.0, direction="-Z")
    assert flat.hole_axis is None


def test_markers_tell_which_cad_face_and_body_each_point_is_on():
    # the wall bracket: face 0 is the plane x = 0, face 1 the plane y = 0, face 6 the pin hole (radius
    # 4 mm about the line x = 50, z = 40). The editor's right-click menu on a marker needs the face.
    from pathlib import Path
    from engine.fea.model import markers, marker_samples
    from engine.graph import nodes_fea
    from engine.graph.nodes import import_step
    from engine.transform import scale_about
    mesh = import_step(str(Path(__file__).resolve().parents[1] / "samples" / "wall_bracket_space.step"),
                       0.01, 1, 0.5)[0]
    on_face = {0: lambda p: p[:, 0], 1: lambda p: p[:, 1],
               6: lambda p: np.hypot(p[:, 0] - 50.0, p[:, 2] - 40.0) - 4.0}   # 0 on the face

    def check(info, chosen):
        points = np.array(info["points"])
        assert len(points) > 3
        assert len(info["faces"]) == len(info["bodies"]) == len(points)
        assert set(info["faces"]) <= set(chosen)
        for face, distance in on_face.items():
            mine = np.array(info["faces"]) == face
            if mine.any():
                # the point really lies on that face (the hole's flat triangles lie inside it by <= 0.01 mm)
                assert np.abs(distance(points[mine])).max() < 0.02, face

    support = nodes_fea.fixed_faces(mesh, "0, 1, 6", None)
    check(support.markers, (0, 1, 6))
    assert set(support.markers["faces"]) == {0, 1, 6} and set(support.markers["bodies"]) == {0}
    load = nodes_fea.load(mesh, "6, 1", "bearing", 200.0, "-Z", "0, 0, -1", support)
    check(load.markers, (6, 1))
    assert set(load.markers["faces"]) == {6}                        # a bearing load acts on one side of the hole only
    # two bodies (the second as a scaled copy with its own number): the point's body is its own
    other = scale_about(mesh, np.zeros(3), 1.5)
    other.metadata["cad_body"] = 1
    both = nodes_fea.fixed_faces([mesh, other], "0:0, 1:6", None).markers
    assert set(zip(both["bodies"], both["faces"])) == {(0, 0), (1, 6)}
    assert np.abs(on_face[0](np.array(both["points"])[np.array(both["bodies"]) == 0])).max() < 1e-6
    # a selection with no faces keeps the same keys
    empty = nodes_fea.fixed_faces(mesh, "", None).markers
    assert empty["points"] == [] and empty["faces"] == [] and empty["bodies"] == []
    # the points are the ones markers() gives, and each lies on the triangle it was sampled from
    ids = mesh.face_attributes["cad_face"]
    condition = Condition("load", mesh.triangles[np.isin(ids, [0, 1, 6])], amount=10.0, direction="+X",
                          faces=ids[np.isin(ids, [0, 1, 6])])
    points, dirs, sizes, tri = marker_samples(condition)
    for plain, extended in zip(markers(condition), (points, dirs, sizes)):
        assert np.array_equal(plain, extended)
    corners = condition.triangles[tri]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    assert np.abs(((points - corners[:, 0]) * normal).sum(axis=1)).max() < 1e-6
    assert np.all(points >= corners.min(axis=1) - 1e-6) and np.all(points <= corners.max(axis=1) + 1e-6)


def test_a_load_partly_off_the_part_keeps_its_total():
    # a topology result often lacks the unloaded side of a pin hole: put back by area, the 200 N
    # bearing load became 276 N there; by what each point carries it stays 200 N
    from engine.graph.nodes import import_step
    from pathlib import Path
    mesh = import_step(str(Path(__file__).resolve().parents[1] / "samples" / "wall_bracket_space.step"),
                       0.01, 1, 0.5)[0]
    ids = mesh.face_attributes["cad_face"]
    conds = Conditions((Condition("fixed", mesh.triangles[ids == 0]),
                        Condition("load", mesh.triangles[ids == 6], load="bearing", amount=200.0, direction="-Z")))
    lower = F.intersect(F.body_from_mesh(mesh, 2.0), F.Z - 40.0)   # nothing above the pin's axis
    model = build_model(lower, conds, "draft")
    assert np.allclose(model.force.reshape(-1, 3).sum(axis=0), [0, 0, -200], atol=2.0)
    load_notes = [n for n in model.notes if n.startswith("load")]
    assert not load_notes, load_notes                               # the half that is gone carried nothing


def test_long_thin_triangles_get_points_by_area():
    # a 29.9 x 0.2 mm strip, as along a hole: the m x m split put 120 x 120 points on it, nearly all
    # across its width; the grid stretched to it 120 x 4, with the same area and centroid. Supports
    # keep the old split (which nodes lie near a face depends on how densely it is covered)
    t = np.array([[[0, 0, 0], [29.9, 0, 0], [0, 0.2, 0]]], dtype=float)
    pts, areas, _ = sample_triangles(t, 0.25)
    assert len(pts) == 120 * 4 and areas.sum() == pytest.approx(2.99, rel=1e-12)
    assert np.allclose((pts * areas[:, None]).sum(axis=0) / areas.sum(), t[0].mean(axis=0), atol=1e-12)
    assert len(sample_triangles(t, 0.25, stretch=False)[0]) == 120 * 120


def test_a_torque_turns_about_its_axis_and_adds_up_to_no_force():
    # 2 N m about +Y on the wall bracket's pin hole (axis along Y at x = 50, z = 40, radius 4):
    # tangential everywhere, no net force, exactly the moment; right-hand rule: the bottom moves -X
    from engine.graph.nodes import import_step
    from pathlib import Path
    mesh = import_step(str(Path(__file__).resolve().parents[1] / "samples" / "wall_bracket_space.step"),
                       0.01, 1, 0.5)[0]
    hole = Condition("load", mesh.triangles[mesh.face_attributes["cad_face"] == 6], load="torque", amount=2.0,
                     direction="+Y")
    pts, areas, normals = sample_triangles(hole.triangles, 0.25)
    t = hole.traction(normals, pts)
    f = t * areas[:, None]
    centre = hole.geometry[1]
    assert np.allclose(centre, [50, 15, 40], atol=1e-6)
    assert np.allclose(f.sum(axis=0), 0, atol=1e-6)
    assert np.allclose(np.cross(pts - centre, f).sum(axis=0), [0, 2000, 0], atol=0.1)
    size = np.linalg.norm(t, axis=1)
    assert np.allclose(size, size.mean(), rtol=0.01)                                # the same all round
    assert np.all(np.abs(np.einsum("ij,ij->i", t, normals)) < 0.06 * size)          # along the (faceted) wall
    assert np.all(np.abs(t[:, 1]) < 1e-9) and t[np.argmin(pts[:, 2]), 0] < 0
    with pytest.raises(ConditionError, match="needs the axis"):                    # a round face has no "into"
        Condition("load", hole.triangles, load="torque", amount=1.0).check()


def test_a_force_with_an_offset_acts_as_if_it_were_there(beam):
    # 100 N down, 50 mm beyond the beam's end face: the face carries the force and its moment, so
    # about the point where the force acts the face's load turns nothing
    end = Condition("load", _face_triangles(beam, 0, 100.0), amount=100.0, direction="-Z", offset=(50.0, 0, 0))
    pts, areas, normals = sample_triangles(end.triangles, 0.5)
    f = end.traction(normals, pts) * areas[:, None]
    there = end.geometry[1] + [50, 0, 0]
    assert np.allclose(f.sum(axis=0), [0, 0, -100], atol=1e-9)
    assert np.allclose(np.cross(pts - there, f).sum(axis=0), 0, atol=10)         # of 5000 N mm (4 when written)
    plain = Condition("load", end.triangles, amount=100.0, direction="-Z")
    assert plain.key == Condition("load", end.triangles, amount=100.0, direction="-Z", offset=(0, 0, 0)).key
    assert plain.key != end.key
    assert Condition("load", end.triangles, load="pressure", amount=1.0, offset=(5, 0, 0)).offset_moment() is None


def test_an_offset_force_bends_a_cantilever_like_the_force_and_its_moment(beam):
    # Timoshenko tip deflection plus that of the end moment M = F e: F L^3/(3EI) + F L/(kGA) + M L^2/(2EI)
    F_, L, b, e = 100.0, 100.0, 10.0, 50.0
    pla = PRESETS["PLA"]
    I = b * b ** 3 / 12
    G = pla.E / (2 * (1 + pla.nu))
    tip = F_ * L ** 3 / (3 * pla.E * I) + F_ * L / (5 / 6 * G * b * b) + F_ * e * L ** 2 / (2 * pla.E * I)
    conds = Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                        Condition("load", _face_triangles(beam, 0, 100.0), amount=F_, direction="-Z",
                                  offset=(e, 0, 0))))
    result = static_analysis(F.body_from_mesh(beam, 2.0), conds, pla, h=1.0)
    assert F.sample(result.fields["displacement"], (100.0, 5.0, 5.0)) == pytest.approx(tip, rel=0.02)
    assert any("also carry a moment of 5 N·m" in n for n in result.report["notes"])


def test_a_torque_twists_a_square_bar_as_saint_venant(beam):
    # twist per length T / (G J), J = 0.1406 a^4 for a square bar; measured between 10 and 90 mm
    # (away from the clamped end and the loaded one) on the middle of the top face, where the
    # section does not warp, so it moves by the twist angle x 5 mm
    T_, a = 5.0, 10.0
    pla = PRESETS["PLA"]
    G = pla.E / (2 * (1 + pla.nu))
    rate = 1000 * T_ / (G * 0.1406 * a ** 4)
    conds = Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                        Condition("load", _face_triangles(beam, 0, 100.0), load="torque", amount=T_,
                                  direction="+X")))
    model = build_model(F.body_from_mesh(beam, 2.0), conds, h=1.0)
    total = model.force.reshape(-1, 3)
    nodes = model.grid.origin + np.stack(np.meshgrid(*[np.arange(n) for n in model.grid.nodes], indexing="ij"),
                                         axis=-1).reshape(-1, 3) * model.grid.h
    assert np.allclose(total.sum(axis=0), 0, atol=1e-6)
    assert np.allclose(np.cross(nodes - [100, 5, 5], total).sum(axis=0), [1000 * T_, 0, 0], rtol=1e-3)
    result = static_analysis(F.body_from_mesh(beam, 2.0), conds, pla, h=1.0)
    turn = lambda x: F.sample(result.fields["displacement"], (x, 5.0, 10.0)) / 5.0
    assert (turn(90.0) - turn(10.0)) / 80.0 == pytest.approx(rate, rel=0.03)
    assert result.report["imbalance"] < 1e-6


def test_cantilever_matches_beam_theory(beam):
    # Timoshenko: tip deflection F L^3 / (3 E I) + F L / (k G A); bending stress M y / I
    F_, L, b = 100.0, 100.0, 10.0
    pla = PRESETS["PLA"]
    I = b * b ** 3 / 12
    G = pla.E / (2 * (1 + pla.nu))
    tip = F_ * L ** 3 / (3 * pla.E * I) + F_ * L / (5 / 6 * G * b * b)
    part = F.body_from_mesh(beam, 2.0)
    conds = Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                        Condition("load", _face_triangles(beam, 0, 100.0), amount=F_, direction="-Z")))
    result = static_analysis(part, conds, pla, h=1.0)
    deflection = F.sample(result.fields["displacement"], (100.0, 5.0, 5.0))
    # 1.1% short when written (the plain hex8 1.8%, and 8.8% before the grid started at the part's
    # corner: half-filled elements on the flat faces); the clamped end makes up most of it
    assert deflection == pytest.approx(tip, rel=0.02)
    assert result.report["imbalance"] < 1e-6
    # bending stress at the centres of the elements next to the top face, half way along
    model = build_model(part, conds, h=1.0)
    u, _, _ = solve(model, pla)
    vm = element_stresses(model, pla, u)
    i, j, k = 50, 5, 9
    centre = model.grid.origin + (np.array([i, j, k]) + 0.5) * model.grid.h
    expect = F_ * (L - centre[0]) * (centre[2] - b / 2) / I
    assert vm[i, j, k] == pytest.approx(expect, rel=0.01)


def _box_faces(lo, hi, axis, value):
    """The two triangles of a box's face in the plane coordinate[axis] == value, outward order."""
    import trimesh
    box = trimesh.creation.box(extents=np.subtract(hi, lo))
    box.apply_translation(np.add(lo, hi) / 2)
    return box.triangles[np.abs(box.triangles_center[:, axis] - value) < 1e-6]


def test_the_report_reads_stress_at_the_surface_of_what_is_solid(beam):
    # the highest stress used to be the highest of every element with any material: slivers 2% full, whose
    # centres lie outside the part. A round bar in torsion read 14-22% too much at every detail (and a
    # plate in bending, from the centres half an element under its faces, up to 11% too little). Now it is
    # read at the surface itself, extrapolated from the elements at least half full under it (recovery.py)
    pla = PRESETS["PLA"]
    F_, L, b = 100.0, 100.0, 10.0
    part = F.body_from_mesh(beam, 2.0)
    conds = Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                        Condition("load", _face_triangles(beam, 0, 100.0), amount=F_, direction="-Z")))
    report = static_analysis(part, conds, pla, h=1.0).report
    # away from the support (2 elements and their neighbours: x from ~4.5 mm): M c / I at the top and bottom faces
    x = report["max_away_at"][0]
    assert 3.0 < x < 8.0
    assert report["max_away"] == pytest.approx(F_ * (L - x) * (b / 2) / (b * b ** 3 / 12), rel=0.03)
    assert report["notes"] == []                              # 10 elements across: no thin-wall note
    # a round bar D10 in torsion: the report is the stress at r = 5, not beyond it
    R, T = 5.0, 2.0
    bar = F.intersect(F.bar((0, 0, -20), (0, 0, 70), R), F.box((0, 0, 25), (20, 20, 50)))
    ring = np.stack([R * np.cos(np.linspace(0, 2 * np.pi, 97)), R * np.sin(np.linspace(0, 2 * np.pi, 97))], axis=1)
    cap = lambda z, up: np.array([[(0, 0, z), (*ring[i], z), (*ring[i + 1], z)][::(1 if up else -1)]
                                  for i in range(96)], dtype=float)
    twist = Conditions((Condition("fixed", cap(0.0, False)),
                        Condition("load", cap(50.0, True), load="torque", amount=T, direction="+Z")))
    model = build_model(bar, twist, h=0.5)
    u, _, _ = solve(model, pla)
    from engine.fea import recovery as RC
    vm = element_stresses(model, pla, u)
    middle = slice(40, 60)                                    # away from the held and the loaded end
    exact = np.sqrt(3) * 1000 * T * R / (np.pi * R ** 4 / 2)
    assert vm[:, :, middle].max() > 1.1 * exact               # what the slivers say
    d = RC.centre_distance(bar, model.grid)
    cells, points, _, tensors, read = RC.surface_tensors(RC.centre_tensors(model, pla, u), model.phi, d,
                                                         model.grid.origin, model.grid.h)
    on = read & (np.abs(points[:, 2] - 25.0) < 5.0)
    assert np.linalg.norm(points[on, :2], axis=1) == pytest.approx(R, abs=0.01)    # on the surface
    stress = RC.von_mises(tensors[on])
    assert stress.mean() == pytest.approx(exact, rel=0.02)
    assert stress.max() == pytest.approx(exact, rel=0.05)                # (1-4% scatter from point to point)


def test_a_hole_s_stress_concentration_is_read_at_its_edge():
    # a plate 80 x 40 x 5 with a hole D10 in tension: CalculiX (second-order tets, 0.1 and 0.2 mm at the hole: 16.607
    # and 16.610 MPa) puts the peak at the hole's edge at 16.61 MPa (Heywood's 2 + (1 - d/W)^3 on the net section:
    # 16.1 in plane stress). Read at element centres the voxels said 14.5 at draft detail (0.74 mm elements), 15.7 at
    # medium; read at the surface and the hole solved again with smaller elements, within 3% (FINDINGS, "Reading
    # stress at the surface")
    pa12 = PRESETS["Nylon PA12"]
    lo, hi = (0, 0, 0), (80, 40, 5)
    plate = F.subtract(F.box((40, 20, 2.5), (80, 40, 5)), F.bar((40, 20, -10), (40, 20, 15), 5.0))
    conds = Conditions((Condition("fixed", _box_faces(lo, hi, 0, 0.0)),
                        Condition("load", _box_faces(lo, hi, 0, 80.0), amount=1000.0, direction="+X")))
    coarse = static_analysis(plate, conds, pa12, h=0.74, refine=False).report
    report = static_analysis(plate, conds, pa12, h=0.74).report
    assert coarse["max_away"] == pytest.approx(16.61, rel=0.1)
    assert report["max_away"] == pytest.approx(16.61, rel=0.03)
    x, y, _ = report["max_away_at"]
    assert abs(x - 40) < 1.0 and abs(abs(y - 20) - 5) < 0.2     # at the edge of the hole, square to the pull
    assert report["refined"] and all(abs(s["radius"] - 5) < 1.0 for s in report["refined"])
    assert not any(s["sharp"] for s in report["refined"])


def test_a_sharp_inside_corner_is_told():
    # an L of two plates without a fillet: the stress at its inside corner grows with every smaller element (no
    # settled value; CalculiX's did the same at a crop notch), so the report says to round it
    pa12 = PRESETS["Nylon PA12"]
    part = F.union(F.box((20, 10, 3), (40, 20, 6)), F.box((3, 10, 20), (6, 20, 40)))
    conds = Conditions((Condition("fixed", _box_faces((0, 0, 0), (40, 20, 6), 0, 40.0)),
                        Condition("load", _box_faces((0, 0, 0), (6, 20, 40), 2, 40.0), amount=100.0,
                                  direction="+X")))
    report = static_analysis(part, conds, pa12, h=0.8).report
    assert any(s["sharp"] for s in report["refined"])
    assert any("sharp inside corner" in n for n in report["notes"])
    x, _, z = report["max_away_at"]
    assert abs(x - 6) < 0.5 and abs(z - 6) < 0.5


def test_thin_walls_get_a_note_and_edges_their_real_fill():
    # a plate 3 elements thick bends 25% too stiffly when its faces fall inside elements; the old note
    # needed over half of the elements part-filled, which that plate is not
    mat = Material("test", 3500.0, 0.0, 1.24, 50.0)
    lo, hi = (0, 0, 0.5), (60, 20, 3.5)
    plate = F.box((30, 10, 2.0), (60, 20, 3))
    conds = Conditions((Condition("fixed", _box_faces(lo, hi, 0, 0.0)),
                        Condition("load", _box_faces(lo, hi, 0, 60.0), amount=2.0, direction="-Z")))
    report = static_analysis(plate, conds, mat, h=1.0).report
    assert any("elements" in n and "thick" in n and "finer detail" in n for n in report["notes"])
    # an element an edge runs through is as full as it is: a 10 x 10 bar half an element off the grid
    # weighed 1% too much and bent 5.7% too little at 10 elements across (the 2x2x2 fill: 2.9%)
    from engine.fea.model import element_fill, make_grid
    bar = F.box((30, 5.5, 5.5), (60, 10, 10))
    grid = make_grid(np.array([[0, 0, 0], [60, 11, 11]]), 1.0)
    assert element_fill(bar, grid).sum() == pytest.approx(6060.0, rel=1e-6)
    assert element_fill(bar, grid, sub=2).sum() == pytest.approx(6000.0, rel=1e-6)
    lo, hi = (0, 0.5, 0.5), (60, 10.5, 10.5)
    conds = Conditions((Condition("fixed", _box_faces(lo, hi, 0, 0.0)),
                        Condition("load", _box_faces(lo, hi, 0, 60.0), amount=2.0, direction="-Z")))
    model = build_model(bar, conds, h=1.0, bounds=np.array([[0, 0, 0], [60, 11, 11]]))
    u, _, _ = solve(model, mat)
    tip = 2.0 * 60 ** 3 / (3 * mat.E * 10 ** 4 / 12) + 2.0 * 60 / (5 / 6 * mat.E / 2 * 100)
    assert abs(float(np.asarray(u)[60, 5:7, 5:7, 2].mean())) == pytest.approx(tip, rel=0.04)


def test_kept_displacements_serve_another_density_strength_and_stiffness(beam, tmp_path):
    # only Poisson's ratio changes the shape of the displacements; E scales them, and stresses not at all
    from engine.cache import DiskCache
    store = DiskCache(tmp_path)
    store.MIN_BYTES = 0
    part = F.body_from_mesh(beam, 2.0)
    conds = Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                        Condition("load", _face_triangles(beam, 0, 100.0), amount=50.0, direction="-Z")))
    pla = PRESETS["PLA"]
    first = static_analysis(part, conds, pla, h=2.0, store=store).report
    other = static_analysis(part, conds, Material("other", 2 * pla.E, pla.nu, 7.8, 300.0), h=2.0, store=store).report
    assert not first["cached"] and other["cached"] and other["iterations"] == 0
    assert other["max_displacement"] == pytest.approx(first["max_displacement"] / 2, rel=1e-6)
    assert other["max_away"] == pytest.approx(first["max_away"], rel=1e-6)
    assert other["mass"] == pytest.approx(first["mass"] * 7.8 / pla.density)
    softer = static_analysis(part, conds, Material("softer", pla.E, 0.25, 1.0, 50.0), h=2.0, store=store).report
    assert not softer["cached"]


def test_the_safety_factor_colours_on_a_fixed_scale(beam):
    # safe everywhere (steel, 1 N): the field is 10 everywhere, and on its own range (10..10) it was
    # painted in the "bad" colour; a failing part's scale reaches down to its smallest safety factor
    part = F.body_from_mesh(beam, 2.0)
    conds = lambda amount: Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                                       Condition("load", _face_triangles(beam, 0, 100.0), amount=amount,
                                                 direction="-Z")))
    safe = static_analysis(part, conds(1.0), PRESETS["Steel S355"], h=2.0)
    assert safe.report["min_safety"] > 10 and safe.fields["safety"].display_range == (1.0, 10.0)
    failing = static_analysis(part, conds(2000.0), PRESETS["PLA"], h=2.0)
    lo, hi = failing.fields["safety"].display_range
    assert lo == pytest.approx(failing.report["min_safety"]) and lo < 1.0 and hi == 10.0


def test_load_cases_act_apart_and_the_worst_counts(beam):
    # a cantilever pushed down in one case and sideways in the other: each case is solved on its own (as
    # if it were alone), the report has both, and the result is the worst of them everywhere
    import dataclasses
    pla = PRESETS["PLA"]
    part = F.body_from_mesh(beam, 2.0)
    fixed = Condition("fixed", _face_triangles(beam, 0, 0.0))
    down = Condition("load", _face_triangles(beam, 0, 100.0), amount=100.0, direction="-Z")
    side = Condition("load", _face_triangles(beam, 0, 100.0), amount=50.0, direction="+Y")
    alone = [static_analysis(part, Conditions((fixed, c)), pla, h=2.0).report for c in (down, side)]
    both = Conditions((fixed, dataclasses.replace(down, case="Case 1"), dataclasses.replace(side, case="Case 2")))
    result = static_analysis(part, both, pla, h=2.0)
    r = result.report
    assert [c["name"] for c in r["cases"]] == ["Case 1", "Case 2"] and "Case 2: max stress" in result.summary()
    for c, a in zip(r["cases"], alone):
        assert c["max_displacement"] == pytest.approx(a["max_displacement"], rel=1e-6)
        # (the hot spots solved again are those of the worst of the cases: a case's box may sit a little
        # elsewhere than alone, and boxes are solved to recovery.SUB_TOLERANCE)
        assert c["max_away"] == pytest.approx(a["max_away"], rel=0.01)
    assert r["max_displacement"] == pytest.approx(max(a["max_displacement"] for a in alone), rel=1e-6)
    assert r["min_safety"] == pytest.approx(min(a["min_safety"] for a in alone), rel=0.01)
    # without cases both act at once: it bends more than in either case
    assert static_analysis(part, Conditions((fixed, down, side)), pla, h=2.0).report["max_displacement"] > \
        r["max_displacement"]


def test_load_case_nodes_tag_their_loads_and_share_the_supports(beam):
    from engine.graph.core import GraphError
    from engine.graph.nodes_fea import load_case
    end, tip = _face_triangles(beam, 0, 0.0), _face_triangles(beam, 0, 100.0)
    fixed = Condition("fixed", end)
    a = Condition("load", tip, amount=10.0, direction="-Z")
    b = Condition("load", tip, amount=20.0, direction="+Y")
    c = Condition("load", tip, amount=5.0, direction="+X")      # in no case: acts in every case
    first = load_case(Conditions((fixed, a)), "Case 10", Conditions((fixed, c)))
    both = load_case(Conditions((b,)), "Case 9", first)
    assert [x.case for x in both] == [None, None, "Case 10", "Case 9"]   # the support once
    cases = both.cases()
    assert [n for n, _ in cases] == ["Case 9", "Case 10"]              # natural order
    assert [[x.amount for x in subset] for _, subset in cases] == [[0.0, 5.0, 20.0], [0.0, 5.0, 10.0]]
    merged = load_case(Conditions((b,)), "Case 10", first)             # the same name: one case
    assert [n for n, _ in merged.cases()] == ["Case 10"] and len(merged.cases()[0][1]) == 4
    assert Conditions((fixed, a)).cases() == [(None, Conditions((fixed, a)))]
    assert Conditions((fixed, a)).key != first.key                       # a case is in the key
    with pytest.raises(GraphError, match="connect this case's loads"):
        load_case(Conditions((fixed,)), "Case 1", None)


def test_a_part_without_support_is_refused(beam):
    part = F.body_from_mesh(beam, 2.0)
    conds = Conditions((Condition("load", _face_triangles(beam, 0, 100.0), amount=10.0, direction="-Z"),))
    with pytest.raises(ConditionError, match="not held"):
        build_model(part, conds, h=2.0)


def test_loose_pieces_are_left_out(beam):
    part = F.union(F.body_from_mesh(beam, 2.0), _ball((50, 40, 5), 4.0))
    conds = Conditions((Condition("fixed", _face_triangles(beam, 0, 0.0)),
                        Condition("load", _face_triangles(beam, 0, 100.0), amount=10.0, direction="-Z")))
    model = build_model(part, conds, h=1.0, bounds=np.array([[0, 0, 0], [100, 45, 10]]))
    assert any("loose piece" in n for n in model.notes)


def _ball(centre, radius):
    c = np.asarray(centre, dtype=float)
    return F.sqrt((F.X - c[0]) * (F.X - c[0]) + (F.Y - c[1]) * (F.Y - c[1]) + (F.Z - c[2]) * (F.Z - c[2])) - radius


def test_conditions_away_from_the_part_are_reported(beam):
    far = _face_triangles(beam, 0, 0.0) + np.array([0.0, 0.0, 50.0])
    with pytest.raises(ConditionError, match="not on the part"):
        apply_conditions(*_grid_and_fill(beam), Conditions((Condition("fixed", far),)))


def _reaction(model, material, u, lo):
    """Force and moment (about the tip face's middle) the supports at x >= lo push back with."""
    from engine.fea.element import stiffness
    from engine.fea.solver import Level
    level = Level(model.grid.shape, "fine", material.E * model.grid.h * model.phi, stiffness(material.nu), np)
    Ku = level.apply(np.asarray(u), masked=False)
    nodes = model.grid.origin + np.stack(np.meshgrid(*[np.arange(n) for n in model.grid.nodes], indexing="ij"),
                                         axis=-1) * model.grid.h
    at = (nodes[..., 0] >= lo) & model.fixed.any(axis=-1)
    return Ku[at].sum(axis=0), np.cross(nodes[at] - [100, 5, 5], Ku[at]).sum(axis=0)


def test_a_link_props_a_cantilever_and_a_ball_joint_lets_it_turn(beam):
    # a uniformly loaded cantilever propped at its tip: the prop carries 3/8 of the load (Euler-Bernoulli) and no
    # moment; clamped there, half the load and q L^2 / 12. A link along z carries nothing along the bar either
    from engine.fea.analysis import solve_cases
    q, L = 100.0, 100.0
    pla = PRESETS["PLA"]
    part = F.body_from_mesh(beam, 2.0)
    root, tip, top = _face_triangles(beam, 0, 0.0), _face_triangles(beam, 0, 100.0), _face_triangles(beam, 2, 10.0)

    def propped(**hold):
        model = build_model(part, Conditions((Condition("fixed", root), Condition("fixed", tip, **hold),
                                              Condition("load", top, amount=q, direction="-Z"))), h=1.0)
        (u,), _, res = solve_cases(model, pla, tol=1e-8)
        assert res <= 1e-8
        return _reaction(model, pla, u, 99.5)
    R, M = propped()
    assert R[2] / q == pytest.approx(0.5, abs=0.01) and M[1] == pytest.approx(q * L / 12, rel=0.02)
    R, M = propped(hold="link", direction="+Z")
    assert R[2] / q == pytest.approx(0.375, rel=0.03)
    assert np.abs(R[:2]).max() < 1e-6 * q and np.abs(M).max() < 1e-6 * q * L
    R, M = propped(hold="ball joint")
    assert R[2] / q == pytest.approx(0.375, rel=0.03) and np.abs(M).max() < 1e-6 * q * L


def test_supports_that_let_the_part_turn_are_refused(beam):
    part = F.body_from_mesh(beam, 2.0)
    root, tip = _face_triangles(beam, 0, 0.0), _face_triangles(beam, 0, 100.0)
    load = Condition("load", _face_triangles(beam, 2, 10.0), amount=10.0, direction="-Z")
    # two ball joints: the bar turns about the line through them, its own axis
    with pytest.raises(ConditionError, match=r"free to turn about an axis along \(-?1.00, -?0.00, -?0.00\) through "
                                             r"\(50, 5, 5\)"):
        build_model(part, Conditions((Condition("fixed", root, hold="ball joint"),
                                      Condition("fixed", tip, hold="ball joint"), load)), h=2.0)
    with pytest.raises(ConditionError, match="no hole's or pin's wall"):
        Condition("fixed", root, hold="hinge").check()
    # a fixed support with a joint: held
    build_model(part, Conditions((Condition("fixed", root), Condition("fixed", tip, hold="ball joint"), load)), h=2.0)


def test_a_joint_turns_about_its_ball_or_its_hole(beam):
    import trimesh
    ball = trimesh.creation.icosphere(subdivisions=3, radius=6.0)
    ball.apply_translation([10, 20, 30])
    cap = ball.triangles[ball.triangles_center[:, 2] < 28]      # a socket: the lower part of a ball
    assert np.allclose(Condition("fixed", cap, hold="ball joint").joint_centre, [10, 20, 30], atol=0.1)
    hole = trimesh.creation.cylinder(radius=5.0, height=20.0, sections=48)
    wall = hole.triangles[np.abs(hole.triangles_center[:, 2]) < 9.9]
    half = wall[wall.mean(axis=1)[:, 0] > 0]                    # half a hole's wall: its axis all the same
    hinge = Condition("fixed", half, hold="hinge", offset=(0.0, 0.0, 3.0))
    assert np.allclose(hinge.joint_centre, [0, 0, 3], atol=0.05)
    turn = hinge.joint_modes(hinge.joint_centre[None] + [[5.0, 0.0, 0.0]])
    assert turn.shape == (1, 1, 3) and np.allclose(np.abs(turn[0, 0]), [0, 5, 0], atol=1e-6)


def _grid_and_fill(beam):
    model_part = F.body_from_mesh(beam, 2.0)
    from engine.fea.model import element_fill, make_grid
    grid = make_grid(beam.bounds, 2.0)
    return grid, element_fill(model_part, grid)


# --- the nodes -------------------------------------------------------------------------------------
def _recipe(beam_step, beam, show="stress"):
    end, tip = _face_id(beam, 0, 0.0), _face_id(beam, 0, 100.0)
    link = lambda ref: {"link": ref}
    return {"version": 1, "nodes": {
        "import": {"type": "input.import_step", "inputs": {"path": beam_step}},
        "body": {"type": "input.pick_body", "inputs": {"bodies": link("import.bodies")}},
        "pla": {"type": "sim.material", "inputs": {"preset": "PLA"}},
        "fixed": {"type": "sim.fixed", "inputs": {"cad": link("body.body"), "faces": str(end)}},
        "load": {"type": "sim.load", "inputs": {"cad": link("body.body"), "faces": str(tip), "amount": 100.0,
                                                "direction": "-Z", "add_to": link("fixed.conditions")}},
        "static": {"type": "sim.static", "inputs": {"part": link("body.body"), "material": link("pla.material"),
                                                    "conditions": link("load.conditions"), "detail": "draft",
                                                    "show": show}},
    }}


def test_the_nodes_analyse_a_part_and_report(beam_step, beam):
    from engine.graph import Evaluator, Graph
    events = []
    ev = Evaluator(Graph.from_dict(_recipe(beam_step, beam)), workers=1, log=None, on_event=events.append)
    out = ev.run(["static"])["static"]
    lines = [e["text"] for e in events if e["type"] == "message"]
    assert any(t.startswith("Static analysis (draft") for t in lines), lines
    assert any("max stress" in t and "safety factor" in t for t in lines), lines
    stress = out["result"]
    assert stress.unit == "MPa" and stress.range[1] > 10       # bending stress near the clamp ~60 MPa
    assert F.sample(out["displacement"], (100.0, 5.0, 5.0)) == pytest.approx(11.4, rel=0.08)
    done = {e["node"]: e for e in events if e["type"] == "node_done"}
    fixed_markers, load_markers = done["fixed"]["markers"], done["load"]["markers"]
    assert fixed_markers[0]["kind"] == "fixed" and len(fixed_markers[0]["points"]) > 0
    assert load_markers[0]["kind"] == "load" and np.allclose(load_markers[0]["dirs"], [0, 0, -1])
    assert all(p[0] == pytest.approx(100.0) for p in load_markers[0]["points"])
    assert set(fixed_markers[0]["faces"]) == {_face_id(beam, 0, 0.0)} and set(load_markers[0]["bodies"]) == {0}
    assert set(load_markers[0]["faces"]) == {_face_id(beam, 0, 100.0)}


def test_a_load_whose_pushes_cancel_says_so(beam_step, beam):
    """into the face on faces that look opposite ways (or all round a hole) is no force at all."""
    from engine.graph import Evaluator, Graph
    recipe = _recipe(beam_step, beam)
    tip, sides = str(_face_id(beam, 0, 100.0)), [_face_id(beam, 1, 0.0), _face_id(beam, 1, 10.0)]
    for faces, direction, warns in ((f"{sides[0]}, {sides[1]}", "into the face", True), (tip, "into the face", False),
                                    (f"{sides[0]}, {sides[1]}", "-Z", False), ("", "into the face", False)):
        recipe["nodes"]["load"]["inputs"].update(faces=faces, direction=direction)
        events = []
        Evaluator(Graph.from_dict(recipe), workers=1, log=None, on_event=events.append).run(["load"])
        said = [e["text"] for e in events if e["type"] == "message" and e.get("level") == "warning"]
        assert bool(said) == warns, (faces, direction, said)
        assert not warns or "adds up to no force" in said[0]


def test_settings_are_checked_and_notes_said_once(beam_step, beam):
    from pathlib import Path
    from engine.fea.materials import custom
    from engine.graph import Evaluator, Graph, GraphError
    # Poisson's ratio: what the message says is what is taken (0.499 was refused as "not below 0.5")
    assert custom(3500.0, 0.499, 1.2, 50.0).nu == 0.499
    with pytest.raises(ValueError, match="at most 0.499"):
        custom(3500.0, 0.4995, 1.2, 50.0)
    # Keep is checked in a preview too, not only once Optimize runs
    recipe = _recipe(beam_step, beam)
    link = lambda ref: {"link": ref}
    for keep in (0, 150):
        recipe["nodes"]["topo"] = {"type": "sim.topology", "inputs": {
            "space": link("body.body"), "material": link("pla.material"), "conditions": link("load.conditions"),
            "keep": keep}}
        with pytest.raises(GraphError, match="Keep % must be between 0 and 100"):
            Evaluator(Graph.from_dict(recipe), workers=1, log=None).run(["topo"])
    # two bodies analysed as one: the note about it once per run (it was added to the kept report every time)
    blocks = str(Path(__file__).resolve().parents[1] / "samples" / "two_blocks.step")
    recipe = {"version": 1, "nodes": {
        "import": {"type": "input.import_step", "inputs": {"path": blocks}},
        "pla": {"type": "sim.material", "inputs": {"preset": "PLA"}},
        "fixed": {"type": "sim.fixed", "inputs": {"cad": link("import.bodies"), "faces": "0:0"}},
        "load": {"type": "sim.load", "inputs": {"cad": link("import.bodies"), "faces": "1:1", "amount": 10.0,
                                                "direction": "-Z", "add_to": link("fixed.conditions")}},
        "static": {"type": "sim.static", "inputs": {"part": link("import.bodies"), "material": link("pla.material"),
                                                    "conditions": link("load.conditions"), "detail": "draft"}}}}
    for show in ("stress", "displacement", "safety factor"):
        recipe["nodes"]["static"]["inputs"]["show"] = show
        events = []
        try:
            Evaluator(Graph.from_dict(recipe), workers=1, log=None, on_event=events.append).run(["static"])
        except GraphError as err:      # (which faces hold and load the two blocks does not matter here)
            pytest.skip(f"the sample's faces do not make an analysis: {err}")
        said = [e["text"] for e in events if e["type"] == "message" and "bodies analysed as one piece" in e["text"]]
        assert len(said) == 1, said


def test_fixed_faces_hold_as_a_joint(beam_step, beam):
    from engine.graph import Evaluator, Graph, GraphError
    recipe = _recipe(beam_step, beam)
    fixed = recipe["nodes"]["fixed"]["inputs"]
    fixed["hold"] = "hinge"           # the end face is no hole's wall
    with pytest.raises(GraphError, match="no hole's or pin's wall"):
        Evaluator(Graph.from_dict(recipe), workers=1, log=None).run(["fixed"])
    fixed["hold"] = "ball joint"      # held by one ball joint alone, the bar swings about it
    with pytest.raises(GraphError, match="free to turn about an axis"):
        Evaluator(Graph.from_dict(recipe), workers=1, log=None).run(["static"])
    out = Evaluator(Graph.from_dict(recipe), workers=1, log=None).run(["fixed"])["fixed"]["conditions"]
    assert out.markers["hold"] == "ball joint" and np.allclose(out.markers["centre"], [0, 5, 5], atol=0.01)


def test_load_case_nodes_feed_an_analysis(beam_step, beam):
    # the down load in its own case, a sideways one in another: the log has a line per case and the worst
    from engine.graph import Evaluator, Graph
    link = lambda ref: {"link": ref}
    recipe = _recipe(beam_step, beam)
    nodes = recipe["nodes"]
    nodes["down"] = nodes.pop("load")
    nodes["side"] = {"type": "sim.load", "inputs": {"cad": link("body.body"), "faces": str(_face_id(beam, 0, 100.0)),
                                                    "amount": 50.0, "direction": "+Y"}}
    nodes["case_a"] = {"type": "sim.load_case", "inputs": {"loads": link("down.conditions"), "name": "Down"}}
    nodes["case_b"] = {"type": "sim.load_case", "inputs": {"loads": link("side.conditions"), "name": "Side",
                                                           "add_to": link("case_a.conditions")}}
    nodes["static"]["inputs"]["conditions"] = link("case_b.conditions")
    events = []
    Evaluator(Graph.from_dict(recipe), workers=1, log=None, on_event=events.append).run(["static"])
    lines = [e["text"] for e in events if e["type"] == "message"]
    assert any("(the worst of 2 load cases)" in t for t in lines), lines
    assert any(t.startswith("Down: max stress") for t in lines) and any(t.startswith("Side: max stress") for t in lines)


def test_previews_show_supports_and_colour_the_analysed_part(beam_step, beam):
    from engine.server import build_run_graph
    _, targets, views, _ = build_run_graph(_recipe(beam_step, beam), "preview", "draft", ["static"])
    assert {"fixed", "load"} <= set(targets)                         # markers even when nothing is shown
    assert views["static"][3] == ("static", "result")                # coloured by its own result
    half_wired = _recipe(beam_step, beam)
    del half_wired["nodes"]["fixed"]["inputs"]["cad"]
    _, targets, _, _ = build_run_graph(half_wired, "preview", "draft", [])
    assert "fixed" not in targets and "load" not in targets         # would fail the run


def test_analysis_stops_idle_workers_when_it_does_not_fit(monkeypatch):
    # a Final preview's idle workers held the RAM (and GPU memory) an optimized part's check needed:
    # the analysis stops them, says so in the log, and decides again
    from engine.graph import core, nodes_fea
    gb = 2 ** 30

    class Run:   # the evaluator, as a node running in the main process sees it
        def __init__(self, workers):
            self.workers, self.lines = workers, []

        def _stop_idle_workers(self):
            stopped, self.workers = self.workers, False
            if stopped:
                room[0] += 4 * gb   # their memory comes back
            return stopped

        def _message(self, node_id, text, level):
            self.lines.append(text)
    room = [1.5 * gb]
    monkeypatch.setattr(nodes_fea, "memory_room", lambda: room[0])
    monkeypatch.setattr(nodes_fea, "memory_limit", lambda: 7 * gb)
    monkeypatch.setattr(nodes_fea.backend, "gpu_enabled", lambda: False)
    elements = int(4 * gb / nodes_fea.CPU_BYTES_PER_ELEMENT)   # 4 GB: 1.5 GB of room, 5.5 after
    for workers, fits in ((True, True), (False, False)):
        run = Run(workers)
        room[0] = 1.5 * gb
        monkeypatch.setattr(core._current, "ctx", (run, "check"), raising=False)
        if fits:
            assert nodes_fea._array_module(elements) is np
            assert not run.workers and len(run.lines) == 1 and "stopped the idle worker" in run.lines[0]
        else:
            with pytest.raises(nodes_fea.GraphError):
                nodes_fea._array_module(elements)
            assert run.lines == []
    run = Run(True)   # fits as it is: the workers stay
    room[0] = 8.5 * gb
    monkeypatch.setattr(core._current, "ctx", (run, "check"), raising=False)
    assert nodes_fea._array_module(elements) is np and run.workers and run.lines == []


def test_analysis_makes_room_on_the_gpu_cheapest_first(monkeypatch):
    # a fine topology result's check went to the CPU (10 minutes) with 0.2 GB of GPU memory short: this process's
    # Warp meshes go first, then the idle workers; what still does not fit says so in the log
    from engine.graph import core, nodes_fea
    gb = 2 ** 30
    gpu = {"free": 0.0, "caches": 0.0, "workers": 0.0}

    class Run:
        def __init__(self):
            self.lines, self.stopped = [], False

        def _stop_idle_workers(self):
            self.stopped, freed = True, gpu["workers"] > 0
            gpu["free"], gpu["workers"] = gpu["free"] + gpu["workers"], 0.0
            return freed

        def _message(self, node_id, text, level):
            self.lines.append(text)

    def drop_caches():
        freed = gpu["caches"] > 0
        gpu["free"], gpu["caches"] = gpu["free"] + gpu["caches"], 0.0
        return freed
    monkeypatch.setattr(nodes_fea.backend, "gpu_enabled", lambda: True)
    monkeypatch.setattr(nodes_fea.backend, "cupy", lambda: "cupy")
    monkeypatch.setattr(nodes_fea.backend, "release_gpu_memory", lambda: None)
    monkeypatch.setattr(nodes_fea.backend, "release_gpu_caches", drop_caches)
    monkeypatch.setattr(nodes_fea.backend, "gpu_memory", lambda: (int(gpu["free"]), 12 * gb))
    monkeypatch.setattr(nodes_fea, "memory_room", lambda: 20 * gb)
    monkeypatch.setattr(nodes_fea, "memory_limit", lambda: 20 * gb)
    elements = 4_000_000
    need = nodes_fea.gpu_bytes(elements) + nodes_fea.backend.GPU_HEADROOM
    for free, caches, workers, device, stopped in (
            (need + gb, 0, 0, "cupy", False),          # fits as it is
            (need - 0.2 * gb, 0.5 * gb, gb, "cupy", False),   # the meshes are enough: the workers stay
            (need - gb, 0.5 * gb, gb, "cupy", True),   # both
            (need - 3 * gb, 0.5 * gb, gb, np, True)):  # neither: the CPU, and the log says why
        gpu.update(free=free, caches=caches, workers=workers)
        run = Run()
        monkeypatch.setattr(core._current, "ctx", (run, "check"), raising=False)
        assert nodes_fea._array_module(elements) is device and run.stopped == stopped
        assert any("runs on the CPU" in t for t in run.lines) == (device is np)
    # the same before Topology Optimization smooths its result (it runs ~10x as long on the CPU)
    monkeypatch.setattr(nodes_fea.backend, "use_gpu_for", lambda samples: True)
    shape = (208, 88, 176)
    need = nodes_fea.T.smoothing_samples(shape, 2.0) * nodes_fea.T.SMOOTH_GPU_BYTES + nodes_fea.backend.GPU_HEADROOM
    for free, caches, workers, fits, stopped in (
            (need + gb, gb, gb, True, False),          # fits as it is: nothing dropped or stopped
            (need - 0.2 * gb, 0.5 * gb, gb, True, False),
            (need - gb, 0.5 * gb, gb, True, True),
            (need - 3 * gb, 0.5 * gb, gb, False, True)):
        gpu.update(free=free, caches=caches, workers=workers)
        run = Run()
        monkeypatch.setattr(core._current, "ctx", (run, "smooth"), raising=False)
        nodes_fea._room_for_smoothing(shape, 2.0)
        assert run.stopped == stopped and (gpu["caches"] == caches) == (free > need)
        assert any("smoothing the shape runs on the CPU" in t for t in run.lines) == (not fits)
