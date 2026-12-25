"""Members as bars, Joints folded: a part of thin walls drawn as one outline cut out of its walls, folded round
their corners like a sheet (FINDINGS "One outline folded round the walls: joints without joining", "Folded bars in
the editor").

Drawn wall by wall and joined, or bar by bar, every place where a member changes wall was a joint to hide: knobs,
steps and teeth. Here all walls are one sheet. The design space's outside, its hollow filled and its holes closed by
lids (`outside`), rounded at every edge, is the skin (`Skin`); a point of the part belongs to the skin point straight
above it, so whatever is drawn on the skin goes round the walls' corners as a folded strip does. On it every member is
a strip along a curve of least bending in the sheet, members that run on through a joint one curve (`layout`), all
strips and the rings round the eyes one outline whose openings have arcs for corners (`outline`), and the solid is what
lies under that outline, as deep as the walls, its edges rounded (`solid`). Nothing is joined, so there are no joints
to show.

Lengths marked k are for walls of WALL (8) mm and grow with the walls' thickness."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

WALL = 8.0       # mm: the walls every length below was found on
ROUND = 10.0     # k: the radius the skin's outside edges are rounded to (what the bars' depth is measured from) ...
ROUND_LESS = (1.0, 0.7, 0.5, 0.35)     # ... x this, the first with which a ball of it still gets everywhere but the edges
ROUND_LOST = 0.02     # ... (at most this share of the skin farther than ROUND_FAR x the radius from the rounded one)
ROUND_FAR = 0.8
OUT = 5.0        # k: the part's own outside edges are rounded to this
SOFT = 8.0       # k: the skin's inside corners are softened to this (only what the outline is folded round)
DEEP = 7.0       # k: the bars' depth under the skin (1 mm less than the walls: where walls meet the hollow never shows)
EYE_DEEP = 7.97  # k: ... and an eye's (a hair less than the walls)
INSET = 0.02     # k: the bars' outer faces lie this far under the design space's
RAMP = 4.0       # k: from the one to the other within this of the ring
AXIS = 5.0       # k: within this of an eye's ring the outline goes straight in along its axis (its ring is a cylinder,
                 # also beside an inside corner, where the skin's normals fan out: the ring had a beak there)
EYE_PAST = (1.0, 1.15)    # x the walls' thickness: ... down to this, and past the second as anywhere else
BEND = 7.0       # k: the openings' corners are arcs of this ...
OPEN = 0.75      # ... or of this share of the opening's inscribed radius, where that is less
OPEN_LEAST = 3.0 # k: an opening with a smaller inscribed radius is filled
JOIN_LEAST = 0.8 # x the fillet's radius to Keep: ... or an opening at Keep with a smaller one
SLIT_PAST = 4.0  # k: ... and so far on behind Keep's edge, if it runs on there
RIM = 1.3        # k: the edges between the outline and the faces are rounded to this (Edges 0), at least RIM_LEAST mm
RIM_LEAST = 0.4  # mm: a sharp edge aliases on the samples
RIM_INNER = 0.75 # x that: the edges at the inner face
RIM_BORE = 0.55  # x that: an eye's
TURN = 55.0      # degrees: two members of a joint this near to straight run on as one curve
FOLD = 11.5        # k: a joint this near the outside of two or three walls sits where they meet
MERGE = 11.0     # k: joints nearer each other are one
BLEND = 8.0      # k: along a curve the width goes from one member's to the next's over this (a Gaussian's sigma)
PIN = 0.012      # / k^2: how stiffly a curve is held to the joints it runs through (soft: they move with it)
PIN_SET = 0.3    # / k^2: ... and to one a heavier curve has already placed
SHORT = 1.65     # x the ring's radius: a joint nearer an eye than this makes the arm between a lug, its sides from the
                 # ring's to the bar's
LUG = (4.5, 2.5) # k: ... for arms from the first wide, fully from their sum on (a thin bar just runs into the ring)
STEP = 1.2       # k: a curve's points are this far apart
KNOWN = 3.0      # k: the values are right this far outside the solid; from there on by the nearest right one
SMOOTH = 0.35    # k: the samples are smoothed by this (the outline's own small steps show as ticks on the sides else)
SKIN_VOXEL = 0.5 # k: the skin's samples
SKIN_MOST = 30e6 # ... at most this many
BODY_VOXEL = 0.33     # k: the part's
BODY_MOST = 40e6
WIDEST = 3.0     # x the walls' thickness: the widest bar (Bar size auto) ...
RING_MOST = 0.9  # ... and an eye's ring
ROOM = 1.2       # sizing: at least this x the mass of the bars at their thinnest
ROUNDS = 6       # sizing: rounds of drawing and analysing the part
GROW = 0.6       # ... a width grows with its member's stress over the middle one's to this power ...
GROW_MOST = (0.75, 1.35)     # ... at least and at most x this a round
INNER = 2.0      # a member deeper under the skin than this x the walls' thickness lies on another wall, inside
STILL = 0.03     # ... until none would change by this share
SLEEVE = 0.85    # x its ring's width: a sleeve's wall (`tubes`) ...
DRUM = 0.5       # x the walls' thickness: a hole's two rings closer together than this are one, right through
SLEEVE_RIM = 0.25     # x a sleeve's wall (`tubes`): its ends' edges are arcs of this (sharp ones alias on the samples)
HOLLOW = 0.4     # a part with a hollow under this share of its outside has walls
GPU_POINTS, GPU_CHUNK = 50_000, 4_000_000      # reads of the skin's samples from this many points on the GPU, so many at once
THREADS = 12
VERSION = 9      # (in the key of what is kept on the SSD: raise it when a drawing changes)


def identity():
    """What the drawings depend on beside their inputs."""
    return ("folded", VERSION, WALL, ROUND, OUT, SOFT, DEEP, EYE_DEEP, EYE_PAST, SLEEVE, DRUM, SLEEVE_RIM, KNOWN, BEND, OPEN,
            OPEN_LEAST, JOIN_LEAST, SLIT_PAST, RIM, TURN, FOLD, MERGE, SMOOTH, SKIN_VOXEL, BODY_VOXEL, INNER, WIDEST, RING_MOST, ROUNDS, ROOM,
            GROW, STILL)


class Unfit(ValueError):
    """This part cannot be drawn folded; the message says why and what would help."""


# --- the outside of a CAD body -------------------------------------------------------------------------------
def outside(mesh):
    """The outside of a CAD body as closed shells: every hole, bore and open end closed by a lid level with the
    faces round it. A face's hole is a border loop that goes round the other way in the face's own (u, v) than its
    outer one, where the next face goes down into the material (a boss's foot goes up: no hole); a hole whose mouth
    lies across several faces (one cut into a fillet) is known by its own wall, a hollow cylinder all round
    (`_mouths`). With the lids in, the faces fall apart into shells: the closed ones that enclose material are the
    outside, the rest (bores, the hollow) lies behind lids. A namespace: `vertices`, `triangles` (the outside, lids
    included, facing out), `ends` (the walls' own ends, a tube's rim round its opening: [(normal, point, box low,
    box high)]), and `thick`: where most of the outside has a hollow under it, the walls' thickness (the median
    straight in from the outside), else 0. Raises Unfit when no closed outside is found."""
    from .. import checks
    from ..fields import _digest
    from ..frame.geometry import _tree
    V, T = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    if "cad_face" not in mesh.face_attributes or "cad_uv" not in mesh.face_attributes:
        raise Unfit("the design space has to be a CAD body from a STEP file")
    face, uv = np.asarray(mesh.face_attributes["cad_face"]), np.asarray(mesh.face_attributes["cad_uv"], dtype=np.float64)
    surfaces = np.asarray(mesh.metadata.get("cad_surfaces", np.zeros((0, 3))), dtype=np.float64).reshape(-1, 3)
    faces = int(face.max()) + 1
    if len(surfaces) < faces:
        surfaces = np.concatenate([surfaces, np.full((faces - len(surfaces), 3), (-1.0, 0.0, 0.0))])
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    # the faces' borders: directed edges with one triangle of the face, and the next face's edge on each (its mate)
    a, b = T.ravel(), T[:, [1, 2, 0]].ravel()
    tri = np.repeat(np.arange(len(T)), 3)
    edge = np.minimum(a, b) * len(V) + np.maximum(a, b)
    _, of, count = np.unique(np.stack([edge, face[tri]], axis=1), axis=0, return_inverse=True, return_counts=True)
    border = np.flatnonzero(count[of.ravel()] == 1)
    border = border[np.argsort(edge[border], kind="stable")]
    same = np.flatnonzero((edge[border[1:]] == edge[border[:-1]]) & (a[border[1:]] == b[border[:-1]]))
    mate = np.full(len(a), -1, dtype=np.int64)
    mate[border[same]], mate[border[same + 1]] = border[same + 1], border[same]
    step = (uv[:, [1, 2, 0]] - uv).reshape(-1, 2)      # (along each edge, within its own triangle: no seam between)
    turn = np.zeros(faces)      # which way round the faces go in their (u, v)
    np.add.at(turn, face, _cross2(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]))
    lidded = np.zeros(len(a), dtype=bool)
    lids = []      # (face, triangles, the edges round the lid, on the side of the faces it closes)
    for f in range(faces):
        for loop in _loops(border[face[tri[border]] == f], a, b):
            way, period = step[loop], surfaces[f, 1:]
            if np.any((period > 0) & (np.abs(way.sum(axis=0)) > 0.5 * period)):
                continue      # (it goes round the surface: a tube's end, no hole in it)
            if _cross2(np.cumsum(way, axis=0), way).sum() * turn[f] >= 0:
                continue      # (the face's outer border)
            other = mate[loop]
            known = other >= 0
            third = T[tri[other]].sum(axis=1) - a[loop] - b[loop]      # (the next face's corner beyond the edge)
            up = ((V[np.where(known, third, a[loop])] - V[a[loop]]) * n[tri[loop]]).sum(axis=1)
            long = np.linalg.norm(V[b[loop]] - V[a[loop]], axis=1)
            if not known.any() or (np.sign(up) * long)[known].sum() >= 0:
                continue      # (the foot of something that stands on the face)
            lid = _lid(V, a[loop][::-1])      # (the other way round than the face goes past it)
            if lid is not None:
                lids.append((f, lid, loop))
                lidded[loop] = True
    for loop in _mouths(V, T, a, b, tri, face, surfaces, border, mate):
        past = mate[loop]      # (the edges of the faces round the mouth)
        if (past >= 0).all() and not lidded[past].any() and not lidded[loop].any():
            lid = _lid(V, a[loop])
            if lid is not None:
                lids.append((int(face[tri[past[0]]]), lid, past))
                lidded[past] = True
    # the shells: faces joined over the borders without a lid
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    on = border[mate[border] >= 0]
    joined = on[~lidded[on] & ~lidded[mate[on]]]
    _, shell = connected_components(sp.coo_matrix((np.ones(len(joined)), (face[tri[joined]], face[tri[mate[joined]]])),
                                                  shape=(faces, faces)), directed=False)
    open_ = set(shell[face[tri[on[lidded[mate[on]] & ~lidded[on]]]]].tolist())
    out, outer = [], np.zeros(len(T), dtype=bool)
    for s in np.unique(shell[np.unique(face)]).tolist():
        got = np.concatenate([T[shell[face] == s], *[t for f, t, _ in lids if shell[f] == s]])
        c = V[got] - V[got].reshape(-1, 3).mean(axis=0)
        area = float(np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1).sum()) / 2
        # (a blind hole's flat bottom and the lid over it are a closed shell too, with nothing in it)
        if s not in open_ and float((c[:, 0] * np.cross(c[:, 1], c[:, 2])).sum()) / 6 > 1e-5 * area ** 1.5:
            out.append(got)
            outer |= shell[face] == s
    if not out:
        raise Unfit("no closed outside was found in the design space's faces")
    # what lies straight in from the outside: the hollow (a face behind a lid), or the other side
    area = np.linalg.norm(n, axis=1) * outer
    rng = np.random.default_rng(0)
    pick = rng.choice(len(T), 6000, p=area / area.sum())
    points = (V[T[pick]] * rng.dirichlet((1.0, 1.0, 1.0), len(pick))[:, :, None]).sum(axis=1)
    way = n[pick] / np.linalg.norm(n[pick], axis=1)[:, None]
    deep = np.asarray(checks.ray_thickness(V, T, points + 1e-3 * way, way, max_t=1e4), dtype=np.float64)
    under = np.isfinite(deep)
    if not outer.all():
        P, Fc, tree = _tree(_digest("folded hollow", V[T[~outer]].tobytes()), V[T[~outer]])
        there = np.ascontiguousarray(points - np.where(under, deep, 0.0)[:, None] * way)
        under &= tree.squared_distance(P, Fc, there)[0] < 0.02 ** 2
    else:
        under[:] = False
    thick = float(np.median(deep[under])) if under.mean() > HOLLOW else 0.0
    ends = []
    for f, _, loop in lids if thick > 0 else ():
        normal = n[face == f].sum(axis=0)
        size = float(np.linalg.norm(normal))
        if not outer[face == f].any() or size < 0.999 * np.linalg.norm(n[face == f], axis=1).sum():
            continue      # (only a flat rim: the walls go straight on past it)
        # a rim is as narrow as the walls are thick, and the walls start at its opening
        length = float(np.linalg.norm(V[b[loop]] - V[a[loop]], axis=1).sum())
        if 0.5 * size < 2.0 * thick * length:
            normal /= size
            p = V[T[face == f]].reshape(-1, 3)
            ends.append((normal, p.mean(axis=0), p.min(axis=0), p.max(axis=0)))
    return SimpleNamespace(vertices=V, triangles=np.concatenate(out), ends=ends, thick=thick)


def _lid(V, ring):
    """The triangles that close the loop of vertices `ring`, going round in its direction; None when it has no area."""
    import manifold3d
    p = V[ring] - V[ring].mean(axis=0)
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    if np.linalg.norm(normal) < 1e-9:
        return None
    normal /= np.linalg.norm(normal)
    e = np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0))
    e /= np.linalg.norm(e)
    flat = np.stack([p @ e, p @ np.cross(normal, e)], axis=1)
    return ring[np.asarray(manifold3d.triangulate([flat]), dtype=np.int64)]


def _mouths(V, T, a, b, tri, face, surfaces, border, mate):
    """The mouths of the holes that are hollow cylinders all round (halves too): their walls' border loops round the
    axis, as edges of the walls."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from ..frame.geometry import _cylinder
    faces = len(surfaces)
    round_ = surfaces[:, 0] == 1
    on = border[mate[border] >= 0]
    on = on[round_[face[tri[on]]] & round_[face[tri[mate[on]]]]]
    _, group = connected_components(sp.coo_matrix((np.ones(len(on)), (face[tri[on]], face[tri[mate[on]]])),
                                                  shape=(faces, faces)), directed=False)
    out = []
    for g in np.unique(group[round_]).tolist():
        mine = np.isin(face, np.flatnonzero(round_ & (group == g)))
        cyl = _cylinder(V[T[mine]]) if mine.any() else None
        if cyl is None or cyl["span"] < 2 * np.pi - 0.3:
            continue
        mid = V[T[mine]].mean(axis=1) - cyl["c"]
        n = np.cross(V[T[mine][:, 1]] - V[T[mine][:, 0]], V[T[mine][:, 2]] - V[T[mine][:, 0]])
        if (n * (mid - (mid @ cyl["axis"])[:, None] * cyl["axis"])).sum() >= 0:
            continue      # (a pin)
        rim = border[mine[tri[border]]]
        rim = rim[(mate[rim] < 0) | ~mine[tri[mate[rim]]]]
        for loop in _loops(rim, a, b):
            p = V[a[loop]] - cyl["c"]
            angle = np.unwrap(np.arctan2(p @ cyl["e2"], p @ cyl["e1"]))
            if abs(angle[-1] - angle[0]) > np.pi:
                out.append(loop)
    return out


def _cross2(p, q):
    return p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]


def _loops(edges, a, b):
    """The directed `edges` (numbers into a -> b) chained into closed loops."""
    left = {}
    for e in edges.tolist():
        left.setdefault(int(a[e]), []).append(e)
    out = []
    while left:
        first = next(iter(left))
        loop, at = [], first
        while at in left:
            e = left[at].pop()
            if not left[at]:
                del left[at]
            loop.append(e)
            at = int(b[e])
            if at == first:
                break
        if at == first and len(loop) > 2:
            out.append(np.array(loop))
    return out
# --- the skin --------------------------------------------------------------------------------------------------
def _threads(fn, points, chunk=400_000):
    """fn(points[i:j]) for slices of the points in threads (scipy's interpolation lets go of the GIL), joined."""
    if len(points) <= chunk:
        return fn(points)
    with ThreadPoolExecutor(THREADS) as pool:
        parts = list(pool.map(lambda i: fn(points[i:i + chunk]), range(0, len(points), chunk)))
    if isinstance(parts[0], (tuple, list)):
        return [np.concatenate(p) for p in zip(*parts)]
    return np.concatenate(parts)


def _grown(values, voxel, radius):
    """The body `values` (negative inside, on samples `voxel` mm apart) grown by `radius`: its samples' distance to
    it less the radius, negative in it. Exact within 10 samples of the grown surface, as far as the smoothing after it
    reads (4 of its sigmas: less left ticks on the bars' sides); elsewhere it is read between every fourth sample."""
    from .. import backend, checks, meshing
    from ..grid import Grid
    near, coarse = 10.0, 4
    solid = values < 0
    if not solid.any() or solid.all():
        return np.where(solid, np.float32(-99.0), np.float32(99.0))
    xp = backend.cupy() if backend.use_gpu_for(values.size) else np
    got = meshing.extract_surface(xp.asarray(values), Grid.block(np.zeros(3), 1.0, (0, 0, 0), values.shape))
    if xp is not np:
        backend.release_gpu_memory()
    verts, faces = np.asarray(got["verts"]) - 1.0, np.asarray(got["faces"]).reshape(-1, 3)      # (in samples; it pads one)
    few = tuple(slice(None, None, coarse) for _ in range(3))
    grid = np.stack(np.meshgrid(*[np.arange(0, n, coarse) for n in values.shape], indexing="ij"), axis=-1)
    far = checks.distance(verts, faces, grid.reshape(-1, 3)).reshape(grid.shape[:3])
    out = np.where(solid[few], -far, far).astype(np.float32)
    for axis, n in enumerate(values.shape):      # (between them, one axis at a time; past the last one its value)
        t = np.arange(n) / coarse
        i = np.minimum(t.astype(np.int64), out.shape[axis] - 1)
        w = (t - i).astype(np.float32).reshape([-1 if a == axis else 1 for a in range(3)])
        first = np.take(out, i, axis=axis)
        out = first + w * (np.take(out, np.minimum(i + 1, out.shape[axis] - 1), axis=axis) - first)
    size = np.float32(radius / voxel)
    on = np.nonzero(np.abs(out - size) < near)
    d = checks.distance(verts, faces, np.stack(on, axis=1))
    out[on] = np.where(solid[on], -d, d)
    return (out - size) * np.float32(voxel)


def _closed(values, voxel, radius):
    """A body's samples with every inside corner an arc of `radius` (a ball of it rolled round the outside)."""
    return -_grown(-_grown(values, voxel, radius), voxel, radius)


def _opened(values, voxel, radius):
    """... and with every outside corner one."""
    return -_closed(-values, voxel, radius)


class Skin:
    """The design space's outside as one rounded sheet, and curves and outlines on it. `body`: the outside as a field
    (its hollow filled, its holes closed), `box`: its bounds, `ends`: where its walls end (`outside`), `keep`: a body
    that is solid anyway and no part of the sheet; the skin goes straight on past the ends and where it runs into Keep
    (`contacts`), as there is no edge to round there. Three surfaces:
    what the outline is folded round (`depth`: every edge an arc of ROUND, inside corners of SOFT), the part's own
    outside (`faces`' first: OUT) and what the bars' depth is measured from (its second: ROUND)."""

    def __init__(self, body, box, ends, thick, keep=None, cancel=None):
        from skimage import measure
        from .. import backend, fields as F
        from ..grid import Grid
        step = cancel if cancel is not None else (lambda: None)
        self.card = {}      # (the samples on the GPU, `_read_gpu`)
        self.k = k = float(thick) / WALL
        lo, hi = np.asarray(box, dtype=np.float64)
        low, high = [lo - (14.0 if keep is None else 26.0) * k], [hi + (14.0 if keep is None else 26.0) * k]
        for normal, _, a, b in ends:
            low.append(np.minimum(a, b) + 26.0 * k * normal)
            high.append(np.maximum(a, b) + 26.0 * k * normal)
        low, high = np.min(low, axis=0), np.max(high, axis=0)
        self.voxel = vx = max(SKIN_VOXEL * k, float(np.prod(high - low) / SKIN_MOST) ** (1.0 / 3.0))
        self.start = low
        shape = tuple(int(math.ceil(e / vx)) + 1 for e in high - low)
        grid = Grid.block(low, vx, (0, 0, 0), shape)
        xp = backend.cupy() if backend.use_gpu_for(int(np.prod(shape))) else np
        try:
            D = np.array(backend.to_host(F.Context(grid, xp=xp).eval_full(body)), dtype=np.float32)
            K = None if keep is None else np.asarray(backend.to_host(F.Context(grid, xp=xp).eval_full(keep)))
        finally:
            if xp is not np:
                backend.release_gpu_memory()
        step()
        if K is not None:
            np.maximum(D, -K, out=D)
            onto = contacts(D, K, low, vx)
            ends = [*ends, *onto]
            del K
        self.ends = ends
        for normal, point, a, b in ends:
            self._extend(D, normal, point, a, b)
        # (closed well inside the samples: the ball that softens the inside corners rolls round the outside)
        for axis in range(3):
            x = low[axis] + vx * np.arange(shape[axis])
            edge = np.maximum(low[axis] + 10.0 * k - x, x - (low[axis] + vx * (shape[axis] - 1) - 10.0 * k))
            np.maximum(D, edge.astype(np.float32).reshape([-1 if i == axis else 1 for i in range(3)]), out=D)
        near = np.abs(D) < vx      # (samples at the surface, to see how much of it a rounding takes)

        def rounded(radius):
            q = _opened(D, vx, radius)
            # (a CAD fillet's facets smoothed away; a sharp inside corner stays inside the design space)
            return np.maximum(ndimage.gaussian_filter(q, 1.5 * k / vx), q - np.float32(0.12 * k)), q
        for share in ROUND_LESS:
            deep, exact = rounded(ROUND * k * share)
            step()
            if float((exact[near] > ROUND_FAR * ROUND * k * share).mean()) < ROUND_LOST:
                break
        self.share = share
        own = rounded(OUT * k * share)[0] if share == 1.0 or OUT * share > 1.0 else deep
        step()
        soft = ndimage.gaussian_filter(_closed(deep, vx, SOFT * k), 1.0 * k / vx)
        step()
        with ThreadPoolExecutor(6) as pool:
            slope = [pool.submit(lambda axis: np.gradient(soft, np.float32(vx), axis=axis), axis) for axis in range(3)]
            samples = list(pool.map(lambda q: ndimage.spline_filter(q, 3, output=np.float32), (soft, own, deep)))
            self.slope = [g.result() for g in slope]
        self.soft, self.own, self.deep = samples
        v, self.t = measure.marching_cubes(soft, 0.0)[:2]
        self.v = self.onto(v * vx + low)
        self.tree = cKDTree(self.v)
        self.join = 0.0      # mm: the radius of the fillet to Keep (`Drawing`)
        self.in_keep = self._past([] if keep is None else onto)
        self.shown = ~(self.in_keep | self._past(ends))      # (not what runs on past the walls' ends or into Keep)

    def _past(self, ends):
        """The vertices where the skin runs on past one of these ends."""
        past = np.zeros(len(self.v), dtype=bool)
        for normal, point, a, b in ends:
            lo, hi = self._beyond(normal, a, b)
            past |= ((self.v - point) @ normal > 0) & (self.v > lo).all(axis=1) & (self.v < hi).all(axis=1)
        return past

    def _beyond(self, normal, a, b):
        """The box in which the skin runs on past an end's plane."""
        reach = 26.0 * self.k + 2 * self.voxel
        return (np.minimum(a, np.minimum(a, b) + reach * np.minimum(normal, 0.0)) - 15.0 * self.k,
                np.maximum(b, np.maximum(a, b) + reach * np.maximum(normal, 0.0)) + 15.0 * self.k)

    def _extend(self, D, normal, point, a, b):
        """Beyond the plane (`point`, `normal`), near the box a..b, the samples D as they are 1 mm before it."""
        vx, shape = self.voxel, D.shape
        lo, hi = self._beyond(normal, a, b)
        first = np.clip(np.floor((lo - self.start) / vx).astype(int), 0, shape)
        last = np.clip(np.ceil((hi - self.start) / vx).astype(int) + 1, 0, shape)
        part = tuple(slice(i, j) for i, j in zip(first, last))
        axes = [self.start[i] + vx * np.arange(first[i], last[i]) for i in range(3)]
        X = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        past = (X - point) @ normal + min(1.0, 2.0 * vx)
        on = past > 0
        at = X[on] - past[on][:, None] * normal
        D[part][on] = _threads(lambda p: ndimage.map_coordinates(D, ((p - self.start) / vx).T, order=1, mode="nearest"), at)

    def _at(self, p):
        return ((np.asarray(p, dtype=np.float64) - self.start) / self.voxel).reshape(-1, 3)

    def _read(self, samples, p, order=3):
        """Samples (a list: several, one after the other) at the points p, a cubic B-spline or (order 1) linear."""
        many = isinstance(samples, list)
        each, at = samples if many else [samples], self._at(p)
        got = self._read_gpu(each, at, order) if len(at) >= GPU_POINTS else None
        if got is None:
            got = [_threads(lambda q: ndimage.map_coordinates(one, q.T, order=order, prefilter=False, mode="nearest"), at)
                   for one in each]
        got = [g.reshape(np.shape(p)[:-1]) for g in got]
        return got if many else got[0]

    def _read_gpu(self, each, at, order):
        """... on the GPU, where the samples stay until `release` (a cubic read of 9M points: 40 ms, 0.9 s in threads);
        None when there is none or it is full."""
        from .. import backend
        if self.card is None or not backend.use_gpu_for(self.soft.size):
            return None
        cp = backend.cupy()
        try:
            from cupyx.scipy.ndimage import map_coordinates
            out = [np.empty(len(at), dtype=np.float32) for _ in each]
            for i in range(0, len(at), GPU_CHUNK):
                q = cp.asarray(at[i:i + GPU_CHUNK], dtype=cp.float32).T
                for one, o in zip(each, out):
                    if id(one) not in self.card:
                        self.card[id(one)] = cp.asarray(one)
                    o[i:i + GPU_CHUNK] = cp.asnumpy(map_coordinates(self.card[id(one)], q, order=order, prefilter=False,
                                                                    mode="nearest"))
            return out
        except cp.cuda.memory.OutOfMemoryError:
            self.release()
            self.card = None
            return None

    def release(self):
        """Give the card's memory back."""
        from .. import backend
        if self.card:
            self.card = {}
            backend.release_gpu_memory()

    def __getstate__(self):
        return dict(self.__dict__, card={})

    def depth(self, p):
        """The distance to the skin, negative under it."""
        return self._read(self.soft, p)

    def faces(self, p):
        """The distances to the part's own outside and to what the bars' depth is measured from, negative in it."""
        return self._read([self.own, self.deep], p)

    def normal(self, p):
        n = np.stack(self._read(self.slope, p, 1), axis=-1)
        return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)

    def onto(self, p, steps=3):
        p = np.array(p, dtype=np.float64)
        for _ in range(steps):
            p = p - self.depth(p)[..., None] * self.normal(p)
        return p

    def walls(self, p, reach, size=22.0):
        """The flat walls round the point p, a little under the skin: [(normal, offset)] of the planes nearer it than
        `reach` (k), the largest first; none that faces the other way than the skin over p (the other side of a web),
        none curved: a cylinder's normals are spread evenly, a flat face's are all one."""
        k = self.k
        near = np.array(self.tree.query_ball_point(p, size * k), dtype=int)
        near = near[::max(len(near) // 3000, 1)]
        if not len(near):
            return []
        v, n = self.v[near], self.normal(self.v[near])
        own = self.normal(self.onto(p[None]))[0]
        left, out = n @ own > -0.5, []
        while left.sum() > 0.02 * len(near):
            of = np.flatnonzero(left)
            some = of[::max(len(of) // 60, 1)]
            way = n[some[np.argmax((n[some] @ n[of].T > 0.9986).sum(axis=1))]]      # (3 degrees)
            same, around = left & (n @ way > 0.9986), left & (n @ way > 0.978)      # (12)
            left &= n @ way < 0.9      # (25)
            if same.sum() < 0.02 * len(near) or same.sum() < 0.6 * around.sum():
                continue
            way = n[same].mean(axis=0)
            way /= np.linalg.norm(way)
            at = float(np.median(v[same] @ way))
            if abs(at - float(p @ way)) <= reach * k:
                out.append((way, at))
        return out

    def corner(self, p, reach):
        """The point of the skin where the walls round p meet, those within `reach` (k): their corner, or the point of
        their edge nearest p; beside no edge the point over p."""
        walls = self.walls(p, reach)[:3]
        if len(walls) < 2:
            return self.onto(p[None])[0]
        A, b = np.array([w[0] for w in walls]), np.array([w[1] for w in walls])
        return self.onto((p + np.linalg.lstsq(A, b - A @ p, rcond=0.2)[0])[None], 6)[0]

    # curves on it
    def lay(self, path):
        """A line in the walls (points a step apart) laid on the skin: each point the one straight above it; where
        that jumps (two walls back to back, as near to either) from there on slid along with the line instead."""
        q = self.onto(path)
        gone, step = np.linalg.norm(np.diff(q, axis=0), axis=1), np.linalg.norm(np.diff(path, axis=0), axis=1)
        jump = np.flatnonzero(gone > 3.0 * step + 0.5 * WALL * self.k)
        if len(jump):
            for i in range(int(jump[0]) + 1, len(q)):
                q[i] = self.onto((q[i - 1] + path[i] - path[i - 1])[None])[0]
        return q

    def line(self, x, at, soft, rounds=30):
        """The fairest curve on the skin from the polyline `x` (points on it): its bending in the skin least, its
        ends held, the points `at` between them (joints) by springs `soft`. (points, the joints' numbers in them)."""
        h, most = STEP * self.k, 2.5 * self.k
        nodes, at = x[at], np.asarray(at)
        x = self.onto(x)
        for _ in range(rounds):
            x, at = _even(x, h, at)
            n = len(x)
            size = np.linalg.norm(np.diff(x, axis=0), axis=1).mean()
            along = np.gradient(x, axis=0)
            across = np.cross(self.normal(x), along)
            across /= np.linalg.norm(across, axis=1, keepdims=True) + 1e-9
            bend = (across[1:-1] * (x[2:] - 2 * x[1:-1] + x[:-2])).sum(axis=1) / size ** 2
            A = np.zeros((n - 2 + len(at) - 2, n))
            i = np.arange(n - 2)
            A[i, i], A[i, i + 1], A[i, i + 2] = 1 / size ** 2, -2 / size ** 2, 1 / size ** 2
            y = np.concatenate([-bend, np.zeros(len(at) - 2)])
            for j, q in enumerate(at[1:-1]):
                A[n - 2 + j, q] = soft[j]
                y[n - 2 + j] = soft[j] * float(across[q] @ (nodes[j + 1] - x[q]))
            move = np.zeros(n)
            move[1:-1] = np.linalg.lstsq(A[:, 1:-1], y, rcond=None)[0]
            most_ = float(np.abs(move).max())
            x = self.onto(x + (move * min(1.0, most / max(most_, 1e-9)))[:, None] * across)
            if most_ < 0.01 * self.k:
                break
        return _even(x, h, at)

    # outlines on it: values at its vertices, negative in the solid
    def contour(self, s, level=0.0):
        """The line where the values pass `level`, as dense points."""
        q = s[self.t] - level
        cut = (q.min(axis=1) < 0) & (q.max(axis=1) >= 0)
        q, t = q[cut], self.t[cut]
        if not len(q):
            return np.zeros((0, 3))
        ends = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            cross = (q[:, i] < 0) != (q[:, j] < 0)
            w = np.where(cross, q[:, i] / np.where(cross, q[:, i] - q[:, j], 1.0), np.nan)
            ends.append(self.v[t[:, i]] + w[:, None] * (self.v[t[:, j]] - self.v[t[:, i]]))
        ends = np.stack(ends, axis=1)
        order = np.argsort(np.isnan(ends[..., 0]), axis=1, kind="stable")
        ends = np.take_along_axis(ends, order[..., None], 1)[:, :2]
        w = np.linspace(0, 1, 5)[:-1]
        return (ends[:, None, 0] * (1 - w)[None, :, None] + ends[:, None, 1] * w[None, :, None]).reshape(-1, 3)

    def distance(self, s):
        """The distance from each vertex to the values' own outline, negative in the solid."""
        p = self.contour(s)
        if not len(p):
            return np.where(s < 0, -99.0, 99.0)
        d = cKDTree(p).query(self.v, workers=THREADS)[0]
        return np.where(s < 0, -d, d)

    def areas(self, on):
        """The connected areas of the vertices where `on`: (a number each, -1 elsewhere; how many)."""
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        e = np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]])
        e = e[on[e].all(axis=1)]
        label = connected_components(sp.coo_matrix((np.ones(len(e), dtype=bool), e.T), shape=(len(on),) * 2),
                                     directed=False)[1]
        numbers = np.unique(label[on])
        return np.where(on, np.searchsorted(numbers, label), -1), len(numbers)


def _even(x, h, at):
    """The polyline x at even steps of about h, with a point at each of its points `at`: (points, their numbers)."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
    out, numbers = [], [0]
    for i, j in zip(at, at[1:]):
        m = max(int(round((s[j] - s[i]) / h)), 2)
        out.append(s[i] + (s[j] - s[i]) * np.arange(m) / m)
        numbers.append(numbers[-1] + m)
    q = np.concatenate([*out, s[-1:]])
    return np.stack([np.interp(q, s, x[:, k]) for k in range(3)], axis=1), np.array(numbers)


# --- what is drawn on it ---------------------------------------------------------------------------------------
def holes(conditions):
    """(the holes the conditions act on, the conditions' other faces). The holes: the cylinders (`frame.geometry.
    _cylinder`) of their faces that are hollow, one each however its faces are split between conditions; the rest: a
    list of conditions with only those faces (for `topology.skin_body`). A hole is a dict: c, axis, r, z0, z1 (`_cylinder`),
    `held` (a support's), `faces` (its faces, as such conditions)."""
    from ..frame.geometry import _cylinder
    from ..frame.ground import _pieces
    found, rest = [], []
    for c in conditions:
        tri = np.asarray(c.triangles, dtype=np.float64).reshape(-1, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        tri = tri[np.linalg.norm(n, axis=1) > 1e-12]
        others = []
        for piece in _pieces(tri) if len(tri) else ():
            cyl = _cylinder(piece)
            hollow = False
            if cyl is not None and cyl["ring"]:
                mid = piece.mean(axis=1) - cyl["c"]
                n = np.cross(piece[:, 1] - piece[:, 0], piece[:, 2] - piece[:, 0])
                hollow = float((n * (mid - (mid @ cyl["axis"])[:, None] * cyl["axis"])).sum()) < 0
            if not hollow:
                others.append(piece)
                continue
            own = SimpleNamespace(triangles=piece, presses=c.presses)
            for h in found:
                off = cyl["c"] - h["c"]
                if (abs(h["r"] - cyl["r"]) < 0.05 and abs(h["axis"] @ cyl["axis"]) > 0.999
                        and np.linalg.norm(off - (off @ h["axis"]) * h["axis"]) < 0.05):
                    at = [float((cyl["c"] + z * cyl["axis"] - h["c"]) @ h["axis"]) for z in (cyl["z0"], cyl["z1"])]
                    if min(at) < h["z1"] + 0.5 and max(at) > h["z0"] - 0.5:      # (another half of it)
                        h["z0"], h["z1"] = min(h["z0"], *at), max(h["z1"], *at)
                        h["held"] = h["held"] or c.kind == "fixed"
                        h["faces"].append(own)
                        break
            else:
                found.append(dict(c=cyl["c"], axis=cyl["axis"], r=cyl["r"], z0=cyl["z0"], z1=cyl["z1"],
                                  held=c.kind == "fixed", faces=[own]))
        if others:
            rest.append(SimpleNamespace(triangles=np.concatenate(others), presses=c.presses))
    return found, rest


def contacts(space, keep, start, voxel):
    """Where a design space runs into a Keep body through a flat face: the walls go straight on there, as past their
    own ends (`outside`'s `ends`). `space`, `keep`: their distances on the samples."""
    out = []
    label, n = ndimage.label(keep < 0)
    if not n:
        return out
    grown = ndimage.maximum_filter(label, size=5)
    on = (space < 0) & (keep > 0.2 * voxel) & (keep < 1.5 * voxel)
    slope = np.gradient(keep, voxel)
    for one in range(1, n + 1):
        at = np.nonzero(on & (grown == one))
        if len(at[0]) < 12:
            continue
        ways = np.stack([g[at] for g in slope], axis=1)
        points = start + voxel * np.stack(at, axis=1)
        # (the web's own side faces may run on past the Keep body's: only the way most of it touches)
        size_, frame = np.linalg.eigh(ways.T @ ways)
        way = frame[:, -1]
        way = way if float((ways @ way).sum()) > 0 else -way
        flat = ways @ way > 0.95
        if flat.mean() < 0.5:
            continue
        points = points[flat] - keep[at][flat][:, None] * way
        level = np.median(points @ way)
        points = points[np.abs(points @ way - level) < voxel]
        middle = points.mean(axis=0)
        out.append((-way, middle + (level - middle @ way) * way, points.min(axis=0), points.max(axis=0)))
    return out


def eyes(skin, found, ring):
    """The rings to draw: where each hole's axis comes out of the skin at its own end (both, for a hole right through
    a hollow part): [dict(q: that point, axis: out of the part, r, ring, hole: its number, deep: how far the hole goes
    in from there)]."""
    out = []
    thick = WALL * skin.k
    for number, h in enumerate(found):
        mid = h["c"] + 0.5 * (h["z0"] + h["z1"]) * h["axis"]
        half = 0.5 * (h["z1"] - h["z0"])
        for way in (h["axis"], -h["axis"]):
            t = np.arange(0.0, half + h["r"] + 2.0 * thick, 0.25 * skin.k)
            d = skin.depth(mid + t[:, None] * way)
            i = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
            if not len(i):
                continue
            i = int(i[0])
            at = float(t[i] + (t[i + 1] - t[i]) * d[i] / (d[i] - d[i + 1]))
            if abs(at - half) > max(h["r"], 0.6 * thick) + 1.0:
                continue      # (the far wall's: this hole ends before it)
            out.append(dict(q=mid + at * way, axis=np.asarray(way, dtype=np.float64), r=float(h["r"]), ring=float(ring),
                            hole=number, deep=at + half, held=h["held"]))
    return out


def network(skin, net, rings, held):
    """The traced members (`bars.trace`) on the skin: (nodes, members, what is left out). Nodes: dict(q: the point,
    eye: which ring or None, set: whether it stays there). Members: dict(a, b: their nodes, line: points on the skin,
    section: mm2). A joint is laid on the skin straight above it, joints nearer than MERGE are one, a member ends at
    the ring of the hole it is held by, on the side it comes from, or runs on into the fixed body (`held(points)`:
    whether they lie in one) it is held by. Left out: the lengths of members deeper than the walls (an inner wall's)."""
    k, thick = skin.k, WALL * skin.k
    nodes = [dict(q=skin.onto(e["q"][None])[0], eye=i, set=True) for i, e in enumerate(rings)]
    free, members, inner = {}, [], 0.0
    for m in np.unique(net.branch):
        of = np.flatnonzero(net.branch == m)
        path = np.concatenate([net.a[of], net.b[of[-1:]]])
        long = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        t = np.linspace(0.0, long[-1], max(int(long[-1] / (STEP * k)), 4) + 1)
        path = np.stack([np.interp(t, long, path[:, i]) for i in range(3)], axis=1)
        outside_ = ~held(path)
        if outside_.any() and float(np.median(-skin.depth(path[outside_]))) > INNER * thick:
            inner += float(long[-1])
            continue
        section = float(np.median(net.section[of]))
        ends = [None, None]
        for which in (0, 1):      # an end by a hole's axis is that hole's ring's, the one on the side the member comes from
            line = path if which == 0 else path[::-1]
            for i, e in enumerate(rings):
                off = line[0] - e["q"]
                along = float(off @ e["axis"])
                if -e["deep"] - thick < along < 0.7 * thick and np.linalg.norm(off - along * e["axis"]) < e["r"] + 6.0 * k:
                    away = np.linalg.norm(line - e["q"] - ((line - e["q"]) @ e["axis"])[:, None] * e["axis"], axis=1)
                    j = min(int(np.argmax(away > e["r"] + 1.5 * e["ring"])) or len(line) - 1, len(line) - 1)
                    reach = float(np.linalg.norm(line[j] - e["q"]))
                    if ends[which] is None or reach < ends[which][0]:
                        ends[which] = (reach, i)
        if all(ends) and ends[0][1] == ends[1][1]:
            continue
        turned = ends[0] is not None and ends[1] is None      # (laid from its free end: nothing doubtful there)
        line = skin.lay(path[::-1] if turned else path)
        line = line[::-1] if turned else line
        number = []
        for which, i in ((0, 0), (1, -1)):
            if ends[which] is not None:
                number.append(ends[which][1])
                continue
            fixed_ = bool(held(path[i][None])[0])
            key = None if fixed_ else tuple(np.round(path[i], 2))
            if key is None or key not in free:
                # (a joint beside an edge of the part sits on it)
                nodes.append(dict(q=line[i].copy() if fixed_ else skin.corner(path[i], FOLD), eye=None, set=fixed_))
                if key is not None:
                    free[key] = len(nodes) - 1
                number.append(len(nodes) - 1)
            else:
                number.append(free[key])
        members.append(dict(a=number[0], b=number[1], line=line, section=section))
    # joints nearer each other than a bar and a bit are one
    to = list(range(len(nodes)))
    weight = np.ones(len(nodes))
    way = skin.normal(np.array([n["q"] for n in nodes])) if nodes else np.zeros((0, 3))
    while True:
        alive = [i for i, n in enumerate(nodes) if to[i] == i and not n["set"]]
        if len(alive) < 2:
            break
        q = np.array([nodes[i]["q"] for i in alive])
        d = np.linalg.norm(q[:, None] - q[None], axis=2)
        d[np.arange(len(q)), np.arange(len(q))] = np.inf
        d[way[alive] @ way[alive].T < -0.3] = np.inf      # (two walls back to back)
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        if d[i, j] >= MERGE * k:
            break
        i, j = alive[min(i, j)], alive[max(i, j)]
        nodes[i]["q"] = skin.onto(((weight[i] * nodes[i]["q"] + weight[j] * nodes[j]["q"]) / (weight[i] + weight[j]))[None])[0]
        weight[i] += weight[j]
        way[i] = skin.normal(nodes[i]["q"][None])[0]
        to = [i if t == j else t for t in to]
    pairs, out = {}, []
    for m in members:
        m["a"], m["b"] = to[m["a"]], to[m["b"]]
        if m["a"] == m["b"]:
            continue
        # its line to where its joints came to lie
        x = m["line"]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
        s = (s / max(s[-1], 1e-9))[:, None]
        m["line"] = skin.onto(x + (1 - s) * (nodes[m["a"]]["q"] - x[0]) + s * (nodes[m["b"]]["q"] - x[-1]))
        size = float(np.linalg.norm(np.diff(m["line"], axis=0), axis=1).sum())
        key = (min(m["a"], m["b"]), max(m["a"], m["b"]))
        for other in pairs.get(key, ()):      # (two of one length side by side between the same joints are one)
            if np.linalg.norm(other["line"][len(other["line"]) // 2] - m["line"][len(m["line"]) // 2]) < MERGE * k:
                other["section"] = max(other["section"], m["section"])
                break
        else:
            pairs.setdefault(key, []).append(m)
            m["length"] = size
            out.append(m)
    used = sorted({m[e] for m in out for e in "ab"} | {i for i, n in enumerate(nodes) if n["eye"] is not None})
    new = {o: i for i, o in enumerate(used)}
    for m in out:
        m["a"], m["b"] = new[m["a"]], new[m["b"]]
    return [nodes[i] for i in used], out, inner


def _chains(skin, nodes, members):
    """[(node numbers, member numbers, whether each member runs backwards)]: members that run on through a joint
    within TURN of straight are one curve, the straightest and heaviest pairs first."""
    way = {}
    for q, m in enumerate(members):
        x = skin.line(m["line"], [0, len(m["line"]) - 1], [], rounds=8)[0]
        m["line"] = x
        i = max(2, min(6, len(x) // 3))
        for e, d, at in (("a", x[i] - x[0], x[0]), ("b", x[-1 - i] - x[-1], x[-1])):
            n = skin.normal(at[None])[0]
            d = d - (d @ n) * n
            way[q, e] = d / max(float(np.linalg.norm(d)), 1e-9)
    unit = skin.k ** 2
    angle = lambda u, v: math.degrees(math.acos(min(max(float(-way[u] @ way[v]), -1.0), 1.0)))
    on = {}
    for i, n in enumerate(nodes):
        if n["set"]:
            continue
        ends = [(q, e) for q, m in enumerate(members) for e in "ab" if m[e] == i]
        pairs = sorted((angle(u, v) - 0.4 * min(members[u[0]]["section"], members[v[0]]["section"]) / unit, u, v)
                       for j, u in enumerate(ends) for v in ends[j + 1:])
        for _, u, v in pairs:
            if angle(u, v) < TURN and u not in on and v not in on:
                on[u], on[v] = v, u
    out, left = [], set(range(len(members)))
    while left:
        q, e = min(left), "a"
        seen = {q}
        while (q, e) in on and on[q, e][0] not in seen:      # (back to the curve's start)
            q, f = on[q, e]
            e = "b" if f == "a" else "a"
            seen.add(q)
        joints, parts, back = [members[q][e]], [], []
        while True:
            o = "b" if e == "a" else "a"
            parts.append(q)
            back.append(e == "b")
            left.discard(q)
            joints.append(members[q][o])
            if (q, o) not in on or on[q, o][0] not in left:
                break
            q, e = on[q, o]
        out.append((joints, parts, back))
    return out


def layout(skin, nodes, members, rings, cancel=None):
    """Every curve with its half widths, [(points, half widths)]: the heaviest first, each moving the joints it runs
    through, which then stay for the others. Members get `points`, their part of it."""
    k = skin.k
    strips = []
    for n in nodes:
        n["placed"] = n["set"]
    curves = _chains(skin, nodes, members)
    weight = lambda c: sum(members[m]["section"] * len(members[m]["line"]) for m in c[1])
    for joints, parts, back in sorted(curves, key=weight, reverse=True):
        if cancel is not None:
            cancel()
        x, at = [], [0]
        for i, (m, turned) in enumerate(zip(parts, back)):
            line = members[m]["line"][::-1] if turned else members[m]["line"]
            line = line.copy()
            # (from and to where its joints lie now)
            s = np.linspace(0.0, 1.0, len(line))[:, None]
            line += (1 - s) * (nodes[joints[i]]["q"] - line[0]) + s * (nodes[joints[i + 1]]["q"] - line[-1])
            x.append(line[:-1] if i + 1 < len(parts) else line)
            at.append(at[-1] + len(line) - 1)
        soft = [(PIN_SET if nodes[i]["placed"] else PIN) / k ** 2 for i in joints[1:-1]]
        x, at = skin.line(np.concatenate(x), at, soft)
        for i, j in zip(joints, at):
            if not nodes[i]["placed"]:
                nodes[i]["q"], nodes[i]["placed"] = x[j].copy(), True
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
        each = max(s[-1] / (len(x) - 1), 1e-6)
        w = np.zeros(len(x))
        for m, i, j in zip(parts, at, at[1:]):
            w[i:j + 1] = members[m]["width"]
            members[m]["points"] = x[i:j + 1]
        w = ndimage.gaussian_filter1d(w, BLEND * k / each, mode="nearest")
        for first, i, m in ((True, joints[0], parts[0]), (False, joints[-1], parts[-1])):
            if nodes[i]["eye"] is None:
                continue
            e = rings[nodes[i]["eye"]]
            r = e["r"] + e["ring"]
            # (widened from the ring to the edge it turns over, or to the first joint, where that is near)
            over = np.flatnonzero(skin.normal(x) @ e["axis"] < 0.75)
            j = min([at[1], *over[:1]]) if first else max([at[-2], *over[-1:]])
            long = s[j] if first else s[-1] - s[j]
            much = min(max((members[m]["width"] / k - LUG[0]) / LUG[1], 0.0), 1.0)
            if long < SHORT * r and much > 0:
                d = s if first else s[-1] - s
                w = np.where(d < long, np.maximum(w, w[j] + much * (2 * r - w[j]) * (1 - d / max(long, 1e-9))), w)
        w = ndimage.gaussian_filter1d(w, 1.5 * k / each, mode="nearest")
        strips.append((x, 0.5 * w))
    return strips


def outline(skin, strips, rings):
    """The solid's outline: (its distance at the skin's vertices, negative in the solid; [(points of the rolling
    ball's middles, its radius)], from which it is worked out exactly near the outline). The strips and the rings,
    openings too small filled, every opening's corners arcs."""
    k = skin.k
    step = 0.2 * k
    s = np.full(len(skin.v), 99.0)
    for x, w in strips:
        long = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
        t = np.linspace(0.0, long[-1], int(long[-1] / step) + 2)
        x, w = CubicSpline(long, x)(t), np.interp(t, long, w)
        size = t[1] - t[0]
        a = np.gradient(w, size)
        c = np.sqrt(1 - np.clip(a, -0.7, 0.7) ** 2)      # (the hull of its discs: a taper's sides are tangents to them)
        d, i = cKDTree(x).query(skin.v, workers=THREADS, distance_upper_bound=30.0 * k)
        ok = np.isfinite(d)
        i, d = i[ok], d[ok]
        run = i * size + np.where(np.abs(a[i]) > 0.05, a[i], 0.0) / c[i] * d
        past = (run < 0) | (run > (len(x) - 1) * size)
        s[ok] = np.minimum(s[ok], np.where((i == 0) | (i == len(x) - 1), d - w[i], np.where(past, 99.0, d * c[i] - w[i])))
    for e in rings:
        off = skin.v - e["q"]
        along = off @ e["axis"]
        d = np.linalg.norm(off - along[:, None] * e["axis"], axis=1) - e["r"] - e["ring"]
        s = np.where(np.abs(along) < 1.5 * WALL * k, np.minimum(s, d), s)
    s = skin.distance(s)
    _fill_slits(skin, s)
    s = skin.distance(s)
    label, n = skin.areas(s > 0)
    big = [float(s[label == i].max()) for i in range(n)]
    radius = np.array([max(round(min(BEND * k, OPEN * b) * 4) / 4, 0.25) for b in big])
    middles, best = [], np.full(len(s), 99.0)
    for r in np.unique(radius):      # the biggest disc that rolls round each opening: its corners' radius
        mine = np.isin(label, np.flatnonzero(radius == r))
        p = skin.contour(np.where(mine, s, -np.abs(s)), r)
        if not len(p):
            continue
        d = cKDTree(p).query(skin.v, workers=THREADS)[0]
        middles.append((p, float(r)))
        best = np.minimum(best, np.where(mine & (s >= r), -d, d) - r)
    return -best, middles, sorted(zip(big, radius.tolist()), reverse=True)


def _fill_slits(skin, s):
    """Openings with an inscribed radius under OPEN_LEAST made solid, in `s` (the vertices' distance from the solid).
    What counts is what shows of the skin: behind Keep's edge the openings run into each other, and one that is half
    behind it is a slit under it. One at Keep must also hold the fillet to it (`skin.join`, JOIN_LEAST of it), which
    else closes it but for a crescent. Filled a little on behind the edge, so that no rim is left there."""
    k = skin.k
    label, n = skin.areas((s > 0) & skin.shown)
    room, on, behind = s.copy(), label >= 0, np.flatnonzero(~skin.shown)
    if len(behind) and on.any():
        room[on] = np.minimum(s[on], cKDTree(skin.v[behind]).query(skin.v[on], workers=THREADS)[0])
    keep = cKDTree(skin.v[skin.in_keep]) if skin.join > 0 and skin.in_keep.any() else None
    for i in range(n):
        mine = label == i
        least = OPEN_LEAST * k
        if keep is not None and keep.query(skin.v[mine], workers=THREADS)[0].min() < 3 * skin.voxel:
            least = max(least, JOIN_LEAST * skin.join)
        if room[mine].max() >= least:
            continue
        s[mine] = -0.5 * k
        if len(behind):
            near = cKDTree(skin.v[mine]).query(skin.v[behind], workers=THREADS, distance_upper_bound=SLIT_PAST * k)[0]
            past = behind[np.isfinite(near)]
            s[past] = np.minimum(s[past], -0.5 * k)


def _rounded_and(a, b, r):
    """a and b both, the edge between them an arc of r."""
    return np.minimum(np.maximum(a, b) + r, 0) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) - r


def _rim(a, b, size, chamfer):
    """a and b both, the edge between them rounded by `size` or cut flat through the lines where that arc would touch
    (its two edges broken a little: sharp ones alias on the samples)."""
    if not chamfer:
        return _rounded_and(a, b, size)
    flat, soft = (a + b + size) * math.sqrt(0.5), 0.3 * size
    return np.maximum(_rounded_and(a, flat, soft), _rounded_and(b, flat, soft))


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def _near_solid(skin, depth, s, axes, rings, stride=4):
    """Which samples (`depth`: under the skin) can lie in what the outline `s` covers, or within 3 k of it: those no
    farther from a vertex in it than from the skin itself and a bit (told for blocks of samples)."""
    k = skin.k
    few = [a[::stride] for a in axes]
    X = np.stack(np.meshgrid(*few, indexing="ij"), axis=-1)
    size = stride * (axes[0][1] - axes[0][0])
    d = cKDTree(skin.v[s < 0.5 * k]).query(X.reshape(-1, 3), workers=THREADS)[0].reshape(X.shape[:3])
    near = d < np.abs(depth[::stride, ::stride, ::stride]) + 3.0 * k + 1.8 * size
    for e in rings:
        off = X - e["q"]
        along = off @ e["axis"]
        near |= (np.abs(along) < 2.0 * WALL * k) & (np.linalg.norm(off - along[..., None] * e["axis"], axis=-1)
                                                    < e["r"] + e["ring"] + AXIS * k + size)
    for axis in range(3):
        near = np.repeat(near, stride, axis=axis)
        near = np.take(near, np.arange(depth.shape[axis]), axis=axis)
    return near


def _far_out(f, voxel, known, stride=3):
    """The values `f`, right to `known` mm outside the solid, made distances all the way out, in place: a fillet to a
    boss or to Keep reads them well away from the surface (stopped at a value, they swelled Keep all round). On every
    third sample: how far the surface point is that the nearest sample within `known` leads to."""
    few = f[::stride, ::stride, ::stride]
    beyond = few > known
    if not beyond.any() or beyond.all() or min(few.shape) < 3:
        return
    near = tuple(ndimage.distance_transform_edt(beyond, return_distances=False, return_indices=True))
    slope = np.gradient(few)
    long = np.maximum(np.sqrt(sum(g * g for g in slope)), 1e-9)
    way = np.zeros(few.shape, dtype=np.float32)
    for i in range(3):
        here = np.arange(few.shape[i], dtype=np.float32).reshape([-1 if j == i else 1 for j in range(3)])
        way += (stride * voxel * (here - near[i]) + (few * slope[i] / long)[near]) ** 2
    far = ndimage.gaussian_filter(np.where(beyond, np.sqrt(way), few).astype(np.float32), 0.7)
    del near, way, slope, long
    for axis in range(1, 3):      # (linear between them, one axis at a time)
        far = _between(far, stride, f.shape[axis], axis)

    def slab(i):
        at = min(i / stride, far.shape[0] - 1.0)
        low = min(int(at), max(far.shape[0] - 2, 0))
        part = far[low] + (at - low) * (far[min(low + 1, far.shape[0] - 1)] - far[low])
        t = np.clip((f[i] / known - 0.7) / 0.3, 0, 1)
        f[i] += t * t * (3 - 2 * t) * (part - f[i])
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(slab, range(f.shape[0])))


def _between(values, stride, count, axis):
    """Every sample along an axis from every `stride`-th, linearly (the last one's value past it)."""
    at = np.minimum(np.arange(count) / stride, values.shape[axis] - 1.0).astype(np.float32)
    low = np.minimum(at.astype(np.int64), max(values.shape[axis] - 2, 0))
    a = np.take(values, low, axis=axis)
    b = np.take(values, np.minimum(low + 1, values.shape[axis] - 1), axis=axis)
    return a + (at - low).astype(np.float32).reshape([-1 if i == axis else 1 for i in range(3)]) * (b - a)


def solid(skin, strips, rings, box, rim=0.0, chamfer=False, voxel=0.0, cancel=None):
    """The part: (values, negative inside; the first sample; the voxel; its openings: (inscribed radius, corner
    radius)). What lies under the outline as deep as the walls, its edges arcs of `rim` mm (0: RIM) or, `chamfer`, flat
    cuts. Its ends and its holes are the design space's own to cut, but the eyes' rims are broken here."""
    k = skin.k
    step = cancel if cancel is not None else (lambda: None)
    rim = max(float(rim) if rim > 0 else RIM * k, RIM_LEAST)
    lo, hi = (np.asarray(b, dtype=np.float64) for b in box)
    voxel = max(float(voxel) if voxel > 0 else BODY_VOXEL * k, float(np.prod(hi - lo + 4 * k) / BODY_MOST) ** (1.0 / 3.0))
    start = lo - 4.13 * voxel
    shape = tuple(int(math.ceil(e / voxel)) + 9 for e in hi - lo)
    s, middles, openings = outline(skin, strips, rings)
    step()
    f = np.full(int(np.prod(shape)), 5.0 * k, dtype=np.float32)
    # the samples under the skin, as deep as anything goes
    axes = [start[i] + voxel * np.arange(shape[i]) for i in range(3)]
    at = [((axes[i] - skin.start[i]) / skin.voxel) for i in range(3)]
    rough = _threads(lambda i: ndimage.map_coordinates(
        skin.deep, np.stack(np.meshgrid(at[0][i], at[1], at[2], indexing="ij"), axis=0).reshape(3, -1), order=1,
        prefilter=False, mode="nearest"), np.arange(shape[0]), chunk=8)
    keep = (rough > -1.35 * WALL * k) & (rough < 4.5 * k)
    keep = keep.reshape(shape) & _near_solid(skin, rough.reshape(shape), s, axes, rings)
    on = np.flatnonzero(keep)
    del rough, keep
    i = np.unravel_index(on, shape)
    X = np.stack([axes[a][i[a]] for a in range(3)], axis=1)
    del i
    step()
    top, under = skin.faces(X)
    q = skin.onto(X, 2)
    step()
    # round an eye straight in along its axis
    eye, bore = np.full(len(X), 99.0, dtype=np.float32), np.full(len(X), -99.0, dtype=np.float32)
    through = np.zeros(len(X), dtype=np.float32)      # (how deep the solid goes round an eye that meets its hole's other)
    for e in rings:
        most = e["r"] + e["ring"] + max(AXIS, RAMP) * k
        reach = math.hypot(most, 2.0 * WALL * k)
        a, b = np.searchsorted(X[:, 0], (e["q"][0] - reach, e["q"][0] + reach))      # (the samples go along x)
        of = a + np.flatnonzero((np.abs(X[a:b, 1:] - e["q"][1:]) < reach).all(axis=1))
        off = X[of] - e["q"]
        along = off @ e["axis"]
        rho = np.sqrt(np.maximum((off * off).sum(axis=1) - along * along, 0.0))
        side = (along > -2.0 * WALL * k) & (along < WALL * k) & (rho < most)
        of, along, rho = of[side], along[side], rho[side]
        d = rho - e["r"] - e["ring"]
        half = float(e.get("half", 0.0))
        near = np.flatnonzero((d < AXIS * k) & ((along > -half) if half > 0 else True))
        if len(near):
            a = X[of[near]] - along[near][:, None] * e["axis"]
            for _ in range(6):
                a = a - (skin.depth(a) / np.maximum(skin.normal(a) @ e["axis"], 0.35))[:, None] * e["axis"]
            h = _smooth(1 - np.clip(d[near] / (AXIS * k), 0, 1))[:, None]
            h[np.abs(skin.depth(a)) > 0.3 * k] = 0
            # (no deeper than the eye's own wall: past it lies another one, beside the eye, with its own outline. From
            # the skin or the eye's own plane, whichever is less: beside an inside corner the skin rises off the part)
            past = np.minimum((a - X[of[near]]) @ e["axis"], -along[near]) / (WALL * k) - EYE_PAST[0]
            if half <= 0:
                h *= 1 - _smooth(np.clip(past / (EYE_PAST[1] - EYE_PAST[0]), 0, 1))[:, None]
            q[of[near]] = skin.onto(h * a + (1 - h) * q[of[near]], 2)
        if half > 0:      # (to its middle and a bit, sloping down to the bars' depth beside it)
            goes = half + 0.05 * WALL * k
            through[of] = np.maximum(through[of], goes + (DEEP * k - goes) * _smooth(d / (RAMP * k)))
        eye[of] = np.minimum(eye[of], d)
        bore[of] = np.maximum(bore[of], e["r"] - rho)
    step()
    d = s[skin.tree.query(q, workers=THREADS)[1]].copy()
    close = np.flatnonzero(np.abs(d) < 4.0 * k)
    best = np.full(len(close), 99.0)
    for p, r in middles:
        best = np.minimum(best, cKDTree(p).query(q[close], workers=THREADS, distance_upper_bound=r + 4.5 * k)[0] - r)
    d[close] = np.where(d[close] > 0.6 * k, np.maximum(d[close], 0.3 * k), -best)      # (well inside an opening its own value does)
    step()
    deep = np.maximum((EYE_DEEP + (DEEP - EYE_DEEP) * _smooth(eye / (RAMP * k))) * k, through)
    top = top + INSET * k      # (level with the design space's faces it would touch them all over, a hair in and out)
    g = np.maximum(_rounded_and(_rim(d, top, rim, chamfer), -under - deep, RIM_INNER * rim),
                   _rounded_and(bore, np.maximum(top, -under - deep), RIM_BORE * rim))
    f[on] = g
    f = f.reshape(shape)
    f = ndimage.gaussian_filter(f, SMOOTH * k / voxel)
    step()
    _far_out(f, voxel, KNOWN * k)
    f[f == 0] = 1e-5
    return f, start, voxel, openings


# --- the whole part ----------------------------------------------------------------------------------------------
class Drawing:
    """A part's members, laid on its skin once and drawn at any widths. `meshes`: the design space's CAD bodies, `net`:
    its traced members (`bars.trace`), `held(points)`: whether points lie in a fixed body (bosses, Keep), `thick`: the
    walls (0: measured), `least`: the thinnest member, mm, `ring`: the rings' width, `keep`: the Keep body or None.
    Raises Unfit when the part has no walls to fold round."""

    def __init__(self, meshes, net, conditions, held, thick=0.0, least=0.0, ring=0.0, keep=None, cancel=None):
        import trimesh
        from .. import fields as F
        found = [outside(m) for m in meshes]
        thick = float(thick) if thick > 0 else max(o.thick for o in found)
        if thick <= 0:
            raise Unfit("the design space is solid: Joints folded draws the bars as one sheet folded round thin walls. "
                        "Type the Walls' thickness, or use a hollow CAD body")
        body, low, high = None, [], []
        for o in found:
            of = np.unique(o.triangles)
            one = F.body_from_mesh(trimesh.Trimesh(o.vertices[of], np.searchsorted(of, o.triangles), process=False),
                                   3.0 * thick / WALL)
            body = one if body is None else F.union(body, one)
            low.append(o.vertices[of].min(axis=0))
            high.append(o.vertices[of].max(axis=0))
        self.box = np.min(low, axis=0), np.max(high, axis=0)
        self.skin = skin = Skin(body, self.box, [e for o in found for e in o.ends], thick, keep, cancel)
        self.thick, self.least = thick, float(least)
        every, rest = holes(conditions)
        self.rings = eyes(skin, every, max(float(ring), 0.5 * thick, self.least))
        self.ringed = np.isin(np.arange(len(every)), [e["hole"] for e in self.rings])
        self.rest = left_over(every, rest, self.ringed)
        sleeves = []
        for number, h in enumerate(every):
            if self.ringed[number] and h["z1"] - h["z0"] > 1.5 * thick:      # (on through the hollow: a tube between its eyes)
                ends = [h["c"] + z * h["axis"] for z in (h["z0"], h["z1"])]
                own = [j for j, e in enumerate(self.rings) if e["hole"] == number]
                for e in (self.rings[j] for j in own):
                    i = int(np.argmin([np.linalg.norm(p - e["q"]) for p in ends]))
                    ends[i] = e["q"] - 0.4 * thick * e["axis"]
                between = float(np.linalg.norm(ends[1] - ends[0])) - 0.6 * thick * len(own)
                drum = len(own) > 1 and between < DRUM * thick
                if drum:
                    middle = 0.5 * float(np.linalg.norm(self.rings[own[0]]["q"] - self.rings[own[1]]["q"]))
                    for j in own:
                        self.rings[j]["half"] = middle
                sleeves.append((np.concatenate([*ends, h["axis"], [h["r"]]]), own, drum))
        self._sleeves = sleeves

        def in_ring(points):
            inside = held(points)
            for e in self.rings:
                off = points - e["q"]
                along = off @ e["axis"]
                inside |= (np.linalg.norm(off - along[:, None] * e["axis"], axis=1) < e["r"] + e["ring"]) & (
                    np.abs(along) < e["deep"] + thick)
            return inside
        self.nodes, self.members, self.inner = network(skin, net, self.rings, in_ring)
        self.section = np.array([m["section"] for m in self.members])
        self.length = np.array([m["length"] for m in self.members])
        if not self.members:
            raise Unfit("no members on its walls")

    def widths(self, size=0.0):
        """The members' and rings' widths before any sizing: `size` for every bar, or as the optimizer's members."""
        deep = DEEP * self.skin.k
        w = np.full(len(self.members), float(size)) if size > 0 else np.clip(self.section / deep, self.least,
                                                                              WIDEST * self.thick)
        return w, np.array([e["ring"] for e in self.rings])

    def sleeves(self, g):
        """The holes that run on through the hollow, a row each: two ends, axis, radius, the wall of the tube between
        its rings (0: those are one, `DRUM`), the room round it that the hollow must leave alone (`tubes`)."""
        rows = [(*row, 0.0 if drum else SLEEVE * min(float(g[j]) for j in own),
                 row[9] + (max(float(g[j]) for j in own) + RAMP * self.skin.k if drum else 1.1 * float(np.max(g[own]))))
                for row, own, drum in self._sleeves]
        return np.array(rows, dtype=np.float64).reshape(-1, 12)

    def layout(self, w, g, cancel=None):
        """(the strips, the rings, the members with their `points`) at these widths."""
        members = [dict(m, width=float(x)) for m, x in zip(self.members, w)]
        rings = [dict(e, ring=float(x)) for e, x in zip(self.rings, g)]
        for _, own, drum in self._sleeves:
            for j in own if drum else ():      # (one ring: as wide on both sides)
                rings[j]["ring"] = max(float(g[i]) for i in own)
        return layout(self.skin, [dict(n) for n in self.nodes], members, rings, cancel), rings, members

    def draw(self, w, g, rim=0.0, chamfer=False, voxel=0.0, cancel=None):
        """`solid` at these widths; a namespace: values, start, voxel, openings, members, rings."""
        strips, rings, members = self.layout(w, g, cancel)
        thin = min([float(np.min(w)), *[float(x) for x in g]])
        rim = min(float(rim) if rim > 0 else RIM * self.skin.k, 0.35 * thin)
        f, start, voxel, openings = solid(self.skin, strips, rings, self.box, rim, chamfer, voxel, cancel)
        self.skin.release()
        return SimpleNamespace(values=f, start=start, voxel=voxel, openings=openings, members=members, rings=rings)


def left_over(every, rest, ringed):
    """The conditions' faces without a ring round them (`holes`' two lists, `ringed`: which holes have one): those are
    bosses as ever, in Keep or deep inside the part."""
    return [*rest, *[c for h, on in zip(every, ringed) if not on for c in h["faces"]]]


def packed(drawing, drawn, w, g):
    """A finished drawing (`Drawing.draw`) as one array for the SSD cache: `unpacked`'s."""
    told = np.concatenate([drawn.start, [drawn.voxel, len(w), np.min(w), np.max(w), drawing.skin.k],
                           drawn.values.shape, [len(drawing.ringed)], drawing.ringed,
                           drawing.sleeves(g).ravel()]).astype(np.float64)
    return np.concatenate([np.array([len(told)], dtype=np.float32), told.view(np.float32), drawn.values.ravel()])


def unpacked(array):
    """What `_result` needs of a drawing kept by `packed`: `values`, `start`, `voxel`, `bars`, `width` (thinnest,
    widest), `k`, `ringed`, `sleeves`."""
    end = 1 + 2 * int(array[0])
    told = np.array(array[1:end]).view(np.float64)
    n = int(told[11])
    return SimpleNamespace(values=array[end:].reshape(told[8:11].astype(int)), start=told[:3], voxel=float(told[3]),
                           bars=int(told[4]), width=(float(told[5]), float(told[6])), k=float(told[7]),
                           ringed=told[12:12 + n] > 0, sleeves=told[12 + n:].reshape(-1, 12))


def tubes(sleeves):
    """The walls of holes that run on through the hollow (`Drawing.sleeves`), a little thinner than the rings they
    stand between, and the room round them, which the hollow must leave alone (cut along a ring's own side it left a
    wavy seam there): two bodies, each None without any."""
    from .. import fields as F
    walls, room = None, None
    for row in np.asarray(sleeves).reshape(-1, 12):
        a, b, axis, r, wall = row[:3], row[3:6], row[6:9], row[9], row[10]
        if wall > 0:
            one = _tube(a, b, axis, r, wall, SLEEVE_RIM * wall)
            walls = one if walls is None else F.union(walls, one)
        one = _tube(a, b, axis, 0.0, row[11])
        room = one if room is None else F.union(room, one)
    return walls, room


def _tube(a, b, axis, r, wall, rim=0.0):
    """A tube of inner radius r (0: a solid rod) from a to b, flat ends, their edges arcs of `rim`, exact inside and
    beside it."""
    from ..fields import Field, _digest
    a, b, n = (np.asarray(p, dtype=np.float64) for p in (a, b, axis))
    if float((b - a) @ n) < 0:
        n = -n
    middle, half, mean = 0.5 * (a + b), 0.5 * float((b - a) @ n), float(r) + 0.5 * float(wall)
    spread = np.sqrt(np.maximum(1.0 - n ** 2, 0.0)) * (r + wall) + np.abs(n) * half

    def fn(ctx):
        xp = ctx.xp
        off = [ctx.axis(i) - middle[i] for i in range(3)]
        along = sum(off[i] * n[i] for i in range(3))
        rho = xp.sqrt(xp.maximum(sum(o * o for o in off) - along * along, 0))
        x = (xp.abs(rho - mean) - 0.5 * wall if r > 0 else rho - wall) + rim
        y = xp.abs(along) - half + rim
        return xp.minimum(xp.maximum(x, y), 0) + xp.sqrt(xp.maximum(x, 0) ** 2 + xp.maximum(y, 0) ** 2) - rim
    return Field(fn, _digest("tube", tuple(middle), tuple(n), half, mean, float(wall), float(rim)), "tube",
                 (middle - spread, middle + spread))


# --- how wide the bars are -----------------------------------------------------------------------------------------
def sized_out(state, rounds):
    """Whether a state of `sized` (or None) has nothing left to do: its rounds are run, or its widths have settled."""
    return state is not None and (len(state["w"]) >= rounds or bool(state["settled"]))


def sized(drawing, check, grams, density, rounds, saved=None, save=None, log=None, cancel=None):
    """The members' and rings' widths from the part's own stress, at the mass `grams`: every round draws the part,
    analyses it (`check(widths, rings, round)` -> (mass g, safety factor, deflection mm, stress(points), the drawing), or
    None) and grows what is stressed over the middle of all members, and thins what is under it (97th percentile of a
    member's surface, ^GROW, at most GROW_MOST a round). Bars as deep as the walls can weigh more than `grams` even at
    their thinnest: then the mass is ROOM x that, so that they still can differ (and at most 1 / ROOM of their widest).
    Stress alone wanders (a bar thinned here loads another): the round kept is the safest and stiffest near the asked
    mass. `saved`: a state to go on from, `save(state)`: after every round. Returns the state: `w`, `g` (a row per round), `history` (mass, safety factor, deflection), `best`,
    `next_w`, `next_g`, `mass` (the one asked in the end), `settled` (the next round would change no width by STILL)."""
    k, thick = drawing.skin.k, drawing.thick
    low, high = max(drawing.least, 0.5 * thick), WIDEST * thick
    least, most = max(drawing.least, 0.45 * thick), max(RING_MOST * thick, 1.05 * max(drawing.least, 0.45 * thick))
    if saved is None:
        w, g = drawing.widths()
        w = np.clip(w, low, high)
        saved = dict(w=np.zeros((0, len(w))), g=np.zeros((0, len(g))), history=np.zeros((0, 3)), next_w=w, next_g=g,
                     best=np.array(-1), mass=np.array(0.0), settled=np.array(False))
    state = {key: np.asarray(value) for key, value in saved.items()}
    round_ = np.array([e["r"] for e in drawing.rings])

    def volume(w, g):
        bars = float((w * drawing.length).sum()) * 0.85 * DEEP * k
        return bars + float((math.pi * ((round_ + g) ** 2 - round_ ** 2)).sum()) * WALL * k
    while not sized_out(state, rounds):
        if cancel is not None:
            cancel()
        w, g = state["next_w"], state["next_g"]
        got = check(w, g, len(state["w"]))
        if got is None:
            break
        mass, safety, deflection, stress, drawn = got
        state["w"], state["g"] = np.vstack([state["w"], w]), np.vstack([state["g"], g])
        state["history"] = np.vstack([state["history"], [mass, safety, deflection]])
        history = state["history"]
        if not float(state["mass"]) > 0:
            thinnest, widest = (mass + density / 1000.0 * (volume(np.full(len(w), a), np.full(len(g), b)) - volume(w, g))
                                for a, b in ((low, least), (high, most)))
            state["mass"] = np.array(max(min(float(grams), widest / ROOM), ROOM * thinnest))
        want = float(state["mass"])
        off = np.abs(history[:, 0] / want - 1)
        score = np.where(off <= off.min() + 0.04, history[:, 1] ** 2 / np.maximum(history[:, 2], 1e-9), -1.0)
        state["best"] = np.array(int(np.argmax(score)))
        if log is not None:
            log(f"sizing the bars, round {len(history)} of {rounds}: {mass:.4g} g, safety factor {safety:.3g}, "
                f"deflection {deflection:.3g} mm")
        # the stress on each member's and ring's own surface
        at = np.argwhere((drawn.values < 0) & (drawn.values > -1.3 * drawn.voxel))
        at = at[::max(len(at) // 400_000, 1)]
        x = drawn.start + drawn.voxel * at
        value = np.asarray(stress(x), dtype=np.float64)
        d = [cKDTree(m["points"]).query(x, workers=THREADS)[0] - 0.5 * m["width"] for m in drawn.members]
        far = np.ones(len(x), dtype=bool)
        for e in drawn.rings:
            off_ = x - e["q"]
            along = off_ @ e["axis"]
            rho = np.linalg.norm(off_ - along[:, None] * e["axis"], axis=1)
            by = (np.abs(along) < 1.3 * thick) & (rho < e["r"] + e["ring"] + 0.06 * thick)
            d.append(np.where(by, -99.0, 99.0))
            if e["held"]:      # (a fully held face's own peak is the model's, not the part's)
                far &= ~((np.abs(along) < 1.3 * thick) & (rho < e["r"] + 0.2 * thick))
        own = np.argmin(d, axis=0)
        top = np.array([np.percentile(value[on], 97) if (on := (own == i) & far).sum() > 20 else 0.0
                        for i in range(len(d))])
        if not (top > 0).any():
            break
        middle = math.exp(float(np.mean(np.log(np.maximum(top[top > 0], 1e-6)))))
        grow = np.where(top > 0, np.clip((np.maximum(top, 1e-6) / middle) ** GROW, *GROW_MOST), 1.0)

        def scaled(c):
            return np.clip(w * grow[:len(w)] * c, low, high), np.clip(g * grow[len(w):] * c, least, most)
        room = volume(w, g) + (want - mass) / density * 1000.0
        a, b = 0.3, 3.0
        for _ in range(40):
            c = 0.5 * (a + b)
            a, b = (c, b) if volume(*scaled(c)) < room else (a, c)
        state["next_w"], state["next_g"] = scaled(c)
        state["settled"] = np.array(max(np.abs(state["next_w"] / w - 1).max(initial=0.0),
                                        np.abs(state["next_g"] / g - 1).max(initial=0.0)) < STILL)
        if save is not None:
            save(state)
    return state
