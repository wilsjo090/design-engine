"""Relief Pattern: a design (engine/designs.py) laid on picked CAD faces: the faces moved out or in by its height
(engine/offset_faces.py, sides straight, so it runs clean up to a frame around them), the through holes between
its strands, and the design as a 0..1 field for other nodes.

Each face (or sheet of faces joined smoothly) gets the 2D frame the hole patterns use (holes._frames,
holes._face_holes(chart=True)): Join Faces, Align, Angle and Offset work alike, and a whole number of cells fits
round a face that closes. The frame is kept as the cell coordinates of every triangle's corners. A sample takes
the coordinates of its closest point on the faces, so a design follows a curved face exactly, without the seams
that cells drawn each in a plane of its own would have, and it is a pure function of position (blocks and whole
grids give the same values).

The gaps are cut the same way: a sample's coordinates say how far it is from the nearest gap's outline
sideways, the distance from the faces how deep in the wall it lies. They follow the faces' normals through the
wall and end `margin` from the faces' border, cut off there ("cut"), or only whole ones are made ("whole": straight
holes, as Hole Pattern's).
"""
import copy
import math

import numpy as np
from scipy.spatial import cKDTree

from . import designs as D
from . import holes as H
from . import offset_faces as OF
from .facemask import nearest_on_grid
from .fields import Field, _digest, mesh_fingerprint
from .shared import Shared

VERSION = 2             # raise it when a design's heights or the way they are laid out change
CHUNK = 500_000         # samples per pass
PIECE = 16_384          # samples a design is worked out for at once on the CPU: they fit its cache (2-4 x faster)
SHEETS = 8              # random designs differ from face to face; after this many the patterns come back
ON_BORDER = 1e-4        # mm: closest points this near the border may belong to either face there
FAR = np.float32(1e4)
NEAR_GAP = 1.0          # mm: farther than this beside a gap its distance is only the one to its outline
WALL_SAMPLES = 40_000   # rays that measure the wall behind the faces, at most


class Chart:
    """The design's coordinates on the chosen faces of one body: `row` = per triangle its row in `xy` (-1: not
    chosen), `xy` (k, 3, 2) = its corners in Spacings, `wrap` (k, 2) = Spacings after which its face closes around
    (0: it does not), `sheet` (k,) = which face or sheet of faces it is on (each has a frame of its own). `lines`:
    what to tell the user."""

    def __init__(self, mesh, chosen, design, spacing, align="as in CAD", angle=0.0, offset=(0.0, 0.0),
                 join="tangent", check=None):
        if spacing <= 0:
            raise H.HoleError("Spacing must be greater than 0")
        if align not in H.ALIGN:
            raise H.HoleError(f"align must be one of {', '.join(H.ALIGN)}")
        if join not in H.JOIN_FACES:
            raise H.HoleError(f"Join Faces must be one of {', '.join(H.JOIN_FACES)}")
        ids = np.asarray(mesh.face_attributes.get("cad_face", []))
        uv = mesh.face_attributes.get("cad_uv")
        if uv is None or len(ids) != len(mesh.faces) or len(uv) != len(mesh.faces):
            raise H.HoleError("this body has no CAD surface data: connect a body from Import STEP")
        surfaces = np.asarray(mesh.metadata.get("cad_surfaces", np.zeros((0, 3))))
        V, F = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
        notes = H.Holes(None, mesh.bounds, "Relief Pattern")
        axis = None if align == "as in CAD" else np.eye(3)[H.ALIGN.index(align) - 1]
        cell = np.asarray(design.cell, dtype=np.float64)
        self.chosen = tuple(sorted(int(f) for f in chosen))
        self.row = np.full(len(F), -1, dtype=np.int32)
        rows, wraps, sheets, count = [], [], [], 0
        for face, tri, corner_uv, period, name, flat in H._frames(notes, V, F, ids, uv, surfaces, list(self.chosen), join,
                                                                  check):
            if check is not None:
                check()
            part = H._face_holes(notes, face, V, F[tri], corner_uv, period, "grid", *(cell * spacing), axis, angle, offset,
                                 check=check, name=name, flat=flat, chart=True,
                                 anchor=H._largest_face(V, F, ids, tri) if flat else None)
            if part is None:
                continue
            ok, xy, wrap = part
            self.row[np.asarray(tri)[ok]] = count + np.arange(len(xy))
            count += len(xy)
            rows.append(xy * cell)
            wraps.append(np.tile(np.asarray(wrap, dtype=np.float64) * cell, (len(xy), 1)))
            sheets.append(np.full(len(xy), len(sheets), dtype=np.int64))
        self.xy = np.concatenate(rows) if rows else np.zeros((0, 3, 2))
        self.wrap = np.concatenate(wraps) if wraps else np.zeros((0, 2))
        self.sheet = np.concatenate(sheets) if sheets else np.zeros(0, dtype=np.int64)
        self.lines = notes.lines
        self.key = _digest("relief-chart", VERSION, mesh_fingerprint(mesh), self.chosen, self.xy.tobytes(),
                           self.wrap.tobytes())

    def __len__(self):
        return len(self.xy)


def _coordinates(tri, closest, V, F, XY):
    """The design's coordinates (n, 2) of points `closest` on triangles `tri` (corners V[F]; XY their (3, 2), or any
    other (3, m) known at the corners)."""
    corners = V[F[tri]]
    e1, e2, w = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], closest - corners[:, 0]
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    w1, w2 = (w * e1).sum(1), (w * e2).sum(1)
    det = np.maximum(d11 * d22 - d12 * d12, 1e-300)
    u, v = np.clip((d22 * w1 - d12 * w2) / det, 0.0, 1.0), np.clip((d11 * w2 - d12 * w1) / det, 0.0, 1.0)
    return XY[:, 0] + u[:, None] * (XY[:, 1] - XY[:, 0]) + v[:, None] * (XY[:, 2] - XY[:, 0])


_GROWN = {}


def _drawn_with(chart, kind, strand, soft, seed, vary):
    """The Params a random design is drawn with on each sheet of a chart: its own seed, the lengths it closes around
    after, and what the design works out beforehand (kept for the next field of the same design)."""
    drawn = []
    for sheet in range(int(chart.sheet.max()) + 1):
        mine = np.flatnonzero(chart.sheet == sheet)
        own = int(seed) + 7919 * (sheet % SHEETS)
        if not len(mine):
            drawn.append(D.Params(strand, soft, own))
            continue
        cell = np.asarray(kind.cell)
        wrap = tuple((np.rint(chart.wrap[mine[0]] / cell) * cell).tolist()) if kind.closes else (0.0, 0.0)
        p = D.Params(strand, soft, own, wrap, vary)
        if kind.prepare is not None:
            xy = chart.xy[mine]
            low, high = np.floor(xy.min(axis=(0, 1))), np.ceil(xy.max(axis=(0, 1)))
            name = (kind.what, own, wrap, p.vary if kind.vary else 0, tuple(low), tuple(high))
            if name not in _GROWN:
                if len(_GROWN) >= 4 * SHEETS:
                    _GROWN.clear()
                _GROWN[name] = kind.prepare(p, low, high)
            tile, p.start, p.size = _GROWN[name]
            p.tile = Shared(tile)
        drawn.append(p)
    return drawn


def _heights(kind, x, y, p, xp):
    """A design's heights 0..1 at x, y (CPU arrays), worked out on `xp`."""
    if p.tile is not None:
        p = copy.copy(p)
        p.tile = p.tile.get()
    if xp is np:
        out = np.empty(len(x))
        for s in range(0, len(x), PIECE):
            out[s:s + PIECE] = kind.height(x[s:s + PIECE], y[s:s + PIECE], p, np)
        return np.clip(out, 0.0, 1.0)
    return xp.asnumpy(xp.clip(kind.height(xp.asarray(x), xp.asarray(y), p, xp), 0.0, 1.0))


def relief(mesh, chart, patch, design, strand, spacing, softness=0.3, fade=0.0, margin=0.0, band=2.0, invert=False,
           seed=0, vary=0.7, alone=False):
    """Field 0..1 of a design (D.DESIGNS name) on the chart's faces (`patch`: those faces, OF.Patch), within `band`
    mm of them: 0 for the first `margin` mm inside the faces' border, rising over the next `fade` mm to the design's
    height (invert: 1 - that height). `strand`, `spacing`, `softness` in mm; seed, vary (0..1): of the random designs,
    which are different on every sheet of faces. Every sample reads the closest point of
    the whole body, 0 where that is on another face; `alone`: of the chosen faces only, whatever else is near (for
    moving them, `moved`)."""
    kind = D.DESIGNS[design]
    if alone:
        V, F, fingerprint = patch.V, patch.F, patch.key
        rows = chart.row[_chosen(mesh, chart)]
    else:
        V, F = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
        fingerprint, rows = mesh_fingerprint(mesh), chart.row
    key = _digest("relief", VERSION, chart.key, design, float(strand), float(spacing), float(softness) if kind.steps else 0.0,
                  float(fade), float(margin), float(band), bool(invert), int(seed) if kind.random else 0, bool(alone),
                  *([float(vary)] if kind.vary else []))
    if not len(chart):
        return Field(lambda ctx: np.float32(0.0), key, "relief(none)", range=(0.0, 0.0))
    V, F = Shared(V, key=fingerprint), Shared(F, key=fingerprint)
    row, XY, sheets = Shared(rows), Shared(chart.xy), Shared(chart.sheet)
    PV, edges, border = Shared(patch.V), Shared(patch.edges), patch.key
    strand, soft = float(strand) / spacing, float(softness) / spacing
    fade, margin, band = float(fade), float(margin), float(band)
    drawn = _drawn_with(chart, kind, strand, soft, seed, vary) if kind.random else [D.Params(strand, soft)]

    def fn(ctx):
        grid, xp = ctx.grid, ctx.xp
        out = np.zeros(grid.size, dtype=np.float32)
        near, tri, closest = nearest_on_grid(V, F, grid, band, key=fingerprint, gpu=xp is not np)
        at = row.get()[tri]
        on = np.flatnonzero(at >= 0)
        v, f, xy = V.get(), F.get(), XY.get()
        for s in range(0, len(on), CHUNK):
            part = on[s:s + CHUNK]
            points, r = np.ascontiguousarray(closest[part], dtype=np.float64), at[part]
            weight = 1.0
            if len(edges.get()) and (margin > 0 or fade > 0 or not alone):      # how far inside the faces' border, along straight lines
                sq = OF._border_tree(border, PV.get(), edges.get()).squared_distance(PV.get(), edges.get(), points)[0]
                inside = np.sqrt(np.maximum(np.asarray(sq), 0.0)) - margin
                if fade > 0:
                    t = np.clip(inside / fade, 0.0, 1.0)
                    weight = t * t * (3 - 2 * t)
                else:
                    weight = (inside > ON_BORDER).astype(np.float64)
            q = _coordinates(tri[part], points, v, f, xy[r])
            if len(drawn) == 1:
                high = _heights(kind, q[:, 0], q[:, 1], drawn[0], xp)
            else:            # a random design is another one on every sheet, and closes around with it
                high, sheet = np.empty(len(part)), sheets.get()[r]
                for k in np.unique(sheet).tolist():
                    some = np.flatnonzero(sheet == k)
                    high[some] = _heights(kind, q[some, 0], q[some, 1], drawn[k], xp)
            out[near[part]] = ((1.0 - high) if invert else high) * weight
        return xp.asarray(out.reshape(grid.shape))
    field = Field(fn, key, f"relief({design})", cache=True, range=(0.0, 1.0))
    field.extent = (np.asarray(mesh.bounds[0]) - band - 1.0, np.asarray(mesh.bounds[1]) + band + 1.0)
    field.mesh = (fingerprint, len(F.get()))
    field.surface_band = band
    return field


def _chosen(mesh, chart):
    """The triangles of the chosen faces, in the order an OF.Patch of them keeps."""
    return np.flatnonzero(np.isin(np.asarray(mesh.face_attributes["cad_face"]), chart.chosen))


LEVELS = ("raised", "sunk")


def moved(body, mesh, chart, patch, design, height, level="raised", frame=0.0, fade=1.0, **settings):
    """`body` with the chosen faces moved by a design's height, `height` mm from its lowest to its highest points
    (settings: as `relief`): "raised": the lowest stay where the face was; "sunk": the highest do, the rest is
    carved into the wall. Their sides are straight, as Offset Faces makes them; what lies within `frame` mm of
    the faces' border stays as it is. fade: the height times this, a number or a field 0..1."""
    height = float(height)
    low, high = (0.0, height) if level == "raised" else (-height, 0.0)
    band = OF.band_for(height, "sharp", 0.0, "sharp", 0.0)
    pattern = relief(mesh, chart, patch, design, band=band + 0.5, alone=True, **settings)
    distance = (pattern if level == "raised" else pattern - 1.0) * height
    if isinstance(fade, Field) or fade != 1.0:
        distance = distance * fade
    return OF.offset_faces(body, patch, distance, low, high, caps=OF.walls(mesh, patch, high, -low), inset=frame)


def wall_samples(mesh, patch, spacing):
    """Points on the chosen faces about half a Spacing apart, the wall's thickness under each, mm (only where
    there is one), and the faces' normals there."""
    from .checks import ray_thickness  # Warp: only needed here
    tri = patch.V[patch.F]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    n = int(min(max(4 * area.sum() / (spacing * spacing), 200), WALL_SAMPLES))
    # spread by area, the same points every time (a low-discrepancy sequence along the triangles and in them)
    k = np.arange(n) + 0.5
    pick = np.minimum(np.searchsorted(np.cumsum(area), k / n * area.sum()), len(area) - 1)
    a, b = (k * 0.7548776662466927) % 1.0, (k * 0.5698402909980532) % 1.0
    over = a + b > 1
    a, b = np.where(over, 1 - a, a), np.where(over, 1 - b, b)
    points = tri[pick, 0] + a[:, None] * (tri[pick, 1] - tri[pick, 0]) + b[:, None] * (tri[pick, 2] - tri[pick, 0])
    normals = cross[pick] / np.maximum(2 * area[pick], 1e-300)[:, None]
    reach = float(np.linalg.norm(np.ptp(np.asarray(mesh.vertices), axis=0))) * 1.1 + 1.0
    wall = ray_thickness(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64), points, normals,
                         reach).astype(np.float64)
    good = np.isfinite(wall)
    return points[good], wall[good], normals[good]


class GapSizes:
    """How large every gap of a design is on a chart's faces when `fade` (a number or a field 0..1) shrinks them, as
    Size scale does Hole Pattern's holes: read once per gap, at its middle, or where a gap's middle lies off the
    faces, at the nearest point on them. Gaps that would be narrower than `least` mm are closed (0). A table: a
    gap's place in it is worked out from a sample's coordinates (`of`). `share`: how much of the open area is left."""

    def __init__(self, mesh, chart, patch, design, strand, spacing, fade, least=0.0, check=None):
        import igl
        kind = D.DESIGNS[design]
        shape, places, cell = kind.gaps(strand / spacing, spacing)
        row = chart.row[_chosen(mesh, chart)]
        self.cell, self.places = np.asarray(cell, dtype=np.float64), np.asarray([p[:2] for p in places], dtype=np.float64)
        # every gap that is the nearest one to a point on the faces, also one just across the seam of a closed face
        pad = max(shape.circumradius() / spacing, float(np.hypot(*self.cell)) / 2) + 1e-6
        tables, first, count, starts, left, total, start = [], [], [], [], 0.0, 0, 0
        for sheet in range(int(chart.sheet.max()) + 1 if len(chart.sheet) else 0):
            tris = np.flatnonzero((row >= 0) & (chart.sheet[np.maximum(row, 0)] == sheet))
            if not len(tris):
                first.append((0, 0)); count.append((1, 1)); starts.append(start)
                tables.append(np.zeros(len(places)))
                start += len(places)
                continue
            xy = chart.xy[row[tris]]
            lo, hi = xy.min(axis=(0, 1)) - pad, xy.max(axis=(0, 1)) + pad
            i0 = np.floor((lo - self.places.max(axis=0)) / self.cell).astype(np.int64)
            n = np.ceil((hi - self.places.min(axis=0)) / self.cell).astype(np.int64) - i0 + 1
            i, j, k = (a.ravel() for a in np.meshgrid(np.arange(n[0]), np.arange(n[1]), np.arange(len(places)), indexing="ij"))
            middle = self.places[k] + (np.column_stack([i, j]) + i0) * self.cell
            flat = np.ascontiguousarray(np.column_stack([xy.reshape(-1, 2), np.zeros(3 * len(xy))]))
            corners = np.arange(3 * len(xy), dtype=np.int64).reshape(-1, 3)
            tree = igl.AABB()
            tree.init(flat, corners)
            sq, tri, at = tree.squared_distance(flat, corners, np.ascontiguousarray(np.column_stack([middle, np.zeros(len(middle))])))
            off = np.sqrt(np.maximum(np.asarray(sq).ravel(), 0.0))
            sizes = np.zeros(len(middle))
            near = np.flatnonzero(off <= pad)
            if len(near):
                tri = np.asarray(tri).ravel()[near]
                points = _coordinates(tri, np.asarray(at)[near], flat, corners, patch.V[patch.F[tris[tri]]])
                # where the face closes around, a gap on its seam is there twice: one reading for both
                around = np.rint(chart.wrap[row[tris[0]]] / self.cell).astype(np.int64)
                name = np.column_stack([a % w if w else a for a, w in ((i[near] + i0[0], around[0]), (j[near] + i0[1], around[1]))] + [k[near]])
                order = np.argsort(off[near], kind="stable")
                _, pick, same = np.unique(name[order], axis=0, return_index=True, return_inverse=True)
                chosen, back = order[pick], np.empty(len(near), dtype=np.int64)
                back[order] = same.ravel()
                read = H.read_at(fade, points[chosen], check) if isinstance(fade, Field) else np.full(len(chosen), float(fade))
                read = np.clip(np.nan_to_num(read, nan=0.0), 0.0, 1.0)
                read[read * shape.size < max(least, 1e-3)] = 0.0
                sizes[near] = read[back]
                on = off[near][chosen] < 1e-6
                left, total = left + float((read[on] ** 2).sum()), total + int(on.sum())
            first.append(tuple(i0)); count.append(tuple(n)); starts.append(start)
            tables.append(sizes)
            start += len(sizes)
        self.table = np.concatenate(tables) if tables else np.zeros(1)
        self.first, self.count = np.asarray(first, dtype=np.int64).reshape(-1, 2), np.asarray(count, dtype=np.int64).reshape(-1, 2)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.sheet = chart.sheet
        self.share = left / total if total else 0.0

    def key(self):
        return _digest("gap-sizes", self.table.tobytes(), self.first.tobytes(), self.count.tobytes())

    def of(self, r, x, y, place, xp):
        """The size (0..1) of the nearest gap of kind `place` to samples at x, y on the chart's rows r."""
        sheet = self.sheet[r]
        px, py = self.places[place].tolist()
        at = []
        for d, (q, p) in enumerate(((x, px), (y, py))):
            step = xp.round((q - p) / float(self.cell[d])).astype(np.int64) - xp.asarray(self.first[sheet, d])
            at.append(xp.clip(step, 0, xp.asarray(self.count[sheet, d] - 1)))
        index = xp.asarray(self.starts[sheet]) + (at[0] * xp.asarray(self.count[sheet, 1]) + at[1]) * len(self.places) + place
        return xp.asarray(self.table)[index]


def gaps_cut(mesh, chart, patch, design, strand, spacing, margin=0.0, over=0.0, reach=0.0, samples=None, sizes=None):
    """Implicit body (negative inside) of a design's gaps, through the wall behind the faces and cut off `margin` mm
    from the faces' border: subtract it. They start `over` mm over the faces (a raised design's height). Its
    distances are right `reach` mm around it (`regrow`, for the Booleans' rounded edges); None when the design has
    no gaps or there is no wall behind the faces. samples: what `wall_samples` found. sizes: a GapSizes that shrinks
    or closes them."""
    kind = D.DESIGNS[design]
    if kind.gaps is None or not len(chart):
        return None
    shape, places, cell = kind.gaps(strand / spacing, spacing)
    points, wall, _ = samples if samples is not None else wall_samples(mesh, patch, spacing)
    if not len(points):
        return None
    deepest = float(wall.max()) + H.EXTRA
    over = float(over) + H.OUTSIDE
    extra = max(over, float(reach))
    band = deepest + extra
    fingerprint = mesh_fingerprint(mesh)
    row, XY = Shared(chart.row[_chosen(mesh, chart)]), Shared(chart.xy)
    patch_key = patch.key
    parts = [Shared(a) for a in (patch.V, patch.F, patch.normals, patch.edges, patch.s, patch.ends, patch.out, patch.mates)]
    uneven, exact = bool(np.ptp(wall) > 1e-3), max(NEAR_GAP, float(reach))
    points, wall = Shared(points), Shared(wall)
    key = _digest("relief-gaps", VERSION, fingerprint, chart.key, shape.key(), repr(places), repr(cell), float(spacing),
                  float(margin), over, float(reach), *([] if sizes is None else [sizes.key()]))
    margin, spacing, inner = float(margin), float(spacing), shape.size / 2

    def fn(ctx):
        grid, xp = ctx.grid, ctx.xp
        out = np.full(grid.size, FAR, dtype=np.float32)
        tree = cKDTree(points.get()) if uneven else None
        arrays = [a.get() for a in parts]
        start = np.asarray(grid.start)
        for near, tri, closest in OF._near(parts[0], parts[1], grid, band, patch_key, xp is not np):
            r = row.get()[tri] if len(near) else np.zeros(0, dtype=np.int64)
            good = np.flatnonzero(r >= 0)
            if not len(good):
                continue
            near, tri, closest = near[good], np.asarray(tri)[good], np.ascontiguousarray(closest[good], dtype=np.float64)
            q = _coordinates(tri, closest, arrays[0], arrays[1], XY.get()[r[good]])
            x, y = xp.asarray(q[:, 0]), xp.asarray(q[:, 1])
            side = None
            for k, (px, py, turn) in enumerate(places):          # the nearest gap's outline, mm
                u, v = (x - px), (y - py)
                u = (u - cell[0] * xp.round(u / cell[0])) * spacing
                v = (v - cell[1] * xp.round(v / cell[1])) * spacing
                c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
                if sizes is None:
                    d = shape.sdf(u * c + v * s, v * c - u * s, xp)
                else:                            # (a closed one: beside it everywhere)
                    size = sizes.of(r[good], x, y, k, xp)
                    some = xp.where(size > 0, size, 1.0)
                    d = xp.where(size > 0, some * shape.sdf((u * c + v * s) / some, (v * c - u * s) / some, xp),
                                 xp.sqrt(u * u + v * v) + inner)
                side = d if side is None else xp.minimum(side, d)
            side = side if xp is np else xp.asnumpy(side)
            out[near] = side
            by = np.flatnonzero(side < exact)      # the ends and the frame only matter near a gap
            near, side, closest = near[by], side[by], closest[by]
            at = grid.base + (start + np.column_stack(np.unravel_index(near, grid.shape))) * grid.voxel
            lat, hgt, _ = OF._local(at, tri[by], closest, *arrays, patch_key)     # sideways from the border, off the faces
            depth = deepest
            if uneven:
                depth = wall.get()[tree.query(closest, k=min(4, len(wall.get())))[1]]
                depth = (depth.max(axis=1) if depth.ndim > 1 else depth) + H.EXTRA
            out[near] = np.maximum(np.maximum(side, lat + margin), np.maximum(hgt - over, -depth - hgt))
        return xp.asarray(out.reshape(grid.shape))
    lo, hi = patch.V.min(axis=0) - band, patch.V.max(axis=0) + band
    field = Field(fn, key, f"relief_gaps({design})", (lo, hi), cache=True)
    field.extent = (lo, hi)
    field.mesh = (patch_key, len(patch.F))
    field.regrow = lambda radius: gaps_cut(mesh, chart, patch, design, strand, spacing, margin,
                                           over - H.OUTSIDE, max(reach, 1.25 * float(radius)), samples, sizes)
    return field


def both_sides(patch, points, wall, normals):
    """Whether the chosen faces include both sides of a wall: rays through it end on a chosen face too."""
    from .sdf import mesh_query
    query = mesh_query(patch.V, patch.F, patch.key)
    ends = points - normals * wall[:, None]
    near = np.sqrt(np.maximum(query.tree.squared_distance(query.V, query.F, ends)[0], 0.0)) < 0.05
    return bool(near.mean() > 0.1)


def gaps_whole(mesh, chosen, design, strand, spacing, margin, **layout):
    """A design's gaps as Hole Pattern makes its holes, whole ones only: `holes.place`'s result (layout: also its
    size_scale and min_size)."""
    kind = D.DESIGNS[design]
    shape, places, cell = kind.gaps(strand / spacing, spacing)
    across, up = (int(round(kind.cell[k] / cell[k])) for k in range(2))    # the design's cell holds this many of theirs
    basis = [((px + i * cell[0]) / kind.cell[0], (py + j * cell[1]) / kind.cell[1], turn)
             for i in range(across) for j in range(up) for px, py, turn in places]
    return H.place(mesh, chosen, shape, margin=margin, cell=[c * spacing for c in kind.cell], basis=basis,
                   title="Relief Pattern, gaps", **layout)
