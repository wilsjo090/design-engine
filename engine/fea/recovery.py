"""Stress at the surface of a voxel analysis, and its hot spots solved again with smaller elements.

The voxel solution is accurate inside the part: element-centre stresses of elements at least half full matched
CalculiX's second-order tets at the same points to 1-3% at every depth, on a plate with a hole, a shoulder fillet,
a grooved shaft and an L-bracket's fillet (FINDINGS, "Reading stress at the surface"). A stress raiser's peak is at
the surface, though, and there the stress falls by 20-40% within an element: read at the element centres (and one
element's linear step along x, y or z) the peaks came out 5-29% low.

`surface_stress`: per element the surface runs through, the surface point nearest its centre; there the stress
tensor is extrapolated along the inward normal from the tensors of elements at least half full, sampled (trilinear
over their centres) `DEPTHS` elements deep, and only its components in the surface's plane are kept (a free surface
carries no traction). The extrapolation is quadratic: from 1, 2 and 3 elements deep it was 1-2% low on average where
the elements resolve the fillet (12+ across its radius) and scattered 1-4% from point to point; samples nearer the
surface read the staircase of cut elements (biased 3-8% low), farther ones bent the curve less.

`refine`: a box round each hot spot is solved again with elements `factor` x smaller (as many across the fillet's
radius as `PER_RADIUS`), the global displacements held on the box's cut faces (submodelling: the box's size, 3 or 6
global elements each way, changed the peak by under 1%); its surface stress smoothed along the surface over
`SMOOTH` elements (the scatter otherwise lifted the maximum 2-8%; 1.5 bent a 2 mm groove's peak 3-5% low). On the
four parts at draft and medium detail the peak came out within -2.9..+2.6% of CalculiX (before: -5..-29%), 1.5-4 s
more on the CPU."""
import math
from types import SimpleNamespace

import numpy as np

from ..backend import to_host, xp_of
from ..fields import Context
from ..grid import Grid
from .element import elasticity, stiffness, strain_matrix
from .solver import Level, _slabs, gather

DEPTHS = (1.0, 2.0, 3.0)   # elements under the surface the stress is sampled at (see above)
MIN_FILL = 0.5             # only elements at least this full are sampled
SAMPLED = 0.25             # ... and a sample needs at least this much of their trilinear weight
SMOOTH = 1.0               # elements: a submodel's surface stress smoothed along the surface over this (Gaussian sigma)
PER_RADIUS = 15            # a submodel's elements across the stress raiser's radius (12-20: within 2-3%)
MAX_FACTOR = 8             # a submodel's elements at most this much smaller than the analysis'
MAX_CELLS = 40             # elements along a submodel box's side (40^3 = 64k)
HALF = 2.5                 # global elements: a box reaches at least this far each way from its hot spot (3 or 6: <1%)
BEND_HALF = 1.5            # ... and this many times the bend's radius
SUB_TOLERANCE = 1e-4       # relative residual a submodel's correction is solved to
MAX_SPOTS = 3              # hot spots refined (per analysis)
SPOT_SHARE = 0.6           # candidates: at least this share of the highest stress read
CANDIDATES = 8             # ... at most this many
# The analysis' own reading of a bend of radius r with elements h is at most about UNDER / (r / h) low (2 elements
# across: 24%, 4: 10%, 10: 1-3%): a candidate is refined only while its reading raised by that could still be the
# highest stress.
UNDER = 0.7
SHARP_GROWTH = 0.08        # a bend the finest submodel cannot resolve: sharp when its peak grows more than this from
                           # MAX_FACTOR / 2 to MAX_FACTOR
NEIGHBOURS = 8             # a spot's radius: the lower quartile of the hottest surface points' within 1.5 elements
MOVES = 2                  # a box whose peak lies at its edge is moved there and solved again, at most this often


def centre_tensors(model, material, u):
    """Stress tensor (Voigt xx yy zz yz xz xy, MPa) at every element centre, (nx, ny, nz, 6) float32 on the host."""
    xp = xp_of(u)
    grid = model.grid
    S = xp.asarray(elasticity(material.E, material.nu) @ strain_matrix() / grid.h, dtype=u.dtype)  # (6, 24)
    out = np.empty(tuple(grid.shape) + (6,), dtype=np.float32)
    for x0, x1 in _slabs(grid.shape, 24 * 8 * u.itemsize, xp):
        U = gather(u, x0, x1, grid.shape).reshape(-1, 24)
        out[x0:x1] = to_host((U @ S.T).reshape(x1 - x0, grid.shape[1], grid.shape[2], 6)).astype(np.float32)
    return out


def von_mises(s):
    xx, yy, zz, yz, xz, xy = (s[..., i] for i in range(6))
    return np.sqrt(np.maximum(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
                              + 3 * (yz * yz + xz * xz + xy * xy), 0))


def centre_distance(part, grid, xp=np, cache=None):
    """The part's signed distance at the element centres (float64, host)."""
    return np.asarray(to_host(Context(grid.centres(), cache, xp).eval_full(part)), dtype=np.float64)


def surface_cells(d, phi, h):
    """The elements the surface runs through: cut ones, and full ones whose centre lies within 0.75 elements of it
    (a face on element faces cuts none: its outer layer's centres lie half an element under it); (m, 3) indices."""
    return np.argwhere((phi > 0) & ((phi < 1) | (np.abs(d) < 0.75 * h)))


def _normals(d, cells, h):
    """Outward unit normals at the cells' centres: central differences of the distance (one-sided at the grid's ends)."""
    n = np.empty((len(cells), 3))
    shape = np.asarray(d.shape)
    for a in range(3):
        up, down = cells.copy(), cells.copy()
        up[:, a] = np.minimum(up[:, a] + 1, shape[a] - 1)
        down[:, a] = np.maximum(down[:, a] - 1, 0)
        n[:, a] = (d[tuple(up.T)] - d[tuple(down.T)]) / (np.maximum(up[:, a] - down[:, a], 1) * h)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _sample(S, W, origin, h, p):
    """Tensors at points p (n, 3), trilinear over the element centres weighted by W (renormalized); the weight sum."""
    q = (p - origin) / h - 0.5
    lo = np.floor(q).astype(np.int64)
    f = q - lo
    acc = np.zeros((len(p), S.shape[-1]))
    total = np.zeros(len(p))
    shape = np.asarray(W.shape)
    for c in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
        idx = lo + c
        inside = (idx >= 0).all(axis=1) & (idx < shape).all(axis=1)
        idx = np.clip(idx, 0, shape - 1)
        at = tuple(idx.T)
        w = np.prod(np.where(np.asarray(c) == 1, f, 1 - f), axis=1) * inside * W[at]
        acc += w[:, None] * S[at]
        total += w
    return acc / np.maximum(total, 1e-30)[:, None], total


def _in_plane(s, n):
    """Only the tensor's components in the plane square to n."""
    T = np.empty(s.shape[:-1] + (3, 3))
    T[..., 0, 0], T[..., 1, 1], T[..., 2, 2] = s[..., 0], s[..., 1], s[..., 2]
    T[..., 1, 2] = T[..., 2, 1] = s[..., 3]
    T[..., 0, 2] = T[..., 2, 0] = s[..., 4]
    T[..., 0, 1] = T[..., 1, 0] = s[..., 5]
    P = np.eye(3) - n[:, :, None] * n[:, None, :]
    T = P @ T @ P
    return np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 1, 2], T[..., 0, 2], T[..., 0, 1]], axis=-1)


def surface_tensors(S, phi, d, origin, h, cells=None, chunk=200_000):
    """(cells (m, 3), surface points (m, 3), outward normals (m, 3), in-plane stress tensors there (m, 6), read (m,)
    bool: whether an element at least half full lay under the point to read it). Where the deeper samples leave the
    part (a wall under 3 elements thick) the extrapolation is linear from the first two, or the first alone."""
    cells = surface_cells(d, phi, h) if cells is None else cells
    W = (phi >= MIN_FILL).astype(np.float32)
    ts = np.asarray(DEPTHS) * h
    weights = [np.array([np.prod([tj / (tj - ti) for tj in ts[:m] if tj != ti]) for ti in ts[:m]])  # Lagrange, depth 0
               for m in range(1, len(ts) + 1)]
    points, normals = np.empty((len(cells), 3)), np.empty((len(cells), 3))
    tensors, read = np.zeros((len(cells), 6)), np.zeros(len(cells), dtype=bool)
    for k in range(0, len(cells), chunk):
        c = cells[k:k + chunk]
        n = _normals(d, c, h)
        p = origin + (c + 0.5) * h - d[tuple(c.T)][:, None] * n
        samples, depth = [], np.zeros(len(c), dtype=np.int64)   # depth: how many samples from the first on were read
        going = np.ones(len(c), dtype=bool)
        for t in ts:
            s, total = _sample(S, W, origin, h, p - t * n)
            samples.append(s)
            going &= total > SAMPLED
            depth += going
        ext = np.zeros((len(c), 6))
        for m, L in enumerate(weights, start=1):
            use = depth == m
            if use.any():
                ext[use] = sum(w * samples[j][use] for j, w in enumerate(L))
        points[k:k + chunk], normals[k:k + chunk] = p, n
        tensors[k:k + chunk], read[k:k + chunk] = _in_plane(ext, n), depth > 0
    return cells, points, normals, tensors, read


def smooth_along(cells, tensors, shape, sigma):
    """The surface cells' tensors averaged with their neighbours' (a Gaussian of `sigma` elements over the cells)."""
    from scipy.ndimage import gaussian_filter
    lo = cells.min(axis=0)
    box = tuple(cells.max(axis=0) - lo + 1)
    at = tuple((cells - lo).T)
    mask = np.zeros(box)
    mask[at] = 1.0
    weight = gaussian_filter(mask, sigma, truncate=2.5)[at]
    out = np.empty_like(tensors)
    grid = np.zeros(box)
    for k in range(tensors.shape[1]):
        grid[at] = tensors[:, k]
        out[:, k] = gaussian_filter(grid, sigma, truncate=2.5)[at] / weight
        grid[at] = 0.0
    return out


def radius_at(part, point, normal, h, reach=0.75):
    """The radius of the tightest inside (concave) bend of the surface round `point`: the surface found on samples
    h / 8 apart within `reach` elements of it (each sample near it moved onto it along the field's gradient), and the
    circle that rises as the surface does along the outward normal there: z = t^2 / 2r at a distance t along the
    surface (the 90th percentile of 2 z / t^2: a fillet bends one way only; inf where the surface does not bend
    inwards). Read off the surface, not the field's level sets under it: a union's min() keeps a sharp crease
    inside a sharp inside corner, where an exact distance's level sets are round."""
    s = h / 8
    k = max(4, int(round(reach * 8)))
    p0 = np.asarray(point, dtype=np.float64)
    m = 2 * k + 3
    grid = Grid.block(p0 - (k + 1) * s, s, (0, 0, 0), (m, m, m))
    d = np.asarray(to_host(Context(grid).eval_full(part)), dtype=np.float64)
    g = np.stack(np.gradient(d, s), axis=-1)[1:-1, 1:-1, 1:-1]
    d = d[1:-1, 1:-1, 1:-1]
    n0 = np.asarray(normal if normal is not None else g[k, k, k], dtype=np.float64)   # (None: the field's own)
    n0 = n0 / max(float(np.linalg.norm(n0)), 1e-12)
    x = p0 - k * s + np.indices(d.shape).transpose(1, 2, 3, 0) * s
    gg = np.sum(g * g, axis=-1)
    near = (np.abs(d) < s) & (gg > 0.25)
    if not near.any():
        return math.inf
    p = x[near] - (d[near] / gg[near])[:, None] * g[near]     # onto the surface
    v = p - p0
    z = v @ n0
    t2 = np.sum(v * v, axis=1) - z * z
    use = (t2 >= (2 * s) ** 2) & (t2 <= (k * s) ** 2)
    if not use.any():
        return math.inf
    kappa = float(np.percentile(2 * z[use] / t2[use], 90))
    return 1.0 / kappa if kappa > 0 else math.inf


def hot_spots(points, values, h, limit=CANDIDATES, share=SPOT_SHARE):
    """Indices of up to `limit` surface points with the highest values, at least `share` of the highest, each more
    than 2 x HALF elements from those before it."""
    order = np.argsort(values)[::-1]
    if not len(order) or values[order[0]] <= 0:
        return []
    chosen = []
    for i in order:
        if values[i] < share * values[order[0]] or len(chosen) >= limit:
            break
        if all(np.linalg.norm(points[i] - points[j]) > 2 * HALF * h for j in chosen):
            chosen.append(int(i))
    return chosen


def spot_radius(part, points, normals, values, i, h):
    """The radius of the inside bend at surface point i: the lower quartile of `radius_at` over the hottest surface
    points within 1.5 elements of it (one point's estimate jumps between ~0 and flat round a corner the surface mesh
    rounds over a facet or two, and half of them lie on the faces beside it: the median of 8 at the bracket's crop
    notch was 1.8 mm). A smooth bend reads its radius at every point."""
    near = np.flatnonzero(np.linalg.norm(points - points[i], axis=1) <= 1.5 * h)
    near = near[np.argsort(values[near])[::-1][:NEIGHBOURS]]
    return float(np.quantile([min(radius_at(part, points[j], normals[j], h), 1e6) for j in near], 0.25))


def plan_box(radius, h, factor=None):
    """(element size, elements per side, factor) of a submodel round a bend of `radius` in an analysis of
    elements h (`factor`: that many times smaller elements instead of what the radius asks for)."""
    if factor is None:
        factor = (1 if radius >= PER_RADIUS * h else
                  min(MAX_FACTOR, max(2, math.ceil(PER_RADIUS * h / max(radius, 1e-9)))))
    hl = h / factor
    half = min(max(HALF * h, BEND_HALF * radius if math.isfinite(radius) else 0.0), MAX_CELLS * hl / 2)
    n = max(16, int(math.ceil(2 * half / hl / 8)) * 8)
    return hl, min(n, MAX_CELLS), factor


def _extended(u, act, passes=3):
    """Displacements with the nodes outside the part given their neighbours' (trilinear reads at the surface)."""
    from .analysis import _neighbour_fill
    return np.stack([_neighbour_fill(np.where(act, u[..., c], 0.0), act, passes) for c in range(3)], axis=-1)


def _trilinear(nodal, origin, h, p):
    q = (p - origin) / h
    lo = np.clip(np.floor(q).astype(np.int64), 0, np.asarray(nodal.shape[:3]) - 2)
    f = np.clip(q - lo, 0.0, 1.0)
    out = 0.0
    for c in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
        w = np.prod(np.where(np.asarray(c) == 1, f, 1 - f), axis=-1)
        out = out + w[..., None] * nodal[tuple(np.moveaxis(lo + c, -1, 0))]
    return out


def submodel(part, conditions, material, model, us, centre, radius, xp=np, cache=None, factor=None):
    """The box round `centre` solved again with smaller elements, the global displacements `us` (one per load case)
    held on its faces: dict(grid, phi, us (per case, host), d, factor, held (support DOFs in it))."""
    from .analysis import FILL_SUB, Model, _drop_loose, solve_cases
    from .model import FEGrid, active_nodes, apply_cases, element_fill, plan_coarsenings
    g = model.grid
    hl, n, factor = plan_box(radius, g.h, factor)
    lo = np.asarray(centre, dtype=np.float64) - n * hl / 2
    ks, padded = plan_coarsenings((n, n, n))
    grid = FEGrid(lo, hl, tuple(padded), ks)
    phi = element_fill(part, grid, xp, cache, sub=FILL_SUB)
    phi[n:, :, :] = 0.0
    phi[:, n:, :] = 0.0
    phi[:, :, n:] = 0.0
    edge = np.zeros(grid.nodes, dtype=bool)
    edge[[0, n], :, :] = edge[:, [0, n], :] = edge[:, :, [0, n]] = True
    held, forces, _, _, joints = apply_cases(grid, phi, conditions, partial=True)
    # a joint's faces (a ball joint, a link) move with the part: held at the global displacements, as the box's faces
    moving = np.zeros(grid.nodes, dtype=bool)
    if joints is not None:
        moving.reshape(-1)[joints[0]] = True
    # pieces held by neither the box's faces nor a support (a loose bit the analysis left out) would float
    phi, _ = _drop_loose(phi, held | (edge & active_nodes(phi))[..., None], np.zeros(grid.nodes + (3,)))
    act = active_nodes(phi)
    # the global nodes round the box, extended past the part's surface, read at the box's nodes
    a = np.clip(np.floor((lo - g.origin) / g.h).astype(np.int64) - 2, 0, None)
    b = np.minimum(np.ceil((lo + n * hl - g.origin) / g.h).astype(np.int64) + 3, np.asarray(g.nodes))
    act_g = active_nodes(model.phi)[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
    pos = lo + np.indices(grid.nodes).reshape(3, -1).T * hl
    held &= act[..., None]
    fixed = held | ((edge & act)[..., None])
    level = Level(grid.shape, "fine", material.E * hl * phi, stiffness(material.nu), np)
    starts, rests = [], []
    for u, f in zip(us, forces):
        ug = _extended(np.asarray(to_host(u), dtype=np.float64)[a[0]:b[0], a[1]:b[1], a[2]:b[2]], act_g)
        u0 = _trilinear(ug, g.origin + a * g.h, g.h, pos).reshape(grid.nodes + (3,))
        u0[held & ~moving[..., None]] = 0.0
        u0[~act] = 0.0
        r = f - np.asarray(level.apply(u0, masked=False))
        r[fixed] = 0.0
        starts.append(u0)
        rests.append(r)
    local = Model(grid, phi, fixed, rests[0], [], np.stack(rests), [None] * len(rests))
    # (the grid's own levels: factorizing as fine a level as an analysis does took 3 s a box, solving it 0.5)
    ws, _, _ = solve_cases(local, material, xp, np.float32 if xp is not np else np.float64, tol=SUB_TOLERANCE,
                           direct_fill=0)
    out = [u0 + np.asarray(to_host(w), dtype=np.float64) for u0, w in zip(starts, ws)]
    return dict(grid=grid, phi=phi, us=out, d=centre_distance(part, grid, xp, cache), factor=factor, held=held,
                size=n)


def refine(part, conditions, material, model, us, points, normals, surface, away, xp=np, cache=None, step=None):
    """The hot spots among the surface points `away` from the supports (`surface`: von Mises per load case and
    point) solved again in submodels. Per spot: dict(at, radius, factor, h, peaks and where (per load case: the
    highest stress in the box and its place), lo / hi (the box less one analysis element each way, where its
    reading stands instead of the analysis'), sharp (a corner the elements cannot round: no settled stress))."""
    h = model.grid.h
    worst = np.max(surface, axis=0)
    candidates = np.flatnonzero(away)
    candidates = candidates[hot_spots(points[candidates], worst[candidates], h)]
    radii = [spot_radius(part, points, normals, worst, i, h) for i in candidates]
    could = [worst[i] * (1 + UNDER / max(r / h, 0.5)) for i, r in zip(candidates, radii)]
    out, best = [], 0.0
    for c in np.argsort(could)[::-1]:
        i, radius, centre = candidates[c], radii[c], points[candidates[c]]
        if len(out) >= MAX_SPOTS or could[c] < best:
            break
        if any(np.all((centre >= o["lo"]) & (centre <= o["hi"])) for o in out):
            continue                      # read by a box already
        if step is not None:
            step()
        factor = plan_box(radius, h)[2]
        if factor == 1:
            if out:
                best = max(best, worst[i])
                continue                  # the analysis' own elements resolve this bend
            factor = 2                    # (the highest is looked at closer anyway: a sharp corner may be beside it)
        # the box follows its peak: beside a sharp inside corner the analysis' reading is highest an element or two
        # from it (an L of two plates: 1.6 mm along the base), where the surface is flat; where the peak is, the bend
        # is measured again, and the box solved again finer if it asks for that
        for move in range(MOVES + 1):
            spot = _spot(part, conditions, material, model, us, centre, radius, xp, cache, factor, centre)
            k = int(np.argmax(spot["peaks"]))
            where = np.asarray(spot["where"][k])
            edge = 2 * spot["h"]
            at_edge = np.any(where - spot["lo"] < edge) or np.any(spot["hi"] - where < edge)
            # (reaching farther: a sharp corner 0.6 mm from a box's peak looked flat within 0.75 elements of it)
            there = radius_at(part, where, None, h, 1.5) if np.linalg.norm(where - centre) > 0.5 * h else radius
            want = plan_box(there, h)[2]
            if move == MOVES or not (at_edge or want > spot["factor"]):
                break
            centre, radius, factor = where, there, max(want, 2)
        # a bend tighter than even the finest submodel resolves: solved at half that refinement too; a corner whose
        # peak still grows from the one to the other is sharp (its stress has no settled value: CalculiX's rose 63,
        # 70, 70.5 MPa with three meshes at the bracket's crop notch, ours 51, 58, 77 at 3, 4 and 8 x smaller elements)
        tight = radius * MAX_FACTOR < PER_RADIUS * h
        if tight and spot["factor"] > MAX_FACTOR // 2:
            coarse = _spot(part, conditions, material, model, us, centre, radius, xp, cache, MAX_FACTOR // 2, centre)
            sharp = max(spot["peaks"]) > (1 + SHARP_GROWTH) * max(coarse["peaks"])
        else:
            sharp = False
        spot.update(at=centre, radius=radius, sharp=bool(sharp))
        out.append(spot)
        best = max(best, max(spot["peaks"]))
    return out


def _spot(part, conditions, material, model, us, centre, radius, xp, cache, factor, fallback):
    """One submodel's reading: dict(factor, h, peaks / where (per load case), lo / hi (its box less one analysis
    element each way), nodal (von Mises at its nodes, the worst load case's, surface nodes read at the surface))."""
    from .analysis import _near_supports, nodal_average
    sub = submodel(part, conditions, material, model, us, centre, radius, xp, cache, factor)
    grid, phi, d, factor, n = sub["grid"], sub["phi"], sub["d"], sub["factor"], sub["size"]
    cells = surface_cells(d, phi, grid.h)
    near = _near_supports(SimpleNamespace(phi=phi, fixed=sub["held"]), reach=3 * factor - 1)
    keep = ((cells >= factor) & (cells < n - factor)).all(axis=1) & ~near[tuple(cells.T)]
    peaks, where, inside, surface = [], [], None, None
    for u in sub["us"]:
        S = centre_tensors(SimpleNamespace(grid=grid), material, u)
        vm = von_mises(S).astype(np.float64) * (phi > 0)
        inside = vm if inside is None else np.maximum(inside, vm)
        _, p, _, T, read = surface_tensors(S, phi, d, grid.origin, grid.h, cells)
        v = np.where(read, 0.0, vm[tuple(cells.T)])
        if read.any():
            v[read] = von_mises(smooth_along(cells[read], T[read], phi.shape, SMOOTH))
        surface = v if surface is None else np.maximum(surface, v)
        k = np.flatnonzero(keep)
        j = k[int(np.argmax(v[k]))] if len(k) else -1
        peaks.append(float(v[j]) if j >= 0 else 0.0)
        where.append(p[j] if j >= 0 else np.asarray(fallback))
    return dict(factor=factor, h=grid.h, peaks=peaks, where=where, lo=grid.origin + factor * grid.h,
                hi=grid.origin + (n - factor) * grid.h, origin=grid.origin,
                nodal=surface_nodes(nodal_average(inside, phi), cells, surface))


def surface_nodes(nodal, cells, values):
    """Nodal values with every node of a surface cell given the mean of those cells' `values` round it (the
    surface's colours are read between those nodes)."""
    total = np.zeros(nodal.shape)
    count = np.zeros(nodal.shape)
    for c in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
        at = tuple((cells + c).T)
        np.add.at(total, at, values)
        np.add.at(count, at, 1.0)
    return np.where(count > 0, total / np.maximum(count, 1.0), nodal)
