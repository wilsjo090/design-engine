"""Two-sided Grille: hollows cut into a wall from both sides, the ones from behind between the ones in front, so
that they open into each other (the front of the 2019 Mac Pro: ball-shaped bowls on a honeycomb, three openings in
the bottom of each).

The hollows are placed as holes are (holes.place, the back's shifted in the same cell, so both follow the same
rows). In front they start from the chosen faces, behind from where the wall ends straight under each centre
(a ray), so a wall of uneven thickness gets them right too. Each is worked out on the samples around it from its
outline's distance across and its depth along: a ball, sides that taper to a smaller floor, or straight sides.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

from . import holes as H
from . import pattern2d as P2
from .checks import ray_thickness
from .fields import Field, _digest

SHAPES = ("round", "square", "hexagon", "triangle")
PROFILES = ("bowl", "tapered", "straight")
LAYOUTS = ("staggered", "grid")
VERSION = 1
LEAST = 1.0             # mm: hollows that Size scale would make narrower than this are left out
FLOOR = 0.6             # a tapered hollow's floor is this share of its size
AUTO = {"bowl": (0.5, 0.55, 0.85), "tapered": (0.75, 0.0, 0.75), "straight": (0.65, 0.0, 0.65)}
# Depth 0: this share of the wall plus this share of the outline's inner radius, at most that share of the wall
# (what is left over a hollow's floor holds the webs of the other side together)


def _cell(layout, spacing):
    """What repeats (mm), and where in it the front's and the back's hollows sit: the back's in the middle of three
    in front (staggered) or of four (grid)."""
    if layout == "grid":
        return (spacing, spacing), [(0.0, 0.0, 0.0)], [(0.5, 0.5, 0.0)]
    return ((spacing, math.sqrt(3) * spacing), [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0)],
            [(0.5, 1 / 6, 180.0), (0.0, 2 / 3, 180.0)])


def hollow(across, z, radius, depth, profile):
    """Signed distance to a hollow `depth` mm deep at its middle: `across` the 2D distance to its outline (inner
    radius `radius`), `z` the height over the face it is cut into (exact for a round bowl)."""
    if profile == "straight":
        return np.maximum(across, -depth - z)
    if profile == "tapered":
        slope = (1.0 - FLOOR) * radius / depth
        return np.maximum((across - slope * np.minimum(z, 0.0)) / math.sqrt(1.0 + slope * slope), -depth - z)
    r = np.maximum(across + radius, 0.0)
    if depth < radius:      # part of a larger ball, its middle over the face
        ball = (radius * radius + depth * depth) / (2 * depth)
        middle = ball - depth
    else:                   # a round-nosed cutter
        ball, middle = radius, radius - depth
    return np.where(z < middle, np.sqrt(r * r + (z - middle) ** 2) - ball, r - ball)


def openings(shape, layout, spacing, wall, depth, profile):
    """(width of the largest pin that goes straight through, mm; share of the face open straight through; whether
    what is left hangs together) of a flat wall `wall` mm thick."""
    from scipy import ndimage
    cell, front, back = _cell(layout, spacing)
    step = spacing / 96
    x, y = (np.arange(int(round(c / step))) * step for c in cell)
    x, y = np.meshgrid(x, y, indexing="ij")
    z = -wall * (np.arange(48) + 0.5) / 48
    solid = np.ones(x.shape + z.shape, dtype=bool)
    for places, height in ((front, z), (back, -wall - z)):
        for px, py, turn in places:
            u, v = x - px * cell[0], y - py * cell[1]
            u, v = u - cell[0] * np.round(u / cell[0]), v - cell[1] * np.round(v / cell[1])
            c = math.cos(math.radians(turn))
            solid &= hollow(shape.sdf(u * c, v * c)[..., None], height, shape.size / 2, depth, profile) > 0
    # held together: one piece of three cells by three runs from side to side both ways
    label, _ = ndimage.label(np.tile(solid, (3, 3, 1)))
    along = set(np.unique(label[0])) & set(np.unique(label[-1])) & set(np.unique(label[:, 0])) & set(np.unique(label[:, -1]))
    held = bool(along - {0})
    through = ~solid.any(axis=-1)
    if not through.any() or through.all():
        return (0.0, 0.0, held) if not through.any() else (spacing, 1.0, False)
    wide = ndimage.distance_transform_edt(np.tile(through, (3, 3)))
    return float(2 * wide.max() * step), float(through.mean()), held


class Grille:
    """The hollows on one body: `field` to subtract, how many there are in front and behind, their depth and wall
    (medians, mm), the openings between them, and the lines for the log."""

    def __init__(self, field, front, back, depth=0.0, wall=0.0, wide=0.0, share=0.0, lines=()):
        self.field, self.front, self.back, self.depth, self.wall = field, front, back, depth, wall
        self.wide, self.share, self.lines = wide, share, list(lines)


def grille(mesh, chosen, shape="round", profile="bowl", size=7.0, spacing=8.0, layout="staggered", depth=0.0,
           margin=2.0, corner=0.0, align="as in CAD", angle=0.0, offset=(0.0, 0.0), join="tangent", size_scale=1.0,
           check=None):
    """The Grille of hollows cut into the wall under CAD faces `chosen` from both sides. depth 0: chosen per hollow
    from the wall there (AUTO). size_scale: every hollow's size and depth times this, a number or a field read on
    the chosen faces over its middle, also for the hollows behind (0: none there)."""
    if shape not in SHAPES or profile not in PROFILES or layout not in LAYOUTS:
        raise H.HoleError(f"shape must be one of {', '.join(SHAPES)}, profile one of {', '.join(PROFILES)} and layout "
                          f"one of {', '.join(LAYOUTS)}")
    if size <= 0 or spacing <= 0:
        raise H.HoleError("Size and Spacing must be greater than 0")
    outline = P2.Shape(shape, size, corner=corner)
    least = LEAST if isinstance(size_scale, Field) else 0.0
    cell, in_front, behind = _cell(layout, float(spacing))
    V, F = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    reach = float(np.linalg.norm(np.ptp(V, axis=0))) * 1.1 + 1.0
    title, lines, sides, placed = "Two-sided Grille", [], [], []
    for name, places in (("front", in_front), ("back", behind)):
        found = H.place(mesh, chosen, outline, margin=margin, cell=cell, basis=places, fit=in_front + behind, align=align,
                        angle=angle, offset=offset, join=join, title=title, size_scale=size_scale, min_size=least, check=check)
        lines += [(text, level) for text, level in found.lines if name == "front" or level == "error"]
        wall = ray_thickness(V, F, found.centre, found.normal, reach).astype(np.float64) if len(found) else np.zeros(0)
        good = np.isfinite(wall)
        found.take(good)
        placed.append((found, wall[good]))
    # a hollow at the border that meets none from the other side would be a dead dent
    near = 1.1 * float(spacing) * (math.sqrt(0.5) if layout == "grid" else 1 / math.sqrt(3))
    behind_front = [placed[0][0].centre, placed[1][0].centre]
    for k in range(2):
        found, wall = placed[k]
        if len(found) and len(behind_front[1 - k]):
            meets = cKDTree(behind_front[1 - k]).query(found.centre)[0] < near
            found.take(meets)
            placed[k] = (found, wall[meets])
    for (found, wall), name in zip(placed, ("front", "back")):
        share, more, most = AUTO[profile]
        deep = np.minimum(share * wall + more * size / 2, most * wall) if depth <= 0 else np.full(len(wall), float(depth))
        deep = deep * found.scale           # (a smaller hollow keeps its form, so it opens less, and then not at all)
        if name == "front":
            found.depth, zero = np.maximum(deep, 0.0), np.zeros(len(wall))
        else:       # up from the wall's far side: `along` = -wall there
            found.outer, zero = deep - wall, wall
            found.depth = wall + H.OUTSIDE
        sides.append((H._Shapes(found), deep, zero, name == "front"))
    wall = np.concatenate([s[2] for s in sides if not s[3]])
    count = [len(s[0]) for s in sides]
    if not count[0] or not count[1]:
        return Grille(None, *count, lines=lines)
    # the openings where the hollows are largest
    scale, deep = np.concatenate([p[0].scale for p in placed]), np.concatenate([s[1] for s in sides])
    top = float(scale.max())
    median, deep = float(np.median(wall)), float(np.median(deep[scale > 0.999 * top]))
    wide, open_share, held = openings(P2.Shape(shape, size * top, corner=corner * top), layout, float(spacing), median, deep,
                                      profile)
    if not held:
        lines.append((f"{title}: hollows this large and deep cut the wall into loose pieces: use a smaller Size or Depth, "
                      "or more Spacing", "warning"))
    field = _cutter(sides, outline.size / 2, profile, mesh.bounds)
    return Grille(field, *count, deep, median, wide, open_share, lines)


def _cutter(sides, radius, profile, box, reach=0.0):
    data = [(shapes, np.ascontiguousarray(deep), np.ascontiguousarray(wall), front) for shapes, deep, wall, front in sides]
    key = _digest("grille", VERSION, profile, float(radius), float(reach),
                  *[(s.key(front), d.tobytes(), w.tobytes()) for s, d, w, front in data])

    def fn(ctx):
        out = np.full(ctx.grid.shape, H.FAR, dtype=np.float32)
        for shapes, deep, wall, front in data:
            for k, where, across, along in shapes.around(ctx.grid, reach):
                z = along if front else -along - float(wall[k])      # over the face it is cut into
                r = radius * float(shapes.arrays[4][k])              # (its Size scale)
                value = np.maximum(hollow(across, z, r, float(deep[k]), profile), z - H.OUTSIDE).astype(np.float32)
                block = out[where]
                np.minimum(block, value, out=block)
        return ctx.xp.asarray(out)
    bounds = [s.bounds(box) for s, _, _, _ in data]
    lo, hi = np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)
    field = Field(fn, key, f"grille({sum(len(s) for s, *_ in data)})", (lo, hi), cache=True)
    field.extent = (lo, hi)
    field.regrow = lambda more: _cutter(sides, radius, profile, box, max(reach, 1.25 * float(more)))
    return field
