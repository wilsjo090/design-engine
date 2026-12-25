"""Woven, tiled and folded designs for Relief Pattern: height maps 0..1 over an endless plane, and the table of all its
designs (the grown and random ones are engine/generated.py's).

A design is a function of a point (x, y) in units of the pattern's Spacing. It repeats every `cell` =
(width, height), so on a face that closes around a whole number of cells fits (engine/relief.py lays it
out and evaluates it at every sample's closest point on the faces). Nothing here knows about faces, samples or
mm. Written against an array module `xp`: the same code on numpy and CuPy.

Where one strand, scale or star passes over another, the upper one ends in a step. `soft` (in Spacings) is
the width of that step's slope, inside the upper one's outline.

Some designs leave gaps between their strands (`gaps`): 2D shapes and where they lie in the cell, for a body
of through holes that lines up with the relief.
"""
import math

import numpy as np

from . import pattern2d as P2
from .design_tools import ROOT3, Design, Params, _hash, _honeycomb, _max, _near, _smooth, _step, _strand  # noqa: F401
from .generated import GENERATED

TIP = 0.14              # the height of a strand's or a star's end where it goes under another


class Bulged(P2.Shape):
    """The gap between three stars of the trefoil weave: a triangle with sides bulging out, the points within
    `radius` of all three corners of a triangle with sides `side` (one corner up). `size`: its inner width."""

    def __init__(self, radius, side, rotation=0.0):
        super().__init__("round", 2 * (radius - side / ROOT3), rotation=rotation)
        self.kind, self.bow, self.side = "bulged triangle", float(radius), float(side)
        turn = math.pi / 2 + 2 * math.pi * np.arange(3) / 3
        self._arcs = side / ROOT3 * np.column_stack([np.cos(turn), np.sin(turn)])       # the arcs' middles
        d = side / 2
        self._tip = math.sqrt(max(self.bow ** 2 - d * d, 0.0)) - d / ROOT3    # where two arcs meet, from the centre
        self._tips = self._tip * self._arcs / (side / ROOT3)
        # an arc ends where its middle sees a tip: the cosine of that angle from the centre, times |middle|
        first, to = self._arcs[0], self._tips[1] - self._arcs[0]
        self._span = float(-(to @ first) / np.linalg.norm(to))

    def key(self):
        return (self.kind, self.bow, self.side, self.rotation)

    def sdf(self, x, y, xp=np):
        u, v = x * self._cos + y * self._sin, y * self._cos - x * self._sin
        near, inside = None, None
        for tx, ty in self._tips.tolist():
            d = (u - tx) ** 2 + (v - ty) ** 2
            near = d if near is None else xp.minimum(near, d)
        near = xp.sqrt(near)
        for cx, cy in self._arcs.tolist():
            du, dv = u - cx, v - cy
            r = xp.sqrt(du * du + dv * dv)
            faces = -(du * cx + dv * cy) >= self._span * r             # its nearest point lies on this arc, not past a tip
            near = xp.where(faces, xp.minimum(near, xp.abs(r - self.bow)), near)
            inside = r < self.bow if inside is None else inside & (r < self.bow)
        return xp.where(inside, -near, near)

    def circumradius(self):
        return self._tip

    def extent(self):
        c, s = self._cos, self._sin
        x, y = self._tips[:, 0] * c - self._tips[:, 1] * s, self._tips[:, 0] * s + self._tips[:, 1] * c
        w = self.size / 2
        return max(float(np.abs(x).max()), w), max(float(np.abs(y).max()), w)

    def area(self):
        axis = np.linspace(-self._tip, self._tip, 1201)
        gx, gy = np.meshgrid(axis, axis, indexing="ij")
        return float((self.sdf(gx, gy) < 0).sum() * (axis[1] - axis[0]) ** 2)

    def describe(self):
        return f"gaps {self.size:.3g} mm wide"


# --- weaves --------------------------------------------------------------------------------------------
def _trefoil_radius(strand):
    """The radius of the arcs the stars are cut with: their arms `strand` wide where they are narrowest."""
    return ROOT3 / 2 - strand / 2


def trefoil(x, y, p, xp):
    """Three-armed stars on a honeycomb. Each side of a star is an arc round the neighbour it lies over, and that
    neighbour's arm goes in under it: seen from above the arms weave round three-sided gaps."""
    R = _trefoil_radius(p.strand)
    values = []
    for ox, oy in ((0.0, 0.0), (0.5, ROOT3 / 2)):
        u0, v = _near(x - ox, 1.0, xp), _near(y - oy, ROOT3, xp)
        for u in (u0, u0 - xp.where(u0 >= 0, 1.0, -1.0)):      # the two nearest stars of the row
            d = arm = None
            for k in range(3):
                a = math.pi / 3 + 2 * math.pi * k / 3           # the neighbours whose arms go under this star
                cx, cy = math.cos(a), math.sin(a)
                out = R - xp.sqrt((u - cx) ** 2 + (v - cy) ** 2)
                along = -(u * cx + v * cy)
                d = out if d is None else xp.maximum(d, out)
                arm = along if arm is None else xp.maximum(arm, along)
            high = 1.0 - (1.0 - TIP) * _smooth((arm - 0.13) / 0.40, xp)    # level in the middle, down along each arm
            values.append(xp.where(u * u + v * v < 0.92, high * _step(d, p.soft, xp), 0.0))
    return _max(values, xp)


def cane(x, y, p, xp):
    """Strands in three directions, each over the next: a hexagonal hole between every six (a cane seat's)."""
    values = []
    for k in range(3):
        a = math.pi * k / 3
        c, s = math.cos(a), math.sin(a)
        # lines ROOT3 / 2 apart, a quarter off the hexagon's middle: no three of them meet in a point
        along, across = x * c + y * s, y * c - x * s
        row = xp.round(across / (ROOT3 / 2) - 0.5)
        v = across - (row + 0.5) * (ROOT3 / 2)
        # it crosses a strand every half step: over the next direction's, under the one before's
        lift = xp.cos(2 * math.pi * (along - 0.5 * row + 0.25))
        values.append(_strand(v, p.strand, lift, p.soft, xp))
    return _max(values, xp)


def _draft(over):
    """A weave of two sets of strands, 1 apart, by its draft: over[i][j] = whether the strand along x at row j
    passes over the strand along y at column i there."""
    table = 2.0 * np.asarray(over, dtype=np.float64) - 1.0

    def height(x, y, p, xp):
        draft = xp.asarray(table)
        n, m = table.shape
        turn = max(1.0 - p.strand, 0.0) + 0.45 * p.strand          # a strand goes up or down over this length

        def lift(along, line, columns):
            i = xp.floor(along)
            t = _smooth((along - i - 0.5) / turn + 0.5, xp)
            i, line = i.astype(xp.int64), line.astype(xp.int64)
            a, b = ((draft[i % n, line % m], draft[(i + 1) % n, line % m]) if columns
                    else (-draft[line % n, i % m], -draft[line % n, (i + 1) % m]))
            return a + (b - a) * t
        row, column = xp.round(y), xp.round(x)
        return xp.maximum(_strand(y - row, p.strand, lift(x, row, True), p.soft, xp),
                          _strand(x - column, p.strand, lift(y, column, False), p.soft, xp))
    return height


PLAIN = [[(i + j) % 2 == 0 for j in range(2)] for i in range(2)]
TWILL = [[(i - j) % 4 < 2 for j in range(4)] for i in range(4)]
BASKET = [[(i // 2 + j // 2) % 2 == 0 for j in range(4)] for i in range(4)]


def knit(x, y, p, xp):
    """Knitted stitches: columns of V's, each V's two legs coming out from under the V above it."""
    values = []
    for side in (-1.0, 1.0):
        for up in (0.0, 1.0):
            u = _near(x, 1.0, xp) - side * 0.235
            v = _near(y, 0.8, xp)
            v = v - xp.where(v >= 0, 0.8, -0.8) * up
            c, s = math.cos(math.radians(24)), side * math.sin(math.radians(24))
            along, across = v * c + u * s, u * c - v * s
            t = along / 0.62                                       # -1 at the V's foot, 1 at the end of its leg
            half = 0.235 * xp.sqrt(xp.maximum(1.0 - xp.abs(t) ** 2.6, 0.0))
            q = xp.clip(xp.abs(across) / xp.maximum(half, 1e-6), 0.0, 1.0)
            body = xp.sqrt(1.0 - q * q)                            # a round strand
            values.append(xp.where((half > 0) & (q < 1.0), (0.62 - 0.30 * t) * (0.45 + 0.55 * body), 0.0))
    return xp.minimum(_max(values, xp) / 0.86, 1.0)


def chainmail(x, y, p, xp):
    """Linked rings, every one through its four neighbours: rows of rings leaning left and right in turn."""
    r, wire, rise = 0.485 - p.strand / 2, p.strand / 2, 0.5
    values = []
    for row, lean in ((0.0, 1.0), (1.0, -1.0)):
        u0 = _near(x - 0.5 * row, 1.0, xp)
        v0 = _near(y - rise * row, 2 * rise, xp)
        for u in (u0, u0 - xp.where(u0 >= 0, 1.0, -1.0)):
            d = xp.abs(xp.sqrt(u * u + v0 * v0) - r)
            q = xp.clip(d / wire, 0.0, 1.0)
            values.append(xp.where(d < wire, 0.52 + 0.30 * lean * u / r + 0.17 * xp.sqrt(1.0 - q * q), 0.0))
    return _max(values, xp)


# --- scales, waves, tiles ------------------------------------------------------------------------------
def _scales(outline, rise, end, keel):
    """Overlapping scales in staggered rows `rise` apart, each lying over the row below it: `outline(u, v)` =
    the signed distance to one scale's edge, its round or pointed end `end` below its middle."""
    def height(x, y, p, xp):
        values = []
        first = xp.floor(y / rise)
        for k in range(1 + math.ceil(end / rise)):
            row = first + k
            u = _near(x - 0.5 * (row % 2), 1.0, xp)
            v = y - row * rise                          # 0 at the row's middle, its end below
            d = outline(u, v, xp)
            slope = (rise - v) / (rise + end)            # up towards its end, over the row below
            shape = 1.0 - keel[0] * u * u - keel[1] * xp.abs(u)
            values.append(xp.where(d < 0, (0.15 + 0.85 * slope) * shape * _step(d, p.soft, xp), 0.0))
        return _max(values, xp)
    return height


def _round_scale(u, v, xp):
    return xp.where(v < 0, xp.sqrt(u * u + v * v), xp.abs(u)) - 0.5


def _pointed_scale(u, v, xp):
    # two arcs from the scale's sides to its tip, 0.8 below its middle
    R = (0.25 + 0.64) / 1.0
    w = xp.minimum(v, 0.0)
    return xp.maximum(xp.sqrt((xp.abs(u) + R - 0.5) ** 2 + w * w) - R, xp.abs(u) - 0.5)


def waves(x, y, p, xp):
    """Rows of fans of concentric arcs, every row in front of the one above it (the Japanese seigaiha)."""
    rise, out = 0.25, xp.zeros_like(x)
    first = xp.floor(y / rise) + 2                      # the fans that can reach this point, back to front
    for k in range(5):
        row = first - k
        u = _near(x - 0.5 * (row % 2), 1.0, xp)
        v = y - row * rise
        r = xp.sqrt(u * u + v * v)
        t = r / 0.5
        ring = 0.5 - 0.5 * xp.cos(7 * math.pi * t)         # three arcs round a boss
        high = 0.12 + 0.88 * _smooth(ring * 1.5 - 0.2, xp)
        cover = _step(r - 0.5, p.soft, xp)
        out = xp.where(r < 0.5, out * (1 - cover) * (cover > 0) + high * cover, out)
    return out


def cubes(x, y, p, xp):
    """Stacked cubes seen from a corner: a honeycomb of three-sided points."""
    u, v = _honeycomb(x, y, xp)
    R = 1.0 / ROOT3
    return xp.clip(1.0 - _max([(u * math.cos(a) + v * math.sin(a)) / R
                               for a in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)], xp), 0.0, 1.0)


def folds(x, y, p, xp):
    """Folded paper: sharp pleats running in zigzag."""
    zigzag = xp.abs(_near(y, 2.0, xp))                  # 0..1, one leg per Spacing
    return xp.abs(_near(x + 0.62 * zigzag, 1.0, xp)) * 2.0


def star_cross(x, y, p, xp):
    """Eight-pointed stars and the crosses between them, as tiles: the stars higher, a groove `strand` wide round
    every tile."""
    u, v = xp.abs(_near(x, 1.0, xp)), xp.abs(_near(y, 1.0, xp))
    a = 0.5 / math.sqrt(2.0)
    d = xp.minimum(xp.maximum(u, v) - a, (u + v) / math.sqrt(2.0) - a)        # two squares, one turned 45°
    groove = p.strand / 2
    star = _smooth((-d - groove) / p.soft, xp)
    cross = _smooth((d - groove) / p.soft, xp)
    return star * (0.86 + 0.14 * _smooth((-d - groove) / 0.25, xp)) + 0.55 * cross


def petals(x, y, p, xp):
    """The flower of life: circles through each other's middles, their overlaps raised as petals."""
    u, v = _honeycomb(x, y, xp)
    out = None
    for k in range(6):                                  # the petals from here to each of the six neighbours
        a = math.pi * k / 3
        c, s = math.cos(a), math.sin(a)
        along, across = u * c + v * s - 0.5, xp.abs(v * c - u * s)
        # a lens between two arcs of radius 1/sqrt(3) round the two triangles' middles beside it
        d = xp.sqrt(along ** 2 + (across + 1 / (2 * ROOT3)) ** 2) - 1.0 / ROOT3
        depth = xp.clip(-d / (1 / (2 * ROOT3)) - 0.10, 0.0, 1.0)
        h = xp.sqrt(xp.clip(1.0 - (1.0 - depth) ** 2, 0.0, 1.0))
        out = h if out is None else xp.maximum(out, h)
    return out


def arcs(x, y, p, xp):
    """Quarter circles, each square's turned at random: winding tubes that never end (Truchet tiles)."""
    i, j = xp.floor(x), xp.floor(y)
    u, v = x - i, y - j
    wi = i % p.wrap[0] if p.wrap[0] else i
    wj = j % p.wrap[1] if p.wrap[1] else j
    u = xp.where(_hash(wi, wj, p.seed, xp) < 0.5, u, 1.0 - u)
    d = xp.minimum(xp.abs(xp.sqrt(u * u + v * v) - 0.5), xp.abs(xp.sqrt((1 - u) ** 2 + (1 - v) ** 2) - 0.5))
    return xp.sqrt(xp.maximum(1.0 - (d / (p.strand / 2)) ** 2, 0.0))


def hemp_leaf(x, y, p, xp):
    """The hemp leaf of Japanese lattice work (asanoha): a triangular lattice, every triangle divided in three."""
    u, v = _honeycomb(x, y, xp)
    a = xp.arctan2(v, u)
    a = xp.abs(a - math.pi / 3 * xp.round(a / (math.pi / 3)))               # folded onto one of twelve sectors
    r = xp.sqrt(u * u + v * v)
    fx, fy = r * xp.cos(a), r * xp.sin(a)                # x along the bar to a neighbour, y >= 0
    bar = fy                                              # that bar
    spoke = xp.abs(fy * math.cos(math.pi / 6) - fx * math.sin(math.pi / 6))        # to the triangle's middle
    # the third spoke of that triangle, from its middle to the neighbour
    far = xp.abs((fx - 1.0) * math.sin(math.pi / 6) + fy * math.cos(math.pi / 6))
    d = xp.minimum(xp.minimum(bar, spoke), far) - p.strand / 2
    return _step(d, p.soft, xp)


# --- the gaps ------------------------------------------------------------------------------------------
class Triangle(P2.Shape):
    """A hemp leaf's gap: the flat triangle between a bar `side` long and the two spokes from its ends, moved in by
    half their width `bar`; around the middle of its inner circle."""

    def __init__(self, bar, side):
        corners = side * np.array([[-0.5, 0.0], [0.5, 0.0], [0.0, ROOT3 / 6]])
        length = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        middle = (np.roll(length, -1)[:, None] * corners).sum(axis=0) / length.sum()
        inner = side * side * ROOT3 / 6 / length.sum()       # twice the area over the outline
        super().__init__("round", 2 * inner - bar)
        self.kind, self.bar, self.side, self.middle = "flat triangle", float(bar), float(side), float(middle[1])
        self.polygon = (corners - middle) * (inner - bar / 2) / inner

    def key(self):
        return (self.kind, self.bar, self.side)

    def sdf(self, x, y, xp=np):
        return P2.polygon_sdf(x, y, xp.asarray(self.polygon), xp)

    def circumradius(self):
        return float(np.linalg.norm(self.polygon, axis=1).max())

    def extent(self):
        return float(np.abs(self.polygon[:, 0]).max()), float(np.abs(self.polygon[:, 1]).max())

    def area(self):
        x, y = self.polygon[:, 0], self.polygon[:, 1]
        return abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))) / 2

    def describe(self):
        return f"triangles {self.size:.3g} mm wide"


def _trefoil_gaps(strand, step):
    low, high, half = ROOT3 / 6, ROOT3 / 3, ROOT3 / 2
    return (Bulged(_trefoil_radius(strand) * step, step),
            [(0.5, low, 0.0), (0.0, high, 180.0), (0.0, half + low, 0.0), (0.5, half + high, 180.0)], (1.0, ROOT3))


def _cane_gaps(strand, step):
    return (P2.Shape("hexagon", (ROOT3 / 2 - strand) * step, rotation=30.0),
            [(0.0, 0.0, 0.0), (0.5, ROOT3 / 2, 0.0)], (1.0, ROOT3))


def _square_gaps(strand, step):
    return P2.Shape("square", (1.0 - strand) * step), [(0.5, 0.5, 0.0)], (1.0, 1.0)


def _hemp_gaps(strand, step):
    shape, places = Triangle(strand * step, step), []
    reach = ROOT3 / 6 - shape.middle / step                # from a triangle's middle to each of its three gaps'
    for ox, oy in ((0.0, 0.0), (0.5, ROOT3 / 2)):
        for cy, turned in ((ROOT3 / 6, 0.0), (-ROOT3 / 6, math.pi)):      # the triangles above and below a bar
            for m in range(3):
                a = 2 * math.pi * m / 3 + turned
                places.append(((ox + 0.5 + reach * math.sin(a)) % 1.0, (oy + cy - reach * math.cos(a)) % ROOT3,
                               math.degrees(a)))
    return shape, places, (1.0, ROOT3)


# --- the designs ---------------------------------------------------------------------------------------
DESIGNS = {
    "trefoil weave": Design(trefoil, (1.0, ROOT3), 0.24, 0.55, _trefoil_gaps,
                            what="three-armed stars woven over and under each other round three-sided gaps"),
    "cane weave": Design(cane, (1.0, ROOT3), 0.30, 0.43, _cane_gaps,
                         what="strands in three directions round hexagonal gaps, like a cane seat"),
    "plain weave": Design(_draft(PLAIN), (2.0, 2.0), 0.78, 1.0, _square_gaps, what="strands over one, under one"),
    "twill weave": Design(_draft(TWILL), (4.0, 4.0), 0.96, 1.0, _square_gaps,
                          what="over two, under two, a step along in every row, like carbon fibre"),
    "basket weave": Design(_draft(BASKET), (4.0, 4.0), 0.90, 1.0, _square_gaps, what="pairs of strands over pairs"),
    "knit": Design(knit, (1.0, 0.8), steps=False, what="knitted stitches"),
    "chainmail": Design(chainmail, (1.0, 1.0), 0.13, 0.16, steps=False, what="linked rings"),
    "fish scales": Design(_scales(_round_scale, 0.5, 0.5, (0.5, 0.0)), (1.0, 1.0), what="round overlapping scales"),
    "dragon scales": Design(_scales(_pointed_scale, 0.6, 0.8, (0.0, 0.55)), (1.0, 1.2),
                            what="pointed overlapping scales with a ridge"),
    "waves": Design(waves, (1.0, 0.5), what="fans of concentric arcs, the Japanese seigaiha"),
    "cubes": Design(cubes, (1.0, ROOT3), steps=False, what="stacked cubes seen from a corner"),
    "folds": Design(folds, (1.0, 2.0), steps=False, what="folded paper, zigzag pleats"),
    "star and cross": Design(star_cross, (1.0, 1.0), 0.05, 0.2, what="eight-pointed star tiles with crosses between"),
    "petals": Design(petals, (1.0, ROOT3), steps=False, what="the flower of life: six-petalled flowers"),
    "arcs": Design(arcs, (1.0, 1.0), 0.42, 0.95, steps=False, random=True,
                   what="tubes winding at random (Truchet tiles)"),
    "hemp leaf": Design(hemp_leaf, (1.0, ROOT3), 0.10, 0.2, _hemp_gaps,
                        what="the hemp leaf of Japanese lattice work (asanoha)"),
    **GENERATED,
}
