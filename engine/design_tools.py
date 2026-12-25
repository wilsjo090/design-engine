"""What Relief Pattern's designs are written with (engine/designs.py: woven, scaled and tiled ones;
engine/generated.py: grown and random ones): the Design record, what it is drawn with (Params), and functions of
points in the plane, on numpy or CuPy arrays (`xp`)."""
import math

import numpy as np

ROOT3 = math.sqrt(3.0)


class Params:
    """What a design is drawn with, in Spacings: `strand` (its strands' width), `soft` (the steps' slope), and
    for a random design the seed, the lengths after which it closes around (0: it does not), how irregular it is
    (`vary` 0..1) and what its `prepare` made: `tile`, an array over `size` Spacings from `start` on."""

    def __init__(self, strand=0.0, soft=0.05, seed=0, wrap=(0, 0), vary=0.7, tile=None, size=(0, 0), start=(0, 0)):
        self.strand, self.soft, self.seed, self.wrap = float(strand), max(float(soft), 1e-6), int(seed), tuple(wrap)
        self.vary, self.tile, self.size, self.start = float(vary), tile, tuple(size), tuple(start)


class Design:
    """`height(x, y, params, xp)`; `cell`: what repeats, in Spacings. `strand`: the usual width of its strands,
    bars or grooves (0: it has none), `most`: the widest that can be drawn. `gaps(strand, step)`: the holes it leaves,
    `step` mm apart: (the shape in mm, [(x, y, turn in degrees)] in Spacings, what of them repeats), or None.
    `steps`: whether its height has steps, for Softness to slope. `random`: it takes a Seed; `vary`: and a
    Randomness. `prepare(params, low, high)`: what `height` reads at points from low to high, worked out once:
    (array, start, size). `closes`: whether it can close around a face."""

    def __init__(self, height, cell, strand=0.0, most=1.0, gaps=None, steps=True, random=False, vary=False, prepare=None,
                 closes=True, what=""):
        self.height, self.cell, self.strand, self.most = height, cell, strand, most
        self.gaps, self.steps, self.random, self.vary, self.what = gaps, steps, random, vary, what
        self.prepare, self.closes = prepare, closes


# --- helpers -------------------------------------------------------------------------------------------
def _smooth(t, xp):
    t = xp.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _step(d, soft, xp):
    """1 well inside an outline (signed distance d, negative inside), 0 at it and outside."""
    return _smooth(-d / soft, xp)


def _near(v, period, xp):
    """v moved by whole periods to within half a period of 0."""
    return v - period * xp.round(v / period)


def _max(values, xp):
    out = None
    for v in values:
        out = v if out is None else xp.maximum(out, v)
    return out


def _mix(i, j, seed, xp):
    """64 random bits for every whole-numbered cell (arrays of floats), the same each time on numpy and CuPy."""
    a = i.astype(xp.int64).astype(xp.uint64) * xp.uint64(0x9E3779B97F4A7C15)
    b = j.astype(xp.int64).astype(xp.uint64) * xp.uint64(0xC2B2AE3D27D4EB4F)
    h = a ^ b ^ xp.uint64((int(seed) * 0x165667B19E3779F9 + 0x632BE59BD9B4E019) % 2 ** 64)
    h = (h ^ (h >> xp.uint64(30))) * xp.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> xp.uint64(27))) * xp.uint64(0x94D049BB133111EB)
    return h ^ (h >> xp.uint64(31))


def _hash(i, j, seed, xp):
    """A number 0..1 for every whole-numbered cell."""
    return (_mix(i, j, seed, xp) >> xp.uint64(11)).astype(xp.float64) / 2.0 ** 53


def _rolls(i, j, seed, xp):
    """Three numbers 0..1 for every whole-numbered cell, for the price of one."""
    h, low = _mix(i, j, seed, xp), xp.uint64(2 ** 21 - 1)
    return tuple(((h >> xp.uint64(by)) & low).astype(xp.float64) / 2.0 ** 21 for by in (43, 22, 1))


def _honeycomb(x, y, xp):
    """(x, y) from the nearest point of the honeycomb lattice (neighbours 1 apart, rows along x)."""
    u, v = _near(x, 1.0, xp), _near(y, ROOT3, xp)
    u2, v2 = _near(x - 0.5, 1.0, xp), _near(y - ROOT3 / 2, ROOT3, xp)
    first = u * u + v * v <= u2 * u2 + v2 * v2
    return xp.where(first, u, u2), xp.where(first, v, v2)


def _strand(v, width, lift, soft, xp):
    """The height of a flat strand with rounded edges: v across it, lift -1 (under) .. 1 (over)."""
    t = xp.clip(xp.abs(v) / (width / 2), 0.0, 1.0)
    crown = xp.sqrt(1.0 - t ** 4)
    top = 0.56 + 0.32 * lift
    return xp.where(xp.abs(v) < width / 2, top * _step(xp.abs(v) - width / 2, min(soft, width / 4), xp) * 0.88
                    + 0.12 * crown, 0.0)
