"""Grown and random designs for Relief Pattern: height maps 0..1 that never repeat, another one for every Seed.

As in engine/designs.py a design is a function of a point (x, y) in Spacings, on numpy or CuPy arrays. What is random
comes from a hash of the whole-numbered cell a point lies in, taken after `wrap`: so a sample needs nothing but its own
position (blocks and whole grids agree), and a face that closes around closes the pattern too.

Four designs are grown first (`prepare`): lines that push each other to an even distance (the Swift-Hohenberg
equation: brain coral, fingerprints, sand ripples) and Penrose's tiles. What they make is a small array over
the whole face, read at every sample.
"""
import math

import numpy as np

from .design_tools import ROOT3, Design, _hash, _honeycomb, _max, _rolls, _smooth, _strand

ROW = ROOT3 / 2         # between two rows of a honeycomb of points 1 apart
FINE = 10               # samples per Spacing of a grown pattern


# --- random points, cells and noise --------------------------------------------------------------------
def _points(x, y, p, xp, fine=1, jitter=0.35, seed=0):
    """The points of a honeycomb lattice, `fine` per Spacing, each moved by up to `jitter` of their distance, near
    every sample: 15 times (dx, dy, a, b, c): from the sample to the point in 1 / fine Spacings, and three random numbers
    0..1 of the point's own (a and b moved it)."""
    x, y = x * fine, y * fine
    across, up = 2 * p.wrap[0] * fine, round(p.wrap[1] * fine / ROW)
    middle, out = xp.round(y / ROW), []
    for dj in (-2, -1, 0, 1, 2):
        j = middle + dj
        half = 0.5 * (j % 2)
        first = xp.round(x - half)
        kj = j % up if up else j
        for di in (-1, 0, 1):
            i = first + di
            ki = 2 * (i + half)
            ki = ki % across if across else ki
            a, b, c = _rolls(ki, kj, p.seed + seed, xp)
            out.append((i + half - x + jitter * (2 * a - 1), j * ROW - y + jitter * (2 * b - 1), a, b, c))
    return out


def _nearest(points, xp):
    """The nearest of `points`."""
    best = None
    for q in points:
        d = q[0] * q[0] + q[1] * q[1]
        if best is None:
            best, low = q, d
        else:
            closer = d < low
            low = xp.where(closer, d, low)
            best = tuple(xp.where(closer, a, b) for a, b in zip(q, best))
    return best


def _edges(points, near, xp):
    """For every one of `points` how far a sample is from the line half way between it and the `near`est one (large for
    that one itself): the smallest is the distance to the edge of the sample's Voronoi cell."""
    for dx, dy, *_ in points:
        ex, ey = dx - near[0], dy - near[1]
        long = xp.sqrt(ex * ex + ey * ey)
        yield xp.where(long > 1e-6, 0.5 * ((dx + near[0]) * ex + (dy + near[1]) * ey) / xp.maximum(long, 1e-6), 1e3)


def _least(values, xp):
    out = None
    for v in values:
        out = v if out is None else xp.minimum(out, v)
    return out


def _noise(x, y, across, p, xp, seed=0):
    """Smooth random values about -1..1 with blobs `across` = (along x, along y) Spacings large (gradient noise)."""
    at = []
    for v, size, wrap in zip((x, y), across, p.wrap):
        n = max(2, round(wrap / size)) if wrap else 0
        v = v * (n / wrap if n else 1.0 / size)
        first = xp.floor(v)
        t = v - first
        at.append((first, t, t * t * t * (t * (t * 6 - 15) + 10), n))
    (i, u, s, n), (j, v, t, m) = at
    corner = []
    for di in (0, 1):
        for dj in (0, 1):
            ki, kj = i + di, j + dj
            a = 2 * math.pi * _hash(ki % n if n else ki, kj % m if m else kj, p.seed + seed, xp)
            corner.append((u - di) * xp.cos(a) + (v - dj) * xp.sin(a))
    low, high = corner[0] + (corner[1] - corner[0]) * t, corner[2] + (corner[3] - corner[2]) * t
    return 1.4 * (low + (high - low) * s)


def _layers(x, y, across, p, xp, octaves=3, seed=0):
    """Noise with `octaves` layers of finer detail, about -1..1."""
    total, by = 0.0, 1.0
    for k in range(octaves):
        total = total + by * _noise(x, y, (across / 2 ** k, across / 2 ** k), p, xp, seed + 17 * k)
        by *= 0.5
    return total / 1.35


# --- grown patterns ------------------------------------------------------------------------------------
def _waves_of(size):
    """The Fourier wave numbers of a tile `size` Spacings large: (kx, ky, k^2), 1 = a wave per Spacing."""
    n = [max(8, round(s * FINE)) for s in size]
    kx = np.fft.fftfreq(n[0], size[0] / n[0])[:, None]
    ky = np.fft.fftfreq(n[1], size[1] / n[1])[None, :]
    return kx, ky, kx * kx + ky * ky


def _ripen(u, k2, steps, drive=0.35):
    """Lines 1 Spacing apart grown out of `u` (periodic): the Swift-Hohenberg equation, stepped in Fourier space."""
    from scipy import fft
    k2 = k2[:, :u.shape[1] // 2 + 1]
    by = 1.0 / (1.0 - (drive - (1.0 - k2) ** 2))
    for _ in range(steps):
        u = np.clip(u, -1.0, 1.0)                        # (a wild start would run away)
        u = fft.irfft2(fft.rfft2(u - u ** 3, workers=4) * by, s=u.shape, workers=4)
    return u


def _combed(size, seed, swirl, steps):
    """Lines 1 Spacing apart that follow a direction: along x at swirl 0, turning all over at 1."""
    kx, ky, k2 = _waves_of(size)
    random = np.random.default_rng(seed)
    noise = np.fft.fft2(random.standard_normal(k2.shape))
    long = np.sqrt(np.maximum(k2, 1e-12))
    # the direction: half the angle of a smooth random vector, so that lines meet in loops and forks, as on a finger
    blobs = np.exp(-k2 * 2 * (math.pi * 1.6) ** 2)
    turn = np.fft.ifft2(np.fft.fft2(random.standard_normal(k2.shape) + 1j * random.standard_normal(k2.shape)) * blobs)
    turn /= np.sqrt((np.abs(turn) ** 2).mean()) + 1e-12
    way = 0.5 * np.angle((1.0 - swirl) * 1.6 + swirl * turn)
    out, total = np.zeros(k2.shape), np.zeros(k2.shape)
    across, count = np.arctan2(ky, kx), 18
    ring = np.exp(-((long - 1.0) / 0.18) ** 2)
    for k in range(count):                               # noise combed in each of 18 directions, blended by the direction
        a = math.pi * k / count
        beam = np.exp(-(np.sin(across - a - math.pi / 2) / 0.22) ** 2)
        weight = np.exp(-(np.sin(way - a) / 0.14) ** 2)
        out += weight * np.fft.ifft2(noise * ring * beam).real
        total += weight
    out /= total
    return _ripen(0.5 * out / out.std(), k2, steps)


def _tile_of(p, low, high):
    """The size of a grown pattern: round a face that closes its length, else enough for the face (it repeats after
    that: 16, 32 or 64 Spacings, so that a little more Offset or Frame does not grow another one)."""
    return tuple(float(w) if w else min((s for s in (16.0, 32.0) if s >= b - a), default=64.0)
                 for w, a, b in zip(p.wrap, low, high))


def _even(u, k2):
    """The lines' heights made the same everywhere, -1..1: over the height they have within half a Spacing or so."""
    around = np.fft.ifft2(np.fft.fft2(u * u) * np.exp(-k2 * 2 * (math.pi * 0.45) ** 2)).real
    return np.asarray(u / np.sqrt(2 * np.maximum(around, 0.1 * (u * u).mean())), dtype=np.float32)


def _grow_coral(p, low, high):
    size = _tile_of(p, low, high)
    k2 = _waves_of(size)[2]
    u = _ripen(np.random.default_rng(p.seed).standard_normal(k2.shape) * 0.3, k2, 90)
    return _even(u, k2), (0.0, 0.0), size


def _grow_fingerprint(p, low, high):
    size = _tile_of(p, low, high)
    return _even(_combed(size, p.seed, p.vary, 40), _waves_of(size)[2]), (0.0, 0.0), size


def _grow_ripples(p, low, high):
    """The ripples with a quarter wave's shift beside them (2 numbers): so the phase is known, for a steep lee side."""
    size = _tile_of(p, low, high)
    u = _combed(size, p.seed, 0.55 * p.vary, 60)
    ky = np.fft.fftfreq(u.shape[1])[None, :]
    turned = np.fft.ifft2(np.fft.fft2(u) * (2.0 * (ky > 0) + (ky == 0)))
    turned /= np.sqrt((np.abs(turned) ** 2).mean())
    return np.asarray(np.stack([turned.real, turned.imag], axis=-1), dtype=np.float32), (0.0, 0.0), size


def _read(p, x, y, xp):
    """What was grown (p.tile) at x, y: a cubic B-spline of its samples, smooth between them; a list per number."""
    tile, at = p.tile, []
    if xp is not np:
        tile = xp.asarray(tile)
    for v, size, n in zip((x, y), p.size, tile.shape):
        v = v * (n / size)
        first = xp.floor(v)
        t = v - first
        s = 1 - t
        by = (s ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6, (3 * s ** 3 - 6 * s * s + 4) / 6, t ** 3 / 6)
        first = first.astype(xp.int64)
        at.append([((first + k - 1) % n, by[k]) for k in range(4)])
    flat = tile.reshape(tile.shape[0] * tile.shape[1], -1)
    out = [0.0] * flat.shape[1]
    for i, a in at[0]:
        for j, b in at[1]:
            index, weight = i * tile.shape[1] + j, a * b
            for k in range(len(out)):
                out[k] = out[k] + weight * flat[index, k]
    return out


def lines(x, y, p, xp):
    """Round ridges along grown lines, the valleys between them as wide everywhere."""
    return _ridge(_read(p, x, y, xp)[0], p, xp)


def _ridge(u, p, xp):
    level = -math.cos(math.pi * min(p.strand, 0.95))              # so that a ridge is `strand` wide
    t = xp.clip((u + level) / (1.0 + level), 0.0, 1.0)
    return xp.sqrt(t * (2 - t)) * _smooth(t * 5, xp)


def coral(x, y, p, xp):
    """Brain coral: ridges that wind and fork, a groove along the top of each."""
    u = _read(p, x, y, xp)[0]
    return _ridge(u, p, xp) - 0.34 * _smooth((u - 0.76) / 0.20, xp)


def ripples(x, y, p, xp):
    """Wind ripples in sand: long backs and a short steep side, forking here and there."""
    a, b = _read(p, x, y, xp)
    size = xp.sqrt(a * a + b * b)
    phase = xp.arctan2(b, a) / (2 * math.pi)
    t = phase - xp.floor(phase)
    # up over three quarters of the way, down over the last quarter
    high = xp.where(t < 0.74, 0.5 - 0.5 * xp.cos(math.pi * t / 0.74), 0.5 + 0.5 * xp.cos(math.pi * (t - 0.74) / 0.26))
    return 0.45 + (high - 0.45) * _smooth(size / 0.7, xp)


# --- cells ---------------------------------------------------------------------------------------------
def cracks(x, y, p, xp):
    """Dried mud: plates whose rims curl up, wandering cracks between them and finer ones across them."""
    wx, wy = x + 0.07 * _noise(x, y, (0.5, 0.5), p, xp, 41), y + 0.07 * _noise(x, y, (0.5, 0.5), p, xp, 43)
    points = _points(wx, wy, p, xp, jitter=0.45 * p.vary)
    near = _nearest(points, xp)
    d = _least(_edges(points, near, xp), xp)
    groove, soft = p.strand / 2, max(p.soft, 0.02)
    plate = _smooth((d - groove) / soft, xp)
    own = near[4]
    rim = xp.exp(-xp.maximum(d - groove, 0.0) / 0.13)
    top = 0.64 + 0.16 * own + 0.20 * rim + 0.05 * _noise(x, y, (0.35, 0.35), p, xp, 47)
    small = _points(wx, wy, p, xp, 2, 0.45 * p.vary, 7)
    e = _least(_edges(small, _nearest(small, xp), xp), xp) / 2
    hair = (1 - _smooth(e / max(0.35 * p.strand, 0.01), xp)) * (own > 0.62)
    return plate * (top - 0.22 * hair)


def basalt(x, y, p, xp):
    """Six-sided columns broken off at different heights, their tops a little askew."""
    points = _points(x, y, p, xp, jitter=0.0)
    near = _nearest(points, xp)

    def top(q):
        lean = 0.14 * p.vary * (q[0] * (2 * q[2] - 1) + q[1] * (2 * q[3] - 1))
        return 0.94 - 0.86 * p.vary * q[4] + lean
    own = out = top(near)
    chamfer = max(p.soft, 0.02)
    for q, d in zip(points, _edges(points, near, xp)):
        other = top(q)
        t = _smooth(d / chamfer, xp)
        out = xp.minimum(out, xp.where(other < own, other + (own - other) * t, own))
    d = _least(_edges(points, near, xp), xp)
    return xp.maximum(out - 0.05 * (1 - _smooth(d / 0.05, xp)), 0.0)


def hammered(x, y, p, xp):
    """Hammered metal: round dents that meet in sharp ridges."""
    out = None
    for dx, dy, _, _, c in _points(x, y, p, xp, jitter=0.45 * p.vary):
        h = (dx * dx + dy * dy) / 0.55 + 0.22 * p.vary * c
        out = h if out is None else xp.minimum(out, h)
    return xp.clip(out, 0.0, 1.0)


def veins(x, y, p, xp):
    """A leaf's veins: thick ones, thinner ones between them and a fine net between those."""
    wx, wy = x + 0.08 * _noise(x, y, (0.9, 0.9), p, xp, 41), y + 0.08 * _noise(x, y, (0.9, 0.9), p, xp, 43)
    values, swell = [], 0.0
    for fine, wide, high, seed in ((1, 1.0, 1.0, 0), (2, 0.55, 0.66, 11), (5, 0.30, 0.36, 23)):
        points = _points(wx, wy, p, xp, fine, 0.42 * p.vary, seed)
        d = _least(_edges(points, _nearest(points, xp), xp), xp) / fine
        half = wide * p.strand / 2
        t = xp.clip(d / half, 0.0, 1.0)
        values.append(high * xp.sqrt(1 - t * t) * 0.85 + high * 0.15 * (1 - _smooth(d / (3 * half), xp)))
        if fine == 2:
            swell = 0.16 * _smooth(d / 0.2, xp)
    return xp.maximum(_max(values, xp), swell)


def crumpled(x, y, p, xp):
    """Paper crumpled and smoothed out: flat facets that meet in sharp folds, smaller ones across them."""
    total = 0.0
    for fine, by, seed in ((1, 0.68, 0), (2, 0.32, 31)):
        u, v = x * fine, y * fine
        across, up = 2 * p.wrap[0] * fine, round(p.wrap[1] * fine / ROW)
        j0 = xp.floor(v / ROW)
        i0 = xp.floor(u - 0.5 * v / ROW)
        corner = {}
        for dj in range(-1, 3):
            for di in range(-1, 3):
                i, j = i0 + di, j0 + dj
                ki, kj = 2 * i + j, j
                ki, kj = (ki % across if across else ki), (kj % up if up else kj)
                move = 0.34 * p.vary
                a, b, c = _rolls(ki, kj, p.seed + seed, xp)
                corner[di, dj] = (i + 0.5 * j - u + move * (2 * a - 1), j * ROW - v + move * (2 * b - 1), c)
        best, high = None, None
        for dj in range(-1, 2):
            for di in range(-1, 2):
                for a, b, c in ((corner[di, dj], corner[di + 1, dj], corner[di, dj + 1]),
                                (corner[di + 1, dj], corner[di + 1, dj + 1], corner[di, dj + 1])):
                    wa, wb = b[0] * c[1] - c[0] * b[1], c[0] * a[1] - a[0] * c[1]
                    wc = a[0] * b[1] - b[0] * a[1]
                    area = wa + wb + wc
                    low = xp.minimum(xp.minimum(wa, wb), wc) / area
                    h = (wa * a[2] + wb * b[2] + wc * c[2]) / area
                    if best is None:
                        best, high = low, h
                    else:
                        better = low > best
                        best, high = xp.where(better, low, best), xp.where(better, h, high)
        total = total + by * high
    return xp.clip((total - 0.12) / 0.76, 0.0, 1.0)


# --- land, wood, machines, knots -----------------------------------------------------------------------
def terraces(x, y, p, xp):
    """Hills cut into flat steps, as a map's height lines."""
    levels, e = 7.0, 0.02

    def land(a, b):
        return levels * (0.5 + 0.62 * _layers(a, b, 6.0, p, xp, 3))
    h = land(x, y)
    slope = xp.sqrt((land(x + e, y) - h) ** 2 + (land(x, y + e) - h) ** 2) / e
    step = xp.floor(h)
    # each step's slope as wide as the others', whatever the hill's own slope
    rise = _smooth((h - step) / xp.maximum(slope * max(p.soft, 0.02), 1e-6), xp)
    return xp.clip((step - 1 + rise) / levels, 0.0, 1.0)


def craters(x, y, p, xp):
    """The moon: craters of all sizes with raised rims, the small ones younger than the large."""
    flat = 0.62
    ground = flat + 0.07 * _layers(x, y, 2.5, p, xp, 4, 60)
    for fine, share, seed in ((1, 0.8, 0), (2, 0.45, 10), (4, 0.38, 20)):
        cover, shape = 0.0, 0.0
        for dx, dy, _, _, c in _points(x, y, p, xp, fine, 0.33, seed):
            size = xp.minimum(c / share, 1.0)                       # (each c below `share` has a crater)
            r = 0.17 + 0.33 * size * size
            t = xp.sqrt(dx * dx + dy * dy) / r
            deep = (c < share) * r / 0.5 / fine ** 0.75
            bowl = -0.50 * (1 - _smooth((t - 0.25) / 0.70, xp))
            rim = 0.30 * xp.where(t < 1, _smooth((t - 0.66) / 0.34, xp), 1 - _smooth((t - 1) / 0.75, xp))
            shape = shape + deep * (bowl + rim)
            cover = xp.maximum(cover, (c < share) * (1 - _smooth((t - 0.65) / 0.35, xp)))
        ground = ground + 0.8 * cover * (flat - ground) + shape
    return xp.clip(ground, 0.0, 1.0)


def wood(x, y, p, xp):
    """Wood grain: long lines that flow round knots."""
    long, wide = 15.0, 7.0                              # one knot at most in every such field
    n = [max(1, round(w / s)) if w else 0 for w, s in zip(p.wrap, (long, wide))]
    a, b = (w / k if k else s for w, k, s in zip(p.wrap, n, (long, wide)))
    i0, j0 = xp.floor(x / a), xp.floor(y / b)
    y1 = y + 0.9 * p.vary * _noise(x, y, (9.0, 3.0), p, xp, 5) + 0.25 * p.vary * _noise(x, y, (3.0, 1.2), p, xp, 6)
    grain, rings = y1, 0.0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = i0 + di, j0 + dj
            ki, kj = (i % n[0] if n[0] else i), (j % n[1] if n[1] else j)
            h = _rolls(ki, kj, p.seed + 70, xp) + (_hash(ki, kj, p.seed + 71, xp),)
            there = h[0] < 0.75 * p.vary
            dx, dy = (x - (i + 0.2 + 0.6 * h[1]) * a) / 2.2, y1 - (j + 0.2 + 0.6 * h[2]) * b
            r2, size = dx * dx + dy * dy, 0.5 + 0.8 * h[3]
            r = xp.sqrt(r2)
            pull = xp.minimum(1.0, size * size / xp.maximum(r2, 1e-9)) * _smooth(2.0 - r / 2.2, xp) * there
            grain = grain - dy * pull
            rings = rings + 3.0 * xp.maximum(size - r, 0.0) * there
    t = grain + rings
    t = t - xp.floor(t)
    fibre = 0.05 * _noise(x, y, (2.5, 0.12), p, xp, 8)
    high = xp.where(t < 0.82, 0.35 + 0.65 * _smooth(t / 0.82, xp), 1.0 - 0.65 * _smooth((t - 0.82) / 0.18, xp))
    return xp.clip(high * 0.92 + fibre, 0.0, 1.0)


def panels(x, y, p, xp):
    """A spaceship's hull: plates of all sizes at different heights, some with ribs, bolts or a hatch."""
    big = 3.0
    wx, wy = (round(w / big) if w else 0 for w in p.wrap)
    i = xp.floor(x / big)
    ki = i % wx if wx else i
    v = y + big * _hash(ki, xp.zeros_like(i), p.seed + 1, xp)      # each column of fields starts at another height
    j = xp.floor(v / big)
    kj = j % wy if wy else j
    x0, y0 = i * big, j * big
    x1, y1 = x0 + big, y0 + big
    code, live = xp.ones_like(x), xp.ones_like(x, dtype=bool)
    name = ki * 4096 + 2048                             # (a field's name; each part's own number in `code`)
    for depth in range(5):                              # halve it again and again, across its longer side
        w, h = x1 - x0, y1 - y0
        first, second, _ = _rolls(name + code, kj, p.seed + 10 * depth + 3, xp)
        live = live & (xp.maximum(w, h) > 0.62) & ((second > 0.14) | (depth < 2))
        at = 0.5 + 0.34 * p.vary * (first - 0.5)
        side = w * (0.85 + 0.3 * second) > h
        cut = xp.where(side, x0 + at * w, y0 + at * h)
        above = xp.where(side, x, v) > cut
        x0, x1 = xp.where(live & side & above, cut, x0), xp.where(live & side & ~above, cut, x1)
        y0, y1 = xp.where(live & ~side & above, cut, y0), xp.where(live & ~side & ~above, cut, y1)
        code = xp.where(live, 2 * code + above, code)
    pick = _rolls(name + code, kj, p.seed + 90, xp)
    dx, dy = xp.minimum(x - x0, x1 - x), xp.minimum(v - y0, y1 - v)
    w, h = x1 - x0, y1 - y0
    small = xp.minimum(w, h)
    corner = 0.10 * (pick[2] > 0.6)                     # some with cut corners
    d = xp.minimum(xp.minimum(dx, dy), (dx + dy - corner) / math.sqrt(2.0)) - p.strand / 2
    soft = max(p.soft, 0.02)
    high = 0.42 + 0.14 * xp.floor(4 * pick[0])
    along = xp.where(w > h, x - x0, v - y0)
    span = xp.maximum(w, h)
    # ribs across the plate, a hatch in its middle, bolts in its corners
    count = xp.maximum(xp.round(span / 0.17), 1.0)
    t = along / span * count
    rib = _smooth((0.25 - xp.abs(t - xp.floor(t) - 0.5)) * span / count / soft + 0.5, xp)
    ribs = -0.26 * rib * _smooth((d - 0.10) / soft, xp)
    hatch = 0.16 * xp.where(pick[2] > 0.5, 1.0, -1.0) * _smooth((d - 0.26 * small) / soft, xp)
    bolt = xp.sqrt((dx - 0.13) ** 2 + (dy - 0.13) ** 2)
    bolts = 0.16 * _smooth((0.05 - bolt) / soft + 0.5, xp)
    kind = pick[1]
    more = xp.where(kind < 0.24, ribs, xp.where(kind < 0.44, hatch, xp.where((kind < 0.72) & (small > 0.45), bolts, 0.0)))
    return xp.clip(_smooth(d / soft, xp) * (high + more), 0.0, 1.0)


def tangle(x, y, p, xp):
    """Cords that wander over and under each other and never end: six-sided tiles, each cord entering at the
    middle of one side and leaving by another, picked at random."""
    u, v = _honeycomb(x, y, xp)
    ki, kj = xp.round(2 * (x - u)), xp.round((y - v) / ROW)
    ki = ki % (2 * p.wrap[0]) if p.wrap[0] else ki
    kj = kj % round(p.wrap[1] / ROW) if p.wrap[1] else kj
    turn = xp.floor(6 * _hash(ki, kj, p.seed, xp)) * (math.pi / 3)
    kind, over = _hash(ki, kj, p.seed + 1, xp), xp.where(_hash(ki, kj, p.seed + 2, xp) < 0.5, 1.0, -1.0)
    c, s = xp.cos(turn), xp.sin(turn)
    u, v = u * c + v * s, v * c - u * s

    def bend(k):            # from side k - 1 to side k + 1: round the middle of the tile beyond side k
        a = math.pi * k / 3
        return xp.sqrt((u - math.cos(a)) ** 2 + (v - math.sin(a)) ** 2) - ROW

    def turnback(k):        # from side k to side k + 1: round the corner between them
        a = math.pi * k / 3 + math.pi / 6
        return xp.sqrt((u - math.cos(a) / ROOT3) ** 2 + (v - math.sin(a) / ROOT3) ** 2) - 0.5 / ROOT3

    def cord(across, lift=0.0):
        return _strand(across, p.strand, lift, p.soft, xp)
    # two bends that cross once, and a turn back beside them
    meet = 1 - _smooth(xp.sqrt(u * u + (v - (ROW - math.sqrt(0.5))) ** 2) / 0.42, xp)
    one = _max([cord(bend(1), over * meet), cord(bend(2), -over * meet), cord(turnback(4))], xp)
    # a straight cord with a bend across it on either side of the middle
    mid = 1 - _smooth(xp.sqrt(u * u + v * v) / 0.42, xp)
    two = _max([cord(v, over * mid), cord(bend(0), -over * mid), cord(bend(3), -over * mid)], xp)
    # a straight cord between two turns back
    three = _max([cord(v), cord(turnback(1)), cord(turnback(4))], xp)
    return xp.where(kind < 0.55, one, xp.where(kind < 0.85, two, three))


def _lay_penrose(p, low, high):
    """Penrose's two rhombs from low to high (de Bruijn's way: a rhomb for every crossing of five sets of lines), sorted into
    squares half a Spacing large: for each square the rhombs that reach into it: middle x, y, their sides' directions
    (numbers 0..4), and which of the two it is."""
    way = np.exp(2j * math.pi * np.arange(5) / 5)
    shift = np.random.default_rng(p.seed).random(4)      # which part of the tiling: any, each as likely
    shift = np.append(shift, -shift.sum())               # (their sum 0: Penrose's own tiling, not a cousin of it)
    a, b = np.asarray(low, dtype=float) - 1.5, np.asarray(high, dtype=float) + 1.5
    reach = np.array([a, [a[0], b[1]], [b[0], a[1]], b]) @ [1, 1j] / 2.5       # that region among the lines
    found = []
    for r in range(5):
        for s in range(r + 1, 5):
            spans = [(np.real(reach * np.conj(way[k])) + shift[k]) for k in (r, s)]
            kr, ks = (np.arange(math.floor(v.min()) - 3, math.ceil(v.max()) + 4) for v in spans)
            kr, ks = (k.ravel() for k in np.meshgrid(kr, ks, indexing="ij"))
            # where line kr of set r crosses line ks of set s
            z = 1j * ((kr - shift[r]) * way[s] - (ks - shift[s]) * way[r]) / np.imag(np.conj(way[r]) * way[s]) * -1
            middle = (kr + 0.5) * way[r] + (ks + 0.5) * way[s] - shift @ way      # (lying where its lines do)
            for k in range(5):
                if k not in (r, s):
                    middle = middle + np.ceil(np.real(z * np.conj(way[k])) + shift[k]) * way[k]
            inside = ((middle.real > a[0] - 1) & (middle.real < b[0] + 1) & (middle.imag > a[1] - 1) & (middle.imag < b[1] + 1))
            n = int(inside.sum())
            found.append(np.column_stack([middle.real[inside], middle.imag[inside], np.full(n, r), np.full(n, s),
                                          np.full(n, float(s - r in (1, 4)))]))
    rhombs = np.concatenate(found)
    count = np.ceil((b - a) * 2).astype(int)
    half = 0.5 * np.stack([np.abs(way[rhombs[:, 2].astype(int)].real) + np.abs(way[rhombs[:, 3].astype(int)].real),
                           np.abs(way[rhombs[:, 2].astype(int)].imag) + np.abs(way[rhombs[:, 3].astype(int)].imag)], axis=1)
    first = np.floor((rhombs[:, :2] - half - a) * 2).astype(int)
    last = np.floor((rhombs[:, :2] + half - a) * 2).astype(int)
    square, which = [], []
    for i in range(int((last - first).max()) + 1):
        for j in range(int((last - first).max()) + 1):
            at = first + [i, j]
            ok = np.all((at <= last) & (at >= 0) & (at < count), axis=1)
            square.append(at[ok] @ [count[1], 1])
            which.append(np.flatnonzero(ok))
    square, which = np.concatenate(square), np.concatenate(which)
    order = np.argsort(square, kind="stable")
    square, which = square[order], which[order]
    place = np.arange(len(square)) - np.searchsorted(square, square)
    table = np.full((count[0] * count[1], int(place.max()) + 1, 5), [1e6, 1e6, 0, 1, 0], dtype=np.float32)
    table[square, place] = rhombs[which]
    return table.reshape(*count, -1), tuple(a), tuple(count / 2)


def penrose(x, y, p, xp):
    """Penrose's tiles: two rhombs that fill the plane without ever repeating, the wide ones higher."""
    tile = p.tile if xp is np else xp.asarray(p.tile)
    n, m, deep = tile.shape
    i = xp.clip(xp.floor((x - p.start[0]) * 2), 0, n - 1).astype(xp.int64)
    j = xp.clip(xp.floor((y - p.start[1]) * 2), 0, m - 1).astype(xp.int64)
    turn = 2 * math.pi / 5 * np.arange(5)
    cos, sin = xp.asarray(np.cos(turn)), xp.asarray(np.sin(turn))
    flat, at = tile.reshape(n * m, deep), i * m + j
    best, wide = None, None
    for k in range(0, deep, 5):
        dx, dy = x - flat[at, k], y - flat[at, k + 1]
        r, s = flat[at, k + 2].astype(xp.int64), flat[at, k + 3].astype(xp.int64)
        area = xp.abs(cos[r] * sin[s] - sin[r] * cos[s])
        # how far inside the rhomb's sides, both pairs
        d = xp.minimum(0.5 * area - xp.abs(dx * sin[s] - dy * cos[s]), 0.5 * area - xp.abs(dx * sin[r] - dy * cos[r]))
        if best is None:
            best, wide = d, flat[at, k + 4]
        else:
            better = d > best
            best, wide = xp.where(better, d, best), xp.where(better, flat[at, k + 4], wide)
    d = best - p.strand / 2
    crown = xp.clip(d / 0.25, 0.0, 1.0)
    return _smooth(d / max(p.soft, 0.02), xp) * (0.45 + 0.35 * wide + 0.20 * xp.sqrt(crown * (2 - crown)))


GENERATED = {
    "brain coral": Design(coral, (1.0, 1.0), 0.70, 0.9, steps=False, random=True, prepare=_grow_coral,
                          what="ridges that wind and fork, a groove along each"),
    "fingerprint": Design(lines, (1.0, 1.0), 0.55, 0.9, steps=False, random=True, vary=True, prepare=_grow_fingerprint,
                          what="even lines that turn in loops and whorls"),
    "sand ripples": Design(ripples, (1.0, 1.0), steps=False, random=True, vary=True, prepare=_grow_ripples,
                           what="wind ripples, one side steep"),
    "cracked earth": Design(cracks, (1.0, ROOT3), 0.07, 0.25, random=True, vary=True,
                            what="plates of dried mud with curled rims"),
    "basalt": Design(basalt, (1.0, ROOT3), random=True, vary=True, what="six-sided columns of random heights"),
    "hammered": Design(hammered, (1.0, ROOT3), steps=False, random=True, vary=True, what="dents of a hammer in metal"),
    "leaf veins": Design(veins, (1.0, ROOT3), 0.12, 0.3, steps=False, random=True, vary=True,
                         what="veins with ever finer ones between them"),
    "crumpled paper": Design(crumpled, (1.0, ROOT3), steps=False, random=True, vary=True, what="sharp random folds"),
    "terraces": Design(terraces, (1.0, 1.0), random=True, what="hills in flat steps, as on a map"),
    "craters": Design(craters, (1.0, ROOT3), steps=False, random=True, what="the moon's"),
    "wood grain": Design(wood, (1.0, 1.0), steps=False, random=True, vary=True, what="long lines that flow round knots"),
    "hull panels": Design(panels, (3.0, 3.0), 0.06, 0.2, random=True, vary=True,
                          what="a spaceship's plates, ribs, bolts and hatches"),
    "Penrose tiles": Design(penrose, (1.0, 1.0), 0.06, 0.25, random=True, prepare=_lay_penrose, closes=False,
                            what="two rhombs that never repeat; every Seed another part of their endless tiling"),
    "tangle": Design(tangle, (1.0, ROOT3), 0.21, 0.27, random=True, what="cords over and under each other at random"),
}
