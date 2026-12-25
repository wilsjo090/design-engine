"""plane.py: exact 2D signed distances on a raster (< 0 inside), and what is made from them."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure


class Raster:
    def __init__(self, lo, hi, step=0.25):
        self.lo, self.step = np.asarray(lo, float), step
        self.n = tuple(np.ceil((np.asarray(hi, float) - lo) / step).astype(int) + 1)
        self.X, self.Z = np.meshgrid(*[self.lo[k] + step * np.arange(self.n[k]) for k in range(2)], indexing="ij")

    def capsule(self, a, ra, b, rb):
        """The hull of two discs (iq's uneven capsule): a leg from a to b, its half width ra to rb."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a; L = np.linalg.norm(d); d = d / L
        x = np.abs((self.X - a[0]) * -d[1] + (self.Z - a[1]) * d[0]); y = (self.X - a[0]) * d[0] + (self.Z - a[1]) * d[1]
        s = (ra - rb) / L; c = np.sqrt(1 - s * s)
        k = -s * x + c * y
        return np.where(k < 0, np.hypot(x, y) - ra, np.where(k > c * L, np.hypot(x, y - L) - rb, x * c + y * s - ra))

    def polygon(self, p):
        """Signed distance of the closed polygon p (n, 2)."""
        p = np.asarray(p, float); q = np.roll(p, -1, axis=0)
        best = np.full(self.n, 1e9); inside = np.zeros(self.n, bool)
        for a, b in zip(p, q):
            e = b - a; w0, w1 = self.X - a[0], self.Z - a[1]
            t = np.clip((w0 * e[0] + w1 * e[1]) / max(e @ e, 1e-12), 0, 1)
            best = np.minimum(best, np.hypot(w0 - t * e[0], w1 - t * e[1]))
            if a[1] != b[1]:
                cross = (a[1] > self.Z) != (b[1] > self.Z)
                inside ^= cross & (self.X < (b[0] - a[0]) * (self.Z - a[1]) / (b[1] - a[1]) + a[0])
        return np.where(inside, -best, best)

    def lines(self, s, level):
        """The level line of s as dense points."""
        out = []
        for c in measure.find_contours(s, level):
            seg = np.diff(c, axis=0); m = np.maximum(np.ceil(np.linalg.norm(seg, axis=1) / 0.2).astype(int), 1)
            out.append(np.vstack([c[i] + seg[i] * (np.arange(m[i]) / m[i])[:, None] for i in range(len(seg))]))
        return np.vstack(out) * self.step + self.lo

    def distance(self, s, level=0.0):
        """s made a true distance to its level line."""
        d = cKDTree(self.lines(s, level)).query(np.column_stack([self.X.ravel(), self.Z.ravel()]), workers=4)[0].reshape(self.n)
        return np.where(s < level, -d, d)

    def closed(self, s, r):
        """The solid s < 0 with every inside corner rounded to r (a disc of r rolled round it from outside)."""
        return self.distance(s, r) + r

    def opened(self, s, r):
        """The solid with every outside corner rounded to r."""
        return -self.closed(-s, r)

    def soft(self, s, mm):
        """The outline's corners made curvature continuous: smoothed over mm."""
        return ndimage.gaussian_filter(s, mm / self.step, mode="nearest")

    def at(self, s, x, z):
        """s at points (cubic), for x (nx,), z (nz,) -> (nx, nz), or same-shaped arrays."""
        if np.ndim(x) == 1 and np.ndim(z) == 1:
            x, z = np.meshgrid(x, z, indexing="ij")
        return ndimage.map_coordinates(s, [(x - self.lo[0]) / self.step, (z - self.lo[1]) / self.step], order=3, mode="nearest")
