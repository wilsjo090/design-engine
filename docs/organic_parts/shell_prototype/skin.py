"""skin.py: a part's walls as one rounded skin, and curves on it. The design space's outside (its hollow filled, its bores plugged) with
every outside edge rounded to R; a point of the part belongs to the skin point straight above it, so whatever is drawn on the skin
goes round the walls' corners as a folded strip does, with nothing to join there."""
import os
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
import brgen2 as B

WORK = 12


class Skin:
    def __init__(self, design, cavity, eyes, R=10.0, out=5.0, vx=0.5, lo=(-96.0, -42.0, -124.0), hi=(96.0, 42.0, 42.0), ends=((0, -69.0, 69.0), (2, -97.0, 99.0)), cache=None, say=print):
        self.cavity, self.R, self.vx, self.lo = cavity, R, vx, np.array(lo, float)
        n = tuple(np.ceil((np.array(hi) - lo) / vx).astype(int) + 1); self.n = n
        if cache and os.path.exists(cache):
            z = np.load(cache); self.D, self.O, self.E = z["D"], z["O"], z["E"]
        else:
            from engine import fields as F, backend
            from engine.grid import Grid
            ax = [self.lo[k] + vx * np.arange(n[k]) for k in range(3)]
            D = np.array(backend.to_host(F.Context(Grid.block(self.lo, vx, (0, 0, 0), n), xp=backend.cupy()).eval_full(design)), np.float32)
            X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32)
            D = np.minimum(D, cavity(X) - 1.0)
            for mid, k, r in eyes:                         # its bores plugged, flush with the wall
                o = [j for j in range(3) if j != k]; s = np.hypot(X[..., o[0]] - mid[o[0]], X[..., o[1]] - mid[o[1]]) - r - 1.0
                D = np.minimum(D, np.maximum(s, np.abs(X[..., k] - mid[k]) - 4.0))
            for k, a, b in ends:                           # and on past its open ends, which are no edges of the skin
                i = np.clip(np.arange(n[k]), int(round((a - lo[k]) / vx)), min(int(round((b - lo[k]) / vx)), n[k] - 1)); D = np.take(D, i, axis=k)
            D = np.maximum(D, np.max([np.maximum(X[..., k] - (hi[k] - 10.0), lo[k] + 10.0 - X[..., k]) for k in range(3)], axis=0))      # (closed well inside the grid: the ball that softens the inside corners rolls round it)
            def rounded(r):                                # (a CAD fillet's facets smoothed away; a sharp inside corner stays inside the design space)
                q = B.opened(D, self.lo, vx, r).astype(np.float32); return np.maximum(ndimage.gaussian_filter(q, 1.5 / vx), q - 0.12)
            self.E, self.O = rounded(R), rounded(out)      # what the depth is measured from, and the part's own outside
            self.D = ndimage.gaussian_filter(B.closed(self.E, self.lo, vx, 8.0).astype(np.float32), 1.0 / vx); say("skin made")      # what the outline is folded round: soft in inside corners too
            if cache: np.savez(cache, D=self.D, O=self.O, E=self.E)
        self.G = [g.astype(np.float32) for g in np.gradient(self.D, vx)]
        self.C, self.Co, self.Ce = (ndimage.spline_filter(q, 3, output=np.float32) for q in (self.D, self.O, self.E))
        v, t, _, _ = measure.marching_cubes(self.D, 0.0)
        self.v, self.t = self.onto(v * vx + self.lo), t; off = np.abs(self.depth(self.v)).max(); assert off < 0.05, f"the skin is {off:.2f} mm off itself"
        self.tree = cKDTree(self.v)

    def _at(self, p): return ((np.asarray(p, float) - self.lo) / self.vx).reshape(-1, 3).T

    def depth(self, p):
        """The distance to the skin, < 0 under it."""
        return ndimage.map_coordinates(self.C, self._at(p), order=3, prefilter=False, mode="nearest").reshape(np.shape(p)[:-1])

    def faces(self, p):
        """The distances to the part's own outside and to what its depth is measured from, < 0 in it."""
        q = self._at(p); return [ndimage.map_coordinates(c, q, order=3, prefilter=False, mode="nearest").reshape(np.shape(p)[:-1]) for c in (self.Co, self.Ce)]

    def normal(self, p):
        q = self._at(p); n = np.stack([ndimage.map_coordinates(g, q, order=1, mode="nearest") for g in self.G], -1)
        return (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)).reshape(np.shape(p))

    def onto(self, p, steps=3):
        p = np.array(p, float)
        for _ in range(steps): p = p - self.depth(p)[..., None] * self.normal(p)
        return p

    # curves on the skin ------------------------------------------------------------------------------------------------------
    def line(self, nodes, soft, h=1.2, rounds=30, step=2.5):
        """The fairest curve on the skin through nodes (n, 3): its ends stay, the ones between are held by a spring `soft` (its bending
        in the skin least; a curve with no nodes between is a straight line on the unfolded skin). Returns (points, index of each node)."""
        nodes = self.onto(nodes); soft = np.broadcast_to(soft, max(len(nodes) - 2, 0)); parts = [np.linspace(a, b, max(int(np.linalg.norm(b - a) / h), 4) + 1)[:-1] for a, b in zip(nodes, nodes[1:])]
        x = self.onto(np.vstack(parts + [nodes[-1:]])); at = np.r_[0, np.cumsum([len(p) for p in parts])]
        for _ in range(rounds):
            x, at = even(x, h, x[at]); n = len(x); hh = np.linalg.norm(np.diff(x, axis=0), axis=1).mean()
            t = np.gradient(x, axis=0); b = np.cross(self.normal(x), t); b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
            k = (b[1:-1] * (x[2:] - 2 * x[1:-1] + x[:-2])).sum(1) / hh ** 2
            A = np.zeros((n - 2 + len(at) - 2, n)); i = np.arange(n - 2); A[i, i], A[i, i + 1], A[i, i + 2] = 1 / hh ** 2, -2 / hh ** 2, 1 / hh ** 2
            y = np.r_[-k, np.zeros(len(at) - 2)]
            for j, q in enumerate(at[1:-1]):
                c = soft[j]; A[n - 2 + j, q] = c; y[n - 2 + j] = c * float(b[q] @ (nodes[j + 1] - x[q]))
            d = np.zeros(n); d[1:-1] = np.linalg.lstsq(A[:, 1:-1], y, rcond=None)[0]; big = np.abs(d).max(); d *= min(1.0, step / max(big, 1e-9))
            x = self.onto(x + d[:, None] * b)
            if big < 0.01: break
        return even(x, h, x[at])

    # outlines on the skin ----------------------------------------------------------------------------------------------------
    def contour(self, s, level):
        """The line s = level as dense points."""
        q = s[self.t] - level; cut = (q.min(1) < 0) & (q.max(1) >= 0); q, t = q[cut], self.t[cut]; ends = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            x = (q[:, a] < 0) != (q[:, b] < 0); w = np.where(x, q[:, a] / np.where(x, q[:, a] - q[:, b], 1), np.nan)
            ends.append(self.v[t[:, a]] + w[:, None] * (self.v[t[:, b]] - self.v[t[:, a]]))
        e = np.stack(ends, 1); order = np.argsort(np.isnan(e[..., 0]), axis=1, kind="stable"); e = np.take_along_axis(e, order[..., None], 1)[:, :2]
        w = np.linspace(0, 1, 5)[:-1]; return (e[:, None, 0] * (1 - w)[None, :, None] + e[:, None, 1] * w[None, :, None]).reshape(-1, 3)

    def distance(self, s, level=0.0):
        p = self.contour(s, level)
        if not len(p): return np.where(s < level, -99.0, 99.0)
        d = cKDTree(p).query(self.v, workers=WORK)[0]; return np.where(s < level, -d, d)

    def areas(self, on):
        """The connected areas of the skin's vertices where `on`: a number each, -1 elsewhere."""
        import scipy.sparse as sp, scipy.sparse.csgraph as cg
        e = np.vstack([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]]); e = e[on[e].all(1)]
        _, lab = cg.connected_components(sp.coo_matrix((np.ones(len(e), bool), e.T), shape=(len(on),) * 2), directed=False)
        lab = np.where(on, lab, -1); u = np.unique(lab[on]); return np.where(on, np.searchsorted(u, lab), -1), len(u)


def even(x, h, keep):
    """The polyline x at even steps of about h, with a point at each of `keep` (points on it, in order)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; j = [0]
    for p in keep[1:-1]: j.append(j[-1] + 1 + int(np.linalg.norm(x[j[-1] + 1:-1] - p, axis=1).argmin()))
    j.append(len(x) - 1); at, out = [0], []
    for a, b in zip(j, j[1:]):
        m = max(int(round((s[b] - s[a]) / h)), 2); out.append(s[a] + (s[b] - s[a]) * np.arange(m) / m); at.append(at[-1] + m)
    q = np.r_[np.concatenate(out), s[-1]]; return np.stack([np.interp(q, s, x[:, k]) for k in range(3)], 1), np.array(at)
