"""Shape optimization of a finished part's stress: Topology Optimization's Shape optimization (FINDINGS "Shape
optimization of the peaks"). After Mattheck's CAO (the growth rule of trees and bones): round by round the part is
analysed (Static Analysis: the stress read at the surface, the hot spots solved again) and its surface moved out where
the stress is over the allowed (strength / Safety factor) and, with `lighten`, in where a member's highest stress is
well under it while the part is safer than asked. The topology optimizer's elements are wider than the radius of a
tight bend between members, so it never sees the peak there (an upright's arm root read safety factor 1.09 where 1.5
was asked): moved out there the part reaches the target for grams.

- The move D (mm, out > 0) lives on samples about h / 2 apart (h: the check's element, the same in every round, so the
  readings compare), a cubic B-spline (`fields.sampled_values`) taken off the part's body before the design space crops
  it (`rebuild`): the design space's faces, Keep, Avoid and every exact piece of the body where D is 0 stay as they were.
- Out: only while the safety factor is under the target (the check decides: over it, what the surface's samples read
  over the limit is where the check does not count it, and a motor mount that had its target moved by a wall bolt for
  ten rounds); GROW x h per unit of excess (stress / allowed - 1), at most GROW_MOST x h a round, kept at full height
  GROW_AROUND x h round each sample over the limit, then smoothed along the surface over GROW_SPREAD x h (smoothed alone
  it came to nothing at a peak an element wide). The check's own peaks (each load case's, the hot spots solved again)
  count within h of where they are: the surface's samples read a tight bend low. Where the design space's face is the
  surface, out does nothing (the crop holds it), so there the move spreads over the thinnest member's width round it
  and the member beside the face gets thicker. Stress within SUPPORT_NEAR x h of a support's faces moves nothing (the
  artificial peaks there, which the check's safety factor leaves out as far).
- In (lighten): only while the safety factor is over (1 + SLACK) x the target, and only where the highest stress
  across the member (within the thinnest member's width) is under LOW of the allowed: in wherever the surface was quiet
  thinned the sides of members in bending (a rocker fell from 2.17 to 1.36). SHRINK x h per unit under LOW, at most
  SHRINK_MOST x h a round, never to a member thinner than the thinnest allowed, never by the faces of supports and loads
  (their bosses), smoothed over SPREAD x h.
- The best round is kept: the lightest whose safety factor reaches OK x the target, else the safest."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .. import fields as F
from ..backend import to_host
from ..grid import Grid
from . import topology as T

VERSION = 2          # bump when the method changes (in the key of saved fits)
GROW = 2.0           # x h: how far out per unit of excess (stress / allowed - 1), a round ...
GROW_MOST = 1.0      # x h: ... at most
GROW_AROUND = 1.0    # x h: a peak's move kept at its full height this far round it ...
GROW_SPREAD = 0.75   # x h: ... then smoothed along the surface over this (a Gaussian's sigma)
SLACK = 0.05         # in only while the part is this much safer than asked
LOW = 0.7            # in where the highest stress across the member is under this share of the allowed ...
SHRINK = 0.5         # x h per unit under LOW, a round ...
SHRINK_MOST = 0.15   # x h: ... at most
SPREAD = 1.5         # x h: the moves in smoothed along the surface over this (sigma)
SUPPORT_NEAR = 3.0   # x h: stress this near a support's faces moves nothing (the check leaves out the elements
                     # touching a held node and two more round them, `analysis._near_supports`)
KEEP_NEAR = 1.0      # x h beyond the skin's reach of the faces of supports and loads: nothing moves in there
BAND = 1.5           # samples: the surface's samples are those up to this far inside it
OK = 0.98            # a round with a safety factor of this x the target reaches it
STILL = 0.01         # x h: a round whose move is nowhere larger ends the fit (settled)
MARGIN = 3.0         # mm round the part's box: how far out the move may reach
MAX_SAMPLES = 24_000_000   # the move's samples at most (coarser than h / 2 beyond: a fine check of a large part)
EDGE = 3             # samples at the faces of the move's grid kept at 0, so its spline is 0 there and beyond
PRECISION = np.float16     # the move is kept and used at this precision: the body a preview reads back is the one analysed


def identity():
    """What the key of a saved fit holds of this method."""
    return (VERSION, GROW, GROW_MOST, GROW_AROUND, GROW_SPREAD, SLACK, LOW, SHRINK, SHRINK_MOST, SPREAD, SUPPORT_NEAR,
            KEEP_NEAR, BAND, OK, STILL, MARGIN, MAX_SAMPLES)


def plan(body, h):
    """The move's samples: a Grid over the part's box and MARGIN round it, h / 2 apart (coarser for a large one)."""
    lo = np.asarray(body.bounds[0], dtype=np.float64) - MARGIN
    hi = np.asarray(body.bounds[1], dtype=np.float64) + MARGIN
    voxel = h / 2
    size = np.ceil((hi - lo) / voxel) + 1 + 2 * EDGE
    if size.prod() > MAX_SAMPLES:
        voxel *= 1.01 * (size.prod() / MAX_SAMPLES) ** (1 / 3)
    lo = lo - EDGE * voxel
    shape = tuple(int(n) for n in np.ceil((hi - lo) / voxel) + 1 + EDGE)
    return Grid.block(lo, voxel, (0, 0, 0), shape)


def _better(best, ok, mass, sf):
    """Whether a round (it reaches the target: ok, its mass and safety factor) beats the best so far
    (ok, mass, sf), or None."""
    if best is None:
        return True
    if ok:
        return not best[0] or mass < best[1]
    return not best[0] and sf > best[2]


class Fit:
    """The part's body and what the fit needs of it on the move's samples, done once. `body`: the part as the node
    shows it; `pre`: its body before the design space crops it; `rebuild(move)`: the part with `move` (a field, mm, out
    > 0) taken off `pre`, cropped as `body` is; `within`: the design space with Keep; `keep`, `avoid`: Keep's and
    Avoid's bodies or None; `conditions`: the supports and loads; `h`: the check's element; `allowed`: MPa;
    `target`: the safety factor asked; `thinnest`: mm, the thinnest member; `reach`: mm, the skin's reach of the faces
    of supports and loads."""

    def __init__(self, body, pre, rebuild, within, keep, avoid, conditions, h, allowed, target, lighten, thinnest,
                 reach, grid=None):
        self.base, self.rebuild = body, rebuild
        self.h, self.allowed, self.target, self.lighten = float(h), float(allowed), float(target), bool(lighten)
        self.thinnest, self.reach = float(thinnest), float(reach)
        self.grid = grid if grid is not None else plan(body, h)
        self.voxel = self.grid.voxel
        self.pre = self.sample(pre)
        floor = self.sample(within)
        if avoid is not None:
            np.maximum(floor, -self.sample(avoid), out=floor)
        self.floor = floor   # (the surface where the crop or Avoid makes it)
        self.keep = self.sample(keep) if keep is not None else None
        supports = [c for c in conditions if c.kind == "fixed"]
        points = T._face_points(supports, self.voxel) if supports else np.zeros((0, 3))
        self.supports = T._face_tree(points) if len(points) else None
        points = T._face_points(list(conditions), self.voxel) if len(conditions) else np.zeros((0, 3))
        self.held = T._face_tree(points) if len(points) else None

    def sample(self, field):
        return np.array(to_host(F.Context(self.grid).eval_full(field)), dtype=np.float32)

    def move_field(self, D):
        return F.sampled_values(D, self.grid.base, self.voxel, name="shape optimization's move")

    def body(self, D):
        """The part moved by D (the part itself where D is 0 everywhere)."""
        return self.base if not np.any(D) else self.rebuild(self.move_field(D))

    def surface(self, D):
        """The moved part's values on the samples, as the crop and Keep make them (Edges' rounding left out)."""
        cur = np.maximum(self.pre - D, self.floor)
        if self.keep is not None:
            np.minimum(cur, self.keep, out=cur)
        return cur

    def view(self, D):
        """A mesh of the moved part for the 3D view (every other sample)."""
        from ..meshing import field_to_mesh
        values = np.ascontiguousarray(self.surface(D)[::2, ::2, ::2])
        return field_to_mesh(values, Grid.block(self.grid.base, 2 * self.voxel, (0, 0, 0), values.shape))

    def step(self, D, analysis, sf):
        """The next round's move (to add to D) from the part's analysis (a Static Analysis Result) and its safety
        factor, and what it did: (step, about)."""
        h, voxel, shape = self.h, self.voxel, self.grid.shape
        cur = self.surface(D)
        band = (cur <= 0) & (cur > -BAND * voxel)
        idx = np.nonzero(band)
        if not len(idx[0]):
            return np.zeros(shape, dtype=np.float32), {"over": 0.0, "blocked": 0.0, "out": 0.0, "in": 0.0}
        pts = self.grid.base + voxel * np.stack(idx, axis=1).astype(np.float64)
        stress = self.sample(analysis.fields["stress"])[idx]
        ratio = stress / self.allowed
        del stress
        if self.supports is not None:   # (no growth for the supports' peaks)
            d, _ = self.supports.query(pts, distance_upper_bound=SUPPORT_NEAR * h)
            ratio = np.where(np.isfinite(d), np.minimum(ratio, 1.0), ratio)
        # the check's own peaks where the samples read less: a peak in a tight bend is higher on the surface than a
        # third of an element in
        rep = analysis.report
        spots = [(c.get("max_away_at"), c.get("max_away")) for c in rep.get("cases") or []]
        spots += [(rep.get("max_away_at"), rep.get("max_away"))]
        spots += [(s.get("at"), s.get("peak")) for s in rep.get("refined") or []]
        tree = cKDTree(pts)
        for at, peak in spots:
            if at is None or peak is None:
                continue
            for i in tree.query_ball_point(np.asarray(at, dtype=np.float64), h):
                ratio[i] = max(ratio[i], float(peak) / self.allowed)
        del tree
        weight = band.astype(np.float32)
        del band

        def along(values, sigma):
            """`values` on the surface's samples smoothed along the surface (a Gaussian, normalized by the samples)."""
            g = np.zeros(shape, dtype=np.float32)
            g[idx] = values
            num = ndimage.gaussian_filter(g, sigma / voxel, truncate=3.0)
            del g
            den = ndimage.gaussian_filter(weight, sigma / voxel, truncate=3.0)
            return np.where(den > 0.02, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
        # out where over the limit: at its full height over about an element round each peak, then smoothed; where
        # the design space's face stops it, over the thinnest member's width round it (the member gets thicker)
        if sf < self.target:
            grow = np.clip(GROW * h * (ratio - 1.0), 0.0, GROW_MOST * h).astype(np.float32)
        else:   # (safe as asked: nothing is over the limit where the check counts it)
            ratio = np.minimum(ratio, 1.0)
            grow = np.zeros(len(ratio), dtype=np.float32)
        on_face = self.floor[idx] >= (self.pre[idx] - D[idx]) - 1e-6
        g = np.zeros(shape, dtype=np.float32)
        g[idx] = np.where(on_face, 0.0, grow)
        g = ndimage.maximum_filter(g, size=2 * int(np.ceil(GROW_AROUND * h / voxel)) + 1)
        if (on_face & (grow > 0)).any():
            b = np.zeros(shape, dtype=np.float32)
            b[idx] = np.where(on_face, grow, 0.0)
            np.maximum(g, ndimage.maximum_filter(b, size=2 * int(np.ceil(self.thinnest / voxel)) + 1), out=g)
            del b
        step = along(g[idx], GROW_SPREAD * h)
        del g
        shrink = np.zeros(1, dtype=np.float32)
        if self.lighten and sf > (1 + SLACK) * self.target:
            # in where the stress is low all round (across the member: the highest within the thinnest member's
            # width), not by the bosses of supports and loads, nor to a member thinner than the thinnest allowed
            radius = int(np.ceil(self.thinnest / voxel))
            r = np.zeros(shape, dtype=np.float32)
            r[idx] = ratio
            local = ndimage.maximum_filter(r, size=2 * radius + 1)[idx]
            del r
            shrink = np.clip(SHRINK * h * (LOW - local), 0.0, SHRINK_MOST * h).astype(np.float32)
            if self.held is not None:
                d, _ = self.held.query(pts, distance_upper_bound=self.reach + KEEP_NEAR * h)
                shrink[np.isfinite(d)] = 0.0
            depth = np.maximum(-cur, 0.0)
            half = ndimage.maximum_filter(depth, size=2 * radius + 1)[idx]
            del depth
            shrink = np.minimum(shrink, np.maximum(half - self.thinnest / 2, 0.0))
            step -= along(shrink, SPREAD * h)
        over = ratio > 1
        about = {"over": float(over.mean()), "blocked": float((on_face & over).sum()) / max(int(over.sum()), 1),
                 "out": float(grow.max()), "in": float(shrink.max())}
        return step, about

    def advance(self, D, step):
        """D moved by `step`, at the precision it is kept in, 0 at the grid's faces."""
        D = (D + step).astype(PRECISION).astype(np.float32)
        for axis in range(3):
            edge = [slice(None)] * 3
            edge[axis] = slice(0, EDGE)
            D[tuple(edge)] = 0.0
            edge[axis] = slice(-EDGE, None)
            D[tuple(edge)] = 0.0
        return D


def run(fit, first, check, rounds, saved=None, save=None, view=None, log=None, cancel=None):
    """The fit's rounds: `first` is the part's own analysis (round 0), `check(body, k)` analyses round k's body (a
    Result, or None when it cannot: the fit stops there). `saved`: a state to go on from (`state`), `rounds`: the most
    moves in all. `save(state)` is called after every round (a Stop loses at most one), `view(mesh)` with the moved
    part, `log(text)` with a line per round, `cancel()` between the steps. Returns the state and the best round's
    (body, analysis or None: a best round from `saved`). The state's `blocked`: the share of the surface over the limit
    in the last round that lies on the design space's faces (0: none over it)."""
    shape = fit.grid.shape
    history, best, done, blocked = [], None, False, 0.0
    D = np.zeros(shape, dtype=np.float32)
    best_D, best_body, best_res = D, fit.base, first
    k = 0
    if saved is not None:
        history = [tuple(float(v) for v in row) for row in np.asarray(saved["history"]).reshape(-1, 4)]
        for row in history:   # (which rounds reached the target is worked out again, the same way)
            ok = row[1] >= OK * fit.target
            if _better(best, ok, row[2], row[1]):
                best = (ok, row[2], row[1])
        best_D = np.asarray(saved["moves"], dtype=np.float32)
        blocked = float(saved["blocked"]) if "blocked" in saved else 0.0
        best_body, best_res = (fit.base, first) if int(saved["best"]) == 0 else (fit.body(best_D), None)
        D = np.asarray(saved["next"], dtype=np.float32)
        k = len(history)
    best_round = int(saved["best"]) if saved is not None else 0

    def state(next_D):
        return {"moves": best_D.astype(PRECISION), "next": (next_D if next_D is not None else best_D).astype(PRECISION),
                "settled": np.array(done), "history": np.asarray(history, dtype=np.float64).reshape(-1, 4),
                "best": np.array(best_round), "blocked": np.array(blocked),
                "grid": np.array([*fit.grid.base, fit.voxel, *shape], dtype=np.float64),
                "h": np.array(fit.h), "version": np.array(VERSION)}
    while True:
        if cancel is not None:
            cancel()
        if k == 0:
            body, res = fit.base, first
        else:
            body = fit.body(D)
            res = check(body, k)
        if res is None:   # (the analysis failed: the best so far stays)
            break
        rep = res.report
        sf, mass, deflection = float(rep["min_safety"]), float(rep["mass"]), float(rep["max_displacement"])
        history.append((k, sf, mass, deflection))
        ok = sf >= OK * fit.target
        if _better(best, ok, mass, sf):
            best, best_round, best_D, best_body, best_res = (ok, mass, sf), k, D, body, res
        if cancel is not None:
            cancel()
        # (the next move is worked out also after the last round: raising Rounds then goes on from it exactly)
        step, about = fit.step(D, res, sf)
        blocked = about["blocked"] if about["over"] > 0 else 0.0
        if log is not None:
            log(f"round {k}: safety factor {sf:.3g}, mass {mass:.4g} g, deflection {deflection:.3g} mm; next out up "
                f"to {about['out']:.2f} mm, in up to {about['in']:.2f} mm"
                + (f" ({about['blocked']:.0%} of the surface over the limit lies on the design space's faces)"
                   if about["over"] > 0 and about["blocked"] > 0 else ""))
        if float(np.abs(step).max()) < STILL * fit.h:
            done = True
            break
        D = fit.advance(D, step)
        del step
        if k >= rounds:
            break
        k += 1
        if save is not None:
            save(state(D))
        if view is not None:
            view(fit.view(D))
    final = state(None if done else D)
    if save is not None:
        save(final)
    return final, best_body, best_res


def finished(state, rounds):
    """Whether a saved fit has nothing left to do with `rounds` moves at most."""
    return bool(state["settled"]) or len(np.asarray(state["history"]).reshape(-1, 4)) - 1 >= rounds


def grid_of(state):
    g = np.asarray(state["grid"], dtype=np.float64)
    return Grid.block(g[:3], float(g[3]), (0, 0, 0), tuple(int(n) for n in g[4:7]))
