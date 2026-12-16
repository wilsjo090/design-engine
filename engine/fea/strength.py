"""Topology Optimization's strength mode (Optimize for: strength): the lightest design whose stress stays under a limit
(the material's strength / Safety factor) in every load case. On the compliance optimizer's Problem and pieces (filter,
projection, skin and Keep solid, Extrude along, Symmetry, Max thickness and Max section, the multigrid solves, states,
the coarse start, the live view): FINDINGS, "Stress-based topology optimization" and "Optimize for strength".

- the stiffness is SIMP rho^3 of the eroded design (`Optimizer.carrying`), as the compliance optimizer's: with the design
  itself the members came out thinner than Min thickness and the node thickened them 78%;
- per element the von Mises stress at its centre for solid material, relaxed by xc^RELAX (qp-relaxation: grey elements
  count less, or the empty ones' stress holds them back), over the elements at least half in the design space and not
  within NEAR elements of a support or a loaded node (a bolt hole's rim, where no layout lowers it: with it in the limit
  the wall bracket's constraint stayed 17-33% over while the volume fell anyway);
- all load cases in one P-norm, scaled every iteration by highest / P-norm (damped, Le et al. 2010) so that it tracks
  the highest; its gradient by one adjoint solve per case (checked against central differences: within 0.03%);
- MMA (`mma.py`), the volume as the objective, from the full design space with moves of MOVE: from half full with 0.1 it
  emptied everything at once while the limit was far, and grey material's relaxed stress kept falling as it emptied,
  until the part fell apart; the projection sharper every BETA_EVERY iterations, or sooner when the design has settled.
Max thickness and Max section are a second constraint of the MMA (`Optimizer._local_constraint`). Smoothness, Prefer and
pruning dead ends while optimizing are not part of it (the volume objective empties what carries nothing anyway)."""
from types import SimpleNamespace

import numpy as np

from .. import trace
from ..backend import to_host
from . import topology as T
from .analysis import _near_supports
from .element import elasticity, strain_matrix
from .mma import MMA
from .model import ConditionError
from .solver import NotConverged, _slabs, gather, scatter

VERSION = 1           # bump when the method changes (in the topology key): saved results are then ignored
P_NORM = 8.0          # the P-norm of the elements' stress / limit
RELAX = 0.5           # qp-relaxation: an element's stress counts its carrying density^RELAX
DAMP = 0.5            # the P-norm's scaling to the highest stress: this much of the newest ratio each iteration
MOVE = 0.03           # MMA's largest step of a design variable
BETA_EVERY = 30       # iterations at a projection sharpness before it doubles ...
BETA_MAX = 16.0       # ... up to this
NEAR = 2              # elements: within this of a support or a loaded node the stress is not limited
SOLVE_TOL = 1e-3      # the solves' tolerance (the compliance optimizer's 1e-2 is too loose for stresses)
SETTLE_WINDOW = 10    # settled: over this many iterations at the sharpest projection ...
SETTLE_VOLUME = 0.01  # ... the volume within this share of itself ...
SETTLE_LIMIT = 0.01   # ... and the highest stress within this share of the limit (the sharpness rises early so too,
SETTLE_AFTER = 15     # after this many iterations at it)
MAX_ITERATIONS = 300  # Max iterations' auto (the compliance optimizer's: T.MAX_ITERATIONS); runs settled at 140-210
CARRYING = True       # stiffness and stress of the eroded design (`Optimizer.carrying`); False = of the design itself,
                      # whose stress is the finished part's more nearly: the rounded L-bracket was at 18% of the design
                      # space where the eroded one settles at 33%, then at sharpness 16 members thinner than an element
                      # broke the load path (40,000 MPa; FINDINGS "Optimize for strength")
GPU_BYTES_PER_CASE = 64   # per element and load case beside the compliance optimizer's: adjoints, stresses, loads

VM = np.zeros((6, 6))     # sigma^T VM sigma = von Mises^2 (Voigt order, as `element.elasticity`)
VM[:3, :3] = -0.5
VM[np.arange(3), np.arange(3)] = 1.0
VM[np.arange(3, 6), np.arange(3, 6)] = 3.0


def identity():
    """What the topology key holds of this method."""
    return (VERSION, P_NORM, RELAX, DAMP, MOVE, BETA_EVERY, BETA_MAX, NEAR, SOLVE_TOL) + (() if CARRYING else ("design",))


def is_strength(state):
    """Whether a saved state is the strength mode's."""
    return state is not None and "goal" in state and str(state["goal"]) == "strength"


def over_limit(state):
    """Whether a strength state ended with its highest stress over the limit (no shape in the design space holds it)."""
    if not is_strength(state) or "stress_history" not in state:
        return False
    records = np.asarray(state["stress_history"]).reshape(-1, 3)
    return bool(len(records)) and float(records[-1][1]) > SETTLE_LIMIT


def stress_line(state):
    """The note's words on a strength state's highest stress, or ''."""
    if not is_strength(state) or "stress_history" not in state:
        return ""
    records = np.asarray(state["stress_history"]).reshape(-1, 3)
    if not len(records):
        return ""
    return f"highest stress on the optimizer's elements {records[-1][0]:.3g} MPa (limit {float(state['allow']):.3g})"


class StrengthOptimizer(T.Optimizer):
    """Runs a strength mode optimization: as `topology.Optimizer` (state, run, handover, density, live view), its
    step another one."""

    def __init__(self, problem, allow, state=None, max_iterations=MAX_ITERATIONS, callback=None):
        p = problem
        xp = p.xp
        if not allow > 0:
            raise ConditionError("the stress limit must be more than 0")
        super().__init__(problem, state, max_iterations, callback)   # (no state: full, as Keep is the whole space)
        self.allow = float(allow)
        self.solve_tol = SOLVE_TOL
        self.count = int(xp.sum(p.free))
        if not self.count:
            raise ConditionError("nothing to optimize: the skin at supports and loads (and Keep) fills the design space")
        phi = np.asarray(to_host(p.phi))
        near = _near_supports(SimpleNamespace(phi=phi, fixed=np.asarray(to_host(p.fixed))), reach=NEAR)
        loaded = np.abs(np.asarray(to_host(p.force))).sum(axis=(0, -1)) > 0
        near |= _near_supports(SimpleNamespace(phi=phi, fixed=loaded[..., None]), reach=NEAR)
        mask = (phi >= 0.5) & ~near
        if not mask.any():
            raise ConditionError(f"every element is within {NEAR} of a support or load: a finer Detail gives the "
                                 f"stress room to be limited")
        self.mask = xp.asarray(mask, dtype=np.float64)
        self.SB = xp.asarray(elasticity(p.material.E, p.material.nu) @ strain_matrix() / p.grid.h)   # (6, 24)
        self.VM = xp.asarray(VM)
        self.local = bool(p.local_sigma or p.section_sigma)
        m = 2 if self.local else 1
        self.mma, self.c, self.records, self.lams = None, None, [], None
        if state is not None:
            self.mma = MMA.restored(state, self.count, m, xp)
            self.c = float(state["stress_c"]) if "stress_c" in state else None
            if "stress_history" in state:
                self.records = [tuple(r) for r in np.asarray(state["stress_history"]).reshape(-1, 3)]
            if "lam" in state and np.asarray(state["lam"]).size:
                lam = np.asarray(state["lam"])
                self.lams = [xp.asarray(v, dtype=np.float64) for v in (lam[None] if lam.ndim == 4 else lam)]
        if self.mma is None:
            self.mma = MMA(self.count, m, MOVE)

    # --- the stress and its gradient ---------------------------------------------------------------
    def _stress(self, u):
        """The von Mises stress (nx, ny, nz) at the element centres for solid material, of displacements u."""
        xp, shape = self.p.xp, self.p.grid.shape
        out = xp.empty(shape, dtype=np.float64)
        for x0, x1 in _slabs(shape, 8 * (24 + 2 * 6), xp):
            s0 = gather(u, x0, x1, shape).reshape(-1, 24) @ self.SB.T
            vm = xp.sqrt(xp.maximum(xp.sum((s0 @ self.VM) * s0, axis=1), 1e-30))
            out[x0:x1] = vm.reshape(x1 - x0, shape[1], shape[2])
        return out

    def _adjoint_load(self, u, w):
        """d(sum_e w_e vm_e^2 / 2)/du for weights w (nx, ny, nz): every element's sum of w_e (VM s0_e)^T SB."""
        xp, shape = self.p.xp, self.p.grid.shape
        f = xp.zeros(tuple(n + 1 for n in shape) + (3,), dtype=np.float64)
        for x0, x1 in _slabs(shape, 8 * (2 * 24 + 3 * 6), xp):
            s0 = gather(u, x0, x1, shape).reshape(-1, 24) @ self.SB.T
            Fe = (w[x0:x1].reshape(-1, 1) * (s0 @ self.VM)) @ self.SB
            scatter(f, Fe.reshape(x1 - x0, shape[1], shape[2], 8, 3), x0, x1, shape)
        return f

    def _adjoint(self, H, f, lam0, callback):
        try:
            return H.solve(f, u0=lam0, tol=self.solve_tol, callback=callback, maxiter=1000)[0]
        except NotConverged as err:   # (as `_solve`: near the tolerance is good enough for a step)
            if H.dtype != np.float64 or not err.residual <= T.SOLVE_NEAR * self.solve_tol:
                raise
            return err.u

    def evaluate(self, solver_callback=None):
        """(volume fraction, its gradient, [stress constraint g = c P-norm / limit - 1, (Max thickness / section's)],
        their gradients, highest stress MPa, compliance of the carrying design) of the design variables."""
        p = self.p
        xp = p.xp
        xt, xb = self.physical(self.x)
        xv = p.filter_empty(self.x)
        xc = self.carrying(xv, xb) if CARRYING else xb
        scale, rho = self._scale(xc)
        warm = self.power if self.iteration >= T.WARM_LMAX_AFTER else []
        with trace.span("solve", xp=xp):
            try:
                H, us, _ = self._solve(scale, self.u, solver_callback, warm)
            except NotConverged:
                if not warm:
                    raise
                H, us, _ = self._solve(scale, self.u, solver_callback, [])
        self.power = H.power
        self.u = us
        level = H.exact or H.levels[0]
        compliance = float(sum(xp.sum(xp.asarray(scale, dtype=np.float64) * level.unit_energies(u)) for u in us))
        eta = xc.astype(np.float64) ** RELAX
        weight = self.mask * eta / self.allow          # relaxed stress / limit = weight x von Mises
        vms = [self._stress(u) for u in us]
        total = sum(float(xp.sum((weight * vm) ** P_NORM)) for vm in vms)
        pnorm = total ** (1.0 / P_NORM)
        top = max(float(xp.max(weight * vm)) for vm in vms)
        ratio = top / max(pnorm, 1e-300)
        self.c = ratio if self.c is None else DAMP * ratio + (1 - DAMP) * self.c
        g = self.c * pnorm - 1.0
        # its gradient by the carrying densities xc: through the relaxation, and through the stiffness by an adjoint
        # solve per load case (lambda^T dK/dxc u, from two energies: unit_energies(lam +- u))
        E = p.material.E
        dscale = p.grid.h * T.PENAL * rho.astype(np.float64) ** (T.PENAL - 1) * (E - T.EMIN * E) * p.phi
        dg = xp.zeros(p.grid.shape, dtype=np.float64)
        relax = RELAX * xp.maximum(xc.astype(np.float64), 1e-9) ** (RELAX - 1) * self.mask / self.allow
        lams = []
        for k, (u, vm) in enumerate(zip(us, vms)):
            dg_dt = self.c * max(pnorm, 1e-300) ** (1 - P_NORM) * (weight * vm) ** (P_NORM - 1)
            dg += dg_dt * relax * vm
            f = self._adjoint_load(u, dg_dt * weight / vm)
            with trace.span("adjoint", xp=xp):
                lam = self._adjoint(H, f, None if self.lams is None else self.lams[k], solver_callback)
            del f
            lams.append(lam)
            cross = 0.25 * (level.unit_energies(lam + u) - level.unit_energies(lam - u))
            dg -= dscale * cross.reshape(p.grid.shape)
        self.lams = lams
        del vms, H
        # through `carrying` (the eroded design and THIN_SHARE of the rest) and the filter, as the compliance's
        slope = T.project_slope(xt, self.beta)
        dgx = xp.where(p.free, dg, 0.0)
        if CARRYING:
            dg = ((1 - T.THIN_SHARE) * p.filter_empty_transpose(dgx * T.project_slope(xv, self.beta, T.ERODED))
                  + T.THIN_SHARE * p.filter_transpose(dgx * slope))
        else:
            dg = p.filter_transpose(dgx * slope)
        dv = p.filter_transpose(xp.where(p.free, p.phi / p.total, 0.0) * slope)
        gs, dgs = [g], [dg]
        if self.local:
            g2, dg2 = self._local_constraint(xb)
            gs.append(g2)
            dgs.append(p.filter_transpose(xp.where(p.free, dg2, 0.0) * slope))
        if p.mirror:
            dv, dgs = p.symmetric(dv), [p.symmetric(d) for d in dgs]
        if p.extrude is not None:
            dv, dgs = p.along(dv), [p.along(d) for d in dgs]
        return p.volume(xb), dv, gs, dgs, top * self.allow, compliance

    # --- one iteration -----------------------------------------------------------------------------
    def step(self, solver_callback=None):
        """One iteration. Returns (compliance of the carrying design, volume fraction, largest change)."""
        p = self.p
        xp = p.xp
        before, dv, gs, dgs, top, compliance = self.evaluate(solver_callback)
        free = p.free
        xf = self.x[free].astype(np.float64)
        with trace.span("mma", xp=xp):
            new = self.mma.update(xf, 100.0 * before, 100.0 * dv[free], gs, [d[free] for d in dgs], 0.0, 1.0)
        x = self.x.astype(np.float64)
        x[free] = new
        x = xp.clip(x, 0.0, 1.0).astype(p.dtype)
        if p.mirror:
            x = p.symmetric(x)
        if p.extrude is not None:
            x = p.along(x)
        change = float(xp.max(xp.abs(x - self.x)[free]))
        self.x = x
        self.iteration += 1
        self.since_beta += 1
        volume = p.volume(self.physical(self.x)[1])
        self.history.append((compliance, volume, change, self.beta))
        self.records.append((top, gs[0], self.c))
        settled = self._settled()
        if self.beta < BETA_MAX and (self.since_beta >= BETA_EVERY or (settled and self.since_beta >= SETTLE_AFTER)):
            self.beta = min(2 * self.beta, BETA_MAX)
            self.since_beta = 0
            self.mma = MMA(self.count, self.mma.m, MOVE)    # (fresh asymptotes for the sharper projection)
        elif self.beta >= BETA_MAX and settled:
            self.done = self.settled = True
        if self.iteration >= self.max_iterations:
            self.done = True
        return compliance, volume, change

    def _settled(self):
        """The design has stopped changing at this projection sharpness (MMA keeps some variables moving its whole
        step for ever: the largest change says nothing here): the volume steady and the highest stress at the limit,
        or steadily over it (no shape in the design space holds it: `over_limit`)."""
        if self.since_beta < SETTLE_WINDOW or len(self.records) < SETTLE_WINDOW:
            return False
        volumes = [h[1] for h in self.history[-SETTLE_WINDOW:]]
        if max(volumes) - min(volumes) > SETTLE_VOLUME * sum(volumes) / len(volumes):
            return False
        gs = [r[1] for r in self.records[-SETTLE_WINDOW:]]
        return max(abs(g) for g in gs) <= SETTLE_LIMIT or (min(gs) > SETTLE_LIMIT and max(gs) - min(gs) <= SETTLE_LIMIT)

    @property
    def over_limit(self):
        return bool(self.records) and self.records[-1][1] > SETTLE_LIMIT

    # --- the rest as the compliance optimizer's, with this one's own state ---------------------------
    def handover(self):
        out = super().handover()
        out.update(records=list(self.records), c=self.c)
        return out

    def take_over(self, handover):
        super().take_over(handover)
        self.records, self.c = list(handover.get("records", [])), handover.get("c")
        self.mma = MMA(self.count, self.mma.m, MOVE)
        return self

    def state(self, stopped=False):
        out = super().state(stopped)
        out.update(self.mma.state())
        out.update(goal=np.array("strength"), allow=np.array(self.allow),
                   stress_history=np.asarray(self.records, dtype=np.float64).reshape(-1, 3))
        if self.c is not None:
            out["stress_c"] = np.array(self.c)
        if self.lams is not None and not self.settled:   # (a resumed run then takes the same steps)
            out["lam"] = (np.asarray(to_host(self.lams[0]), dtype=np.float64) if len(self.lams) == 1 else
                          np.stack([np.asarray(to_host(v), dtype=np.float64) for v in self.lams]))
        return out

    def summary(self):
        line = super().summary()
        if self.records:
            line += f" · highest stress on the optimizer's elements {self.records[-1][0]:.3g} MPa (limit {self.allow:.3g})"
        return line
