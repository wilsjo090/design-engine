"""Svanberg's Method of Moving Asymptotes (1987; mmasub and subsolv of his 2007 notes) for n design variables and a few
constraints: minimize f0(x) s.t. f_i(x) <= 0 (i < m), xmin <= x <= xmax. The n-sized vectors are numpy or CuPy arrays
(whatever x is), the m-sized ones numpy: on the GPU a step of 250k variables took 0.84 s on the host, 1M 3 s. Used by
Topology Optimization's strength mode (`strength.py`)."""
import math

import numpy as np

from ..backend import to_host, xp_of


class MMA:
    """The subproblem's asymptotes move with the design: wider while a variable keeps going one way, narrower when it
    turns back. `move`: the largest step, as a share of xmax - xmin. Artificial variables y (cost c y + d y^2 / 2) keep
    every subproblem solvable when the constraints cannot all hold."""

    def __init__(self, n, m=1, move=0.2, asyinit=0.5, asyincr=1.2, asydecr=0.7, albefa=0.1, c=1000.0, d=1.0):
        self.n, self.m, self.move = int(n), int(m), float(move)
        self.asyinit, self.asyincr, self.asydecr, self.albefa = asyinit, asyincr, asydecr, albefa
        self.a0, self.a, self.c, self.d = 1.0, np.zeros(m), np.full(m, float(c)), np.full(m, float(d))
        self.it = 0
        self.xold1 = self.xold2 = self.low = self.upp = None

    def state(self, prefix="mma_"):
        """Host arrays to save (a resumed run then takes the same steps)."""
        out = {prefix + "it": np.array(self.it), prefix + "move": np.array(self.move)}
        for name in ("xold1", "xold2", "low", "upp"):
            v = getattr(self, name)
            if v is not None:
                out[prefix + name] = np.asarray(to_host(v), dtype=np.float64)
        return out

    @classmethod
    def restored(cls, state, n, m, xp, prefix="mma_"):
        """The MMA of a saved `state()`, or None when the state has none for n variables."""
        if prefix + "it" not in state:
            return None
        mma = cls(n, m, float(state[prefix + "move"]))
        mma.it = int(state[prefix + "it"])
        for name in ("xold1", "xold2", "low", "upp"):
            if prefix + name in state:
                v = np.asarray(state[prefix + name], dtype=np.float64)
                if v.shape != (n,):
                    return None
                setattr(mma, name, xp.asarray(v))
        return mma

    def update(self, x, f0, df0, f, df, xmin=0.0, xmax=1.0):
        """x (n,), f0 a number, df0 (n,), f (m,) numbers, df a list of m (n,) arrays -> the next x (n,)."""
        xp = xp_of(x)
        n, m = self.n, self.m
        x = xp.asarray(x, dtype=np.float64)
        df0 = xp.asarray(df0, dtype=np.float64)
        df = [xp.asarray(g, dtype=np.float64) for g in df]
        f = np.asarray(f, dtype=np.float64).reshape(m)
        xmin = xp.broadcast_to(xp.asarray(xmin, dtype=np.float64), (n,))
        xmax = xp.broadcast_to(xp.asarray(xmax, dtype=np.float64), (n,))
        self.it += 1
        span = xp.maximum(xmax - xmin, 1e-9)
        if self.it <= 2 or self.xold2 is None:
            low, upp = x - self.asyinit * span, x + self.asyinit * span
        else:
            zzz = (x - self.xold1) * (self.xold1 - self.xold2)
            factor = xp.where(zzz > 0, self.asyincr, xp.where(zzz < 0, self.asydecr, 1.0))
            low = x - factor * (self.xold1 - self.low)
            upp = x + factor * (self.upp - self.xold1)
            low = xp.clip(low, x - 10 * span, x - 0.01 * span)
            upp = xp.clip(upp, x + 0.01 * span, x + 10 * span)
        alfa = xp.maximum(xp.maximum(low + self.albefa * (x - low), x - self.move * span), xmin)
        beta = xp.minimum(xp.minimum(upp - self.albefa * (upp - x), x + self.move * span), xmax)
        raa0 = 1e-5
        inv = 1.0 / xp.maximum(span, 1e-5)
        ux2, xl2 = (upp - x) ** 2, (x - low) ** 2
        p0, q0 = xp.maximum(df0, 0.0), xp.maximum(-df0, 0.0)
        pq0 = 0.001 * (p0 + q0) + raa0 * inv
        p0, q0 = (p0 + pq0) * ux2, (q0 + pq0) * xl2
        P, Q = [], []
        for g in df:
            pg, qg = xp.maximum(g, 0.0), xp.maximum(-g, 0.0)
            pq = 0.001 * (pg + qg) + raa0 * inv
            P.append((pg + pq) * ux2)
            Q.append((qg + pq) * xl2)
        b = np.array([float(xp.sum(P[i] / (upp - x)) + xp.sum(Q[i] / (x - low))) for i in range(m)]) - f
        xnew = _subsolv(m, low, upp, alfa, beta, p0, q0, P, Q, self.a0, self.a, b, self.c, self.d, xp)
        self.xold2, self.xold1 = self.xold1, x.copy()
        self.low, self.upp = low, upp
        return xnew


def _subsolv(m, low, upp, alfa, beta, p0, q0, P, Q, a0, a, b, c, d, xp, epsimin=1e-7):
    """The MMA subproblem by a primal-dual interior point method (Svanberg's subsolv)."""
    rows = lambda A, v: sum(A[i] * float(v[i]) for i in range(m))                       # A^T v, (n,)
    dots = lambda A, v: np.array([float(xp.sum(A[i] * v)) for i in range(m)])          # A v, (m,)
    top = lambda v: float(xp.max(v)) if v.size else -math.inf
    x = 0.5 * (alfa + beta)
    y, z, lam = np.ones(m), 1.0, np.ones(m)
    xsi = xp.maximum(1.0 / (x - alfa), 1.0)
    eta = xp.maximum(1.0 / (beta - x), 1.0)
    mu = np.maximum(np.ones(m), 0.5 * c)
    zet, s = 1.0, np.ones(m)
    epsi = 1.0

    def residual(x, y, z, lam, xsi, eta, mu, zet, s, epsi):
        ux1, xl1 = upp - x, x - low
        plam, qlam = p0 + rows(P, lam), q0 + rows(Q, lam)
        rex = plam / ux1 ** 2 - qlam / xl1 ** 2 - xsi + eta
        rexsi = xsi * (x - alfa) - epsi
        reeta = eta * (beta - x) - epsi
        gvec = dots(P, 1.0 / ux1) + dots(Q, 1.0 / xl1)
        small = np.concatenate([c + d * y - mu - lam, [a0 - zet - a @ lam], gvec - a * z - y + s - b,
                                mu * y - epsi, [zet * z - epsi], lam * s - epsi])
        square = float(xp.sum(rex * rex) + xp.sum(rexsi * rexsi) + xp.sum(reeta * reeta)) + float(small @ small)
        most = max(top(xp.abs(rex)), top(xp.abs(rexsi)), top(xp.abs(reeta)), float(np.max(np.abs(small))))
        return math.sqrt(square), most

    while epsi > epsimin:
        norm, most = residual(x, y, z, lam, xsi, eta, mu, zet, s, epsi)
        rounds = 0
        while most > 0.9 * epsi and rounds < 200:
            rounds += 1
            ux1, xl1 = upp - x, x - low
            ux2, xl2 = ux1 * ux1, xl1 * xl1
            plam, qlam = p0 + rows(P, lam), q0 + rows(Q, lam)
            gvec = dots(P, 1.0 / ux1) + dots(Q, 1.0 / xl1)
            GG = [P[i] / ux2 - Q[i] / xl2 for i in range(m)]
            dpsidx = plam / ux2 - qlam / xl2
            delx = dpsidx - epsi / (x - alfa) + epsi / (beta - x)
            dely = c + d * y - lam - epsi / y
            delz = a0 - a @ lam - epsi / z
            dellam = gvec - a * z - y - b + epsi / lam
            diagx = 2 * (plam / (ux2 * ux1) + qlam / (xl2 * xl1)) + xsi / (x - alfa) + eta / (beta - x)
            diagy = d + mu / y
            diaglamyi = s / lam + 1.0 / diagy
            blam = dellam + dely / diagy - dots(GG, delx / diagx)
            Alam = np.diag(diaglamyi) + np.array([[float(xp.sum(GG[i] * GG[j] / diagx)) for j in range(m)]
                                                  for i in range(m)])
            AA = np.zeros((m + 1, m + 1))
            AA[:m, :m] = Alam
            AA[:m, m] = a
            AA[m, :m] = a
            AA[m, m] = -zet / z
            sol = np.linalg.solve(AA, np.concatenate([blam, [delz]]))
            dlam, dz = sol[:m], float(sol[m])
            dx = -delx / diagx - rows(GG, dlam) / diagx
            dy = -dely / diagy + dlam / diagy
            dxsi = -xsi + epsi / (x - alfa) - xsi * dx / (x - alfa)
            deta = -eta + epsi / (beta - x) + eta * dx / (beta - x)
            dmu = -mu + epsi / y - mu * dy / y
            dzet = -zet + epsi / z - zet * dz / z
            ds = -s + epsi / lam - s * dlam / lam
            small_x = np.concatenate([y, [z], lam, mu, [zet], s])
            small_d = np.concatenate([dy, [dz], dlam, dmu, [dzet], ds])
            stm = max(float(np.max(-1.01 * small_d / small_x)), top(-1.01 * dxsi / xsi), top(-1.01 * deta / eta),
                      top(-1.01 * dx / (x - alfa)), top(1.01 * dx / (beta - x)), 1.0)
            steg = 1.0 / stm
            old = (x, y, z, lam, xsi, eta, mu, zet, s)
            step = (dx, dy, dz, dlam, dxsi, deta, dmu, dzet, ds)
            tries, new_norm = 0, 2 * norm
            while new_norm > norm and tries < 50:
                tries += 1
                x, y, z, lam, xsi, eta, mu, zet, s = (o + steg * dd for o, dd in zip(old, step))
                new_norm, most = residual(x, y, z, lam, xsi, eta, mu, zet, s, epsi)
                steg /= 2
            norm = new_norm
        epsi *= 0.1
    return x
