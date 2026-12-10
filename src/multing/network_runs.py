"""N-node network with variable-mass dynamics (paper Eq. 6) and a selectable accretion rule.

State: positions x (Mpc), velocities v (Mpc/Gyr). Cloud scale s = mass-weighted rms radius (initial weights).
Cloud redshift label: 1+z = (1+z0) * s0/s.  Node mass m_i = m_i^0 (1+z)^-1.1, so mdot_i/m_i = 1.1 * H_c with
H_c = sdot/s (the cloud's own expansion rate; no LCDM input).
Equation of motion per node:  dv/dt = F_i/m_i + (mdot_i/m_i)(u_i - v_i) + B_i
Variants (all start from the same initial state):
  frozen    : props and masses fixed at z=0, no accretion
  evolving  : masses/props follow z, u_i = v_i (smooth accretion already comoving; paper Sec. 4.7)
  A         : u_i = ambient flow at node i (local linear fit to the OTHER nodes, Gaussian kernel width ell)
  A+B+/A+B- : A plus the merger term B_i = sign * (mdot_i/m_i) f_coh f_merge sqrt(G m_i / r_i) * (-rhat_i), inward
  C         : stress test, u_i = 0 in the initial COM frame (matter at rest)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from .physics import Law, G, node_props, q_of, force_graph, m0_from_gas_fraction, MPC_M, GYR_S

F_MERGE, F_COH, EXP_M = 0.25, 1.0 / 3.0, 1.1
VARIANTS = ("frozen", "evolving", "A", "A+B+", "A+B-", "C")


def _w_com(x, w):
    return (w[:, None] * x).sum(0) / w.sum()


def cloud_scale(x, v, w):
    """rms radius s and H_c = sdot/s for fixed weights w."""
    r = x - _w_com(x, w); u = v - _w_com(v, w)
    s2 = (w * (r ** 2).sum(1)).sum() / w.sum()
    return np.sqrt(s2), (w * (r * u).sum(1)).sum() / (w * (r ** 2).sum(1)).sum()


def ambient_flow(x, v, m, ell):
    """u_i: isotropic linear flow fitted to all other nodes with Gaussian kernel weights; evaluated at x_i."""
    d2 = ((x[:, None] - x[None]) ** 2).sum(-1)
    W = np.exp(-0.5 * d2 / ell ** 2) * m[None, :]
    np.fill_diagonal(W, 0.0)
    Ws = W.sum(1)
    xb = W @ x / Ws[:, None]; vb = W @ v / Ws[:, None]
    dx = x[None] - xb[:, None]; dv = v[None] - vb[:, None]
    num = (W * (dx * dv).sum(-1)).sum(1); den = (W * (dx ** 2).sum(-1)).sum(1)
    H = num / den
    return vb + H[:, None] * (x - xb)


@dataclass
class NetworkModel:
    x0: np.ndarray; v0: np.ndarray; m0_nodes: np.ndarray   # masses at z=0
    law: Law; variant: str; z0: float = 0.1; ell: float = 120.0
    def __post_init__(self):
        self.w = self.m0_nodes.copy()
        self.s0 = cloud_scale(self.x0, self.v0, self.w)[0]
        self.mref = m0_from_gas_fraction()

    def z_of(self, x, v):
        if self.variant == "frozen":
            return 0.0
        s = cloud_scale(x, v, self.w)[0]
        return (1 + self.z0) * self.s0 / s - 1

    def state(self, x, v):
        z = self.z_of(x, v)
        m = self.m0_nodes * (1 + z) ** -EXP_M
        p = node_props(m, self.mref, 73.04, z)
        return z, m, p

    def acc_parts(self, x, v):
        """(force, smooth-accretion drag, merger term) accelerations, each (n,3)."""
        z, m, p = self.state(x, v)
        a_f = force_graph(x, m, q_of(p, self.law), self.law) / m[:, None]
        zero = np.zeros_like(a_f)
        if self.variant in ("frozen", "evolving"):
            return a_f, zero, zero
        Hc = cloud_scale(x, v, self.w)[1]
        mr = EXP_M * Hc                        # mdot/m  (1/Gyr)
        if self.variant == "C":
            return a_f, mr * (0.0 - v), zero
        a_s = mr * (ambient_flow(x, v, m, self.ell) - v)
        a_b = zero
        if self.variant.startswith("A+B"):
            sign = 1.0 if self.variant.endswith("+") else -1.0
            r = x - _w_com(x, self.w); rh = r / np.linalg.norm(r, axis=1)[:, None]
            vinf = np.sqrt(self.law.G * m / p.r)
            a_b = sign * mr * F_COH * F_MERGE * vinf[:, None] * (-rh)
        return a_f, a_s, a_b

    def acc(self, x, v):
        return sum(self.acc_parts(x, v))

    def rhs(self, t, y):
        n = len(self.w); x = y[:3 * n].reshape(n, 3); v = y[3 * n:].reshape(n, 3)
        return np.concatenate([v.ravel(), self.acc(x, v).ravel()])

    def run(self, T, nsnap=41, rtol=1e-9, atol=1e-9):
        n = len(self.w); y0 = np.concatenate([self.x0.ravel(), self.v0.ravel()])
        ts = np.linspace(0, T, nsnap)
        sol = solve_ivp(self.rhs, (0, T), y0, t_eval=ts, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success: raise RuntimeError(sol.message)
        X = sol.y[:3 * n].T.reshape(-1, n, 3); V = sol.y[3 * n:].T.reshape(-1, n, 3)
        rec = []
        for x, v in zip(X, V):
            z, m, p = self.state(x, v); s, Hc = cloud_scale(x, v, self.w)
            r = x - _w_com(x, m); u = v - _w_com(v, m)
            Hm = (m * (r * u).sum(1)).sum() / (m * (r ** 2).sum(1)).sum()
            pec = u - Hm * r
            rec.append(dict(z=z, s=s, H=Hc * MPC_M / (1e3 * GYR_S), res=float(np.sqrt((m * (pec ** 2).sum(1)).sum() / (m * (u ** 2).sum(1)).sum())),
                            M=m.sum(), P=np.linalg.norm((m[:, None] * v).sum(0))))
        return dict(t=sol.t, x=X, v=V, rec=rec)
