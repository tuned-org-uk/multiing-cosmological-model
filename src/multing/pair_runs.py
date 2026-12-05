"""Matched pair experiments on the mechanical branch (s_ddot drives the separation).

State (s, s_dot), time in Gyr, run BACKWARD from today (z=0, s=s0). Redshift label: 1+z = s0/s
(paper's a = s/s0). Node properties follow the paper's z-scalings (Eqs. 10-14) unless frozen.
Variants:
  frozen    : properties fixed at z=0, no accretion
  evolving  : properties follow z(t), no accretion term
  acc_archive : evolving + archive accretion force  F_acc = mdot * dv_coh  (mdot = 1.1 H_LCDM m, opposes net repulsion)
  acc_rest  : evolving + accreted matter at rest in the pair frame (momentum-conserving drag): s_ddot -= 1.1*H*s_dot
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from .physics import Law, G, C, E_of_z, node_props, q_of, MPC_M, GYR_S

M0_KG, MSUN_ARCH = 1.193082e45, 1.98847e30
M0 = M0_KG / MSUN_ARCH             # Msun
S0 = 45.0                          # Mpc
H0_PLANCK = 67.4
CONV = 1e3 * GYR_S / MPC_M         # 1/Gyr per (km/s/Mpc)
LAW = Law(1.4233e10, 7.7443e17)
Z_REF, H_ANCHOR = 0.0233, 73.04
VARIANTS = ("frozen", "evolving", "acc_archive", "acc_rest")

def props_at(z):
    m = M0 * (1 + z) ** -1.1
    p = node_props(np.array([m]), M0, H0_PLANCK, z)
    return m, float(q_of(p, LAW)[0]), float(p.r[0])

def net_attractive(s, m, q, law=LAW):
    """Attractive-positive pair force f(s) (Msun Mpc/Gyr^2) for identical nodes."""
    return law.G * (m * m / s**2 - 2 * law.beta1 * q * m / s**3 + law.beta2 * q * q / s**4)

def accel_s(s, w, variant, law=LAW):
    z = S0 / s - 1.0
    zz = 0.0 if variant == "frozen" else z
    m, q, r = props_at(zz)
    a = -2.0 * net_attractive(s, m, q, law) / m
    if variant in ("acc_archive", "acc_rest"):
        H = w / s
        if variant == "acc_archive":
            Hl = H0_PLANCK * CONV * E_of_z(z)                       # archive uses H_LCDM(z)
            mdot = 1.1 * Hl * m
            vinf = np.sqrt(G * m / r)
            Facc = mdot * (1 / 3) * 0.25 * vinf
            a -= 2.0 * Facc / m
        else:
            a -= 1.1 * H * w
    return a

def integrate(variant, H0_today, z_max=2.33, law=LAW):
    """Backward in time from today. Returns dict(z, H) on the way plus the z where s_dot -> 0 (turnaround) if any."""
    def rhs(t, y): return [y[1], accel_s(y[0], y[1], variant, law)]
    zlim = lambda t, y: (S0 / y[0] - 1.0) - z_max
    zlim.terminal = True
    stop = lambda t, y: y[1] * np.sign(H0_today)          # s_dot = 0
    stop.terminal = True
    sol = solve_ivp(rhs, (0.0, -60.0), [S0, H0_today * S0], events=(zlim, stop), rtol=1e-11, atol=1e-12, dense_output=True, method="DOP853")
    tt = np.linspace(0.0, sol.t[-1], 60001)
    s, w = sol.sol(tt)
    z = S0 / s - 1.0
    H = w / s * CONV**-1                                     # km/s/Mpc
    zero = None
    if sol.t_events[1].size:
        zero = float(S0 / sol.y_events[1][0][0] - 1.0)
    return dict(z=z, H=H, t=tt, zero_z=zero, status=sol.status)

def H_at(variant, H0_today, zq, law=LAW):
    r = integrate(variant, H0_today, z_max=max(zq, 0.05) + 0.2, law=law)
    zz, HH = r["z"], r["H"]
    if zz[-1] < zq: return np.nan
    return float(np.interp(zq, zz, HH))

def solve_today(variant, law=LAW):
    """H(0) in 1/Gyr such that H(z_ref) = anchor (km/s/Mpc). Returns H0_today in 1/Gyr."""
    f = lambda h: H_at(variant, h, Z_REF, law) - H_ANCHOR
    return brentq(f, 0.04, 0.12, xtol=1e-13)

def curve(variant, zgrid, law=LAW):
    h0 = solve_today(variant, law)
    r = integrate(variant, h0, z_max=float(max(zgrid)) + 0.01, law=law)
    zz, HH = r["z"], r["H"]
    out = np.full(len(zgrid), np.nan)
    ok = np.asarray(zgrid) <= zz[-1]
    out[ok] = np.interp(np.asarray(zgrid)[ok], zz, HH)
    return h0 / CONV, out, r["zero_z"]
