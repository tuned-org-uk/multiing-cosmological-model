"""Stage C: chronometer fit on the archive's postulated protocol  H^2(z) = H_a^2 + 2 * int Q/(1+z) dz,  Q = -dH/dt.

Q is built from this repository's own pair force and node relations (not the archive code), in (km/s/Mpc)^2.
Data: 31 cosmic chronometers + SH0ES + DESI DR2 Lya, read from the pinned Zenodo archive v25.
"""
from __future__ import annotations
import io, zipfile
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from .physics import Law, G, E_of_z, node_props, q_of
from .pair_runs import M0, S0, H0_PLANCK, CONV, net_attractive, Z_REF

PAPER_B = (1.4233e10, 7.7443e17)      # Table 2, anchor 73.04
PAPER_B_FREE = (1.4335e10, 7.8067e17)  # Table 2, anchor 73.22

def load_data(zip_path="/tmp/multing-v25.zip"):
    z = zipfile.ZipFile(zip_path); rd = lambda n: [s for s in z.namelist() if s.endswith(n)][0]
    def arr(n, cols):
        txt = z.read(rd(n)).decode().replace("\r", "").strip().splitlines()[1:]
        return np.array([[float(c) for c in ln.split(",")[:cols]] for ln in txt])
    cc, sh, de = arr("cosmic_chronometer_31pt.csv", 3), arr("sh0es.csv", 3), arr("desi_dr2_lya.csv", 3)
    d = np.vstack([cc, sh, de]); return d[:, 0], d[:, 1], d[:, 2]

def Q_of(z, H, b1, b2, alpha=1.0, own_H=False, rest=0.0):
    """Q(z) in (km/s/Mpc)^2.  alpha scales the archive accretion force (0 off, -1 flipped);
    own_H uses the model H in mdot instead of H_LCDM; rest adds a 'matter at rest' drag -1.1 H^2 (stand-in for u = 0)."""
    law = Law(b1, b2)
    m = M0 * (1 + z) ** -1.1
    p = node_props(m, M0, H0_PLANCK, z); q = q_of(p, law); s = S0 / (1 + z)
    a = -2.0 * net_attractive(s, m, q, law) / m
    if alpha:
        Hacc = H * CONV if own_H else H0_PLANCK * CONV * E_of_z(z)
        a = a - alpha * 2.0 * 1.1 * Hacc * (1 / 3) * 0.25 * np.sqrt(G * m / p.r)
    Qv = a / s / CONV ** 2
    if rest: Qv = Qv - rest * 1.1 * H ** 2
    return Qv

def H_curve(zq, b1, b2, H_anchor=73.04, **kw):
    zq = np.asarray(zq, float); zmax = float(zq.max())
    f = lambda z, y: [2.0 * float(Q_of(np.array([z]), np.sqrt(max(y[0], 0.0)), b1, b2, **kw)[0]) / (1 + z)]
    dead = lambda z, y: y[0] - 1e-6; dead.terminal = True
    sol = solve_ivp(f, (Z_REF, zmax), [H_anchor ** 2], events=dead, dense_output=True, rtol=1e-9, atol=1e-9, method="DOP853")
    out = np.full(zq.shape, np.nan)
    ok = zq <= sol.t[-1]
    if ok.any(): out[ok] = np.sqrt(np.maximum(sol.sol(zq[ok])[0], 0))
    return out

def chi2(data, b1, b2, H_anchor=73.04, **kw):
    z, H, s = data
    Hm = H_curve(z, b1, b2, H_anchor, **kw)
    if np.any(~np.isfinite(Hm)): return 1e9, Hm
    return float(np.sum(((Hm - H) / s) ** 2)), Hm

def fit(data, start, free_anchor=False, **kw):
    sc = np.array([1e10, 1e17, 1.0])
    def obj(p):
        b1, b2 = p[0] * sc[0], p[1] * sc[1]
        if b1 <= 0 or b2 <= 0: return 1e9
        return chi2(data, b1, b2, p[2] * sc[2] if free_anchor else 73.04, **kw)[0]
    x0 = np.array([start[0] / sc[0], start[1] / sc[1], 73.04])
    best = None
    for jit in (0.0, 0.03, -0.03):
        r = minimize(obj, x0 * (1 + jit * np.array([1, 1, 0])), method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-7, maxiter=3000))
        if best is None or r.fun < best.fun: best = r
    return best.fun, best.x[0] * sc[0], best.x[1] * sc[1], (best.x[2] if free_anchor else 73.04)

def lcdm_chi2(data, H0=67.4, Om=0.315):
    z, H, s = data
    Hm = H0 * np.sqrt(Om * (1 + z) ** 3 + 1 - Om)
    return float(np.sum(((Hm - H) / s) ** 2)), float(np.corrcoef(Hm, H)[0, 1])
