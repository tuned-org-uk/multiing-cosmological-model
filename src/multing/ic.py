import numpy as np
from .physics import *

def poisson_sphere(n, radius, min_sep, rng, tries=200000):
    pts = []
    for _ in range(tries):
        p = rng.uniform(-radius, radius, 3)
        if p @ p > radius**2: continue
        if pts and np.min(np.linalg.norm(np.array(pts)-p, axis=1)) < min_sep: continue
        pts.append(p)
        if len(pts) == n: break
    if len(pts) < n: raise RuntimeError("could not place nodes")
    return np.array(pts)

def initial_cloud(n=150, radius=250.0, min_sep=45.0, H0_kmsmpc=73.04, sigma_v=0.0, seed=0, mass_spread=0.2, law=None):
    rng = np.random.default_rng(seed)
    x = poisson_sphere(n, radius, min_sep, rng)
    x -= x.mean(0)
    m0 = m0_from_gas_fraction()
    m = m0 * rng.uniform(1-mass_spread, 1+mass_spread, n)
    p = node_props(m, m0, H0_kmsmpc)
    H0 = H0_kmsmpc*1e3/MPC_M*GYR_S
    v = H0*x + rng.normal(0, sigma_v, x.shape)
    v -= (m[:, None]*v).sum(0)/m.sum()
    return x, v, m, p

def hubble_diag(x, v, m):
    """Mass-weighted COM-frame Hubble flow H = <r.v>/<r^2>, rms radius s."""
    com = (m[:, None]*x).sum(0)/m.sum()
    r = x-com
    s2 = (m*(r**2).sum(1)).sum()/m.sum()
    rv = (m*(r*v).sum(1)).sum()/m.sum()
    return rv/s2, np.sqrt(s2)
