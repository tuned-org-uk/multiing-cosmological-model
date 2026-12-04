"""Simulation runs that keep their snapshots."""
from __future__ import annotations
import numpy as np
from .physics import Law, q_of, accel, G
from .ic import initial_cloud, hubble_diag

def run(law: Law, x, v, m, q, dt, T, every, ballistic=False):
    """Leapfrog (KDK) run; returns dict of snapshot arrays. ballistic=True switches all forces off."""
    steps = int(round(T / dt))
    a = np.zeros_like(x) if ballistic else accel(x, m, q, law)
    ts, X, V = [0.0], [x.copy()], [v.copy()]
    for s in range(1, steps + 1):
        v = v + 0.5 * dt * a
        x = x + dt * v
        a = np.zeros_like(x) if ballistic else accel(x, m, q, law)
        v = v + 0.5 * dt * a
        if s % every == 0:
            ts.append(s * dt); X.append(x.copy()); V.append(v.copy())
    return dict(t=np.array(ts), x=np.array(X), v=np.array(V))

def make_case(n=120, seed=1, **kw):
    x, v, m, props = initial_cloud(n=n, seed=seed, **kw)
    return x, v, m, props
