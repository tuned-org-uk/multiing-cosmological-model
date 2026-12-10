"""The paper's kinematic translation protocol applied to a network run.

Pair protocol: Q = specific force term / separation, H^2(z) = H_a^2 + 2 * int Q/(1+z) dz  (Q read as -dH/dt).
Network version: Q_net = sum_i m_i a_i.r_i / sum_i m_i |r_i|^2 (COM frame), with a_i = force/m + merger term
(the analogue of F_acc); the smooth-accretion drag is NOT part of Q. For a pair, a_i.r_i/|r_i|^2 = a_rel/s, so this reduces to the pair Q.
Compared with the cloud's own mechanical H_c = sdot/s along the same trajectory."""
import numpy as np
from .network_runs import _w_com
from .physics import MPC_M, GYR_S

KMS = MPC_M / (1e3 * GYR_S)          # km/s/Mpc per 1/Gyr

def q_net(model, x, v):
    z, m, p = model.state(x, v)
    a_f, a_s, a_b = model.acc_parts(x, v)
    r = x - _w_com(x, m)
    return float((m * ((a_f + a_b) * r).sum(1)).sum() / (m * (r ** 2).sum(1)).sum()) * KMS ** 2   # (km/s/Mpc)^2

def protocol_curve(model, out, H_start=None):
    """Integrate dH^2/dz = 2 Q/(1+z) along the run (z decreases with time). Returns arrays t, z, Q, H_protocol, H_mech."""
    t = out["t"]; z = np.array([r["z"] for r in out["rec"]]); Hm = np.array([r["H"] for r in out["rec"]])
    Q = np.array([q_net(model, X, V) for X, V in zip(out["x"], out["v"])])
    y = np.empty_like(Q); y[0] = (Hm[0] if H_start is None else H_start) ** 2
    for i in range(1, len(t)):
        dz = z[i] - z[i - 1]
        y[i] = y[i - 1] + 2 * 0.5 * (Q[i] / (1 + z[i]) + Q[i - 1] / (1 + z[i - 1])) * dz
    return dict(t=t, z=z, Q=Q, H_protocol=np.sqrt(np.maximum(y, 0)), H_mech=Hm, y=y)
