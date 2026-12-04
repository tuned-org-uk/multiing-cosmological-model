"""Two interpretations of the same pair force. Units: H in km/s/Mpc; Q in H units squared."""
import numpy as np
from scipy.integrate import cumulative_trapezoid


def expand_pair(z, Q, anchor_z, anchor_H, interpretation):
    z, Q = np.asarray(z), np.asarray(Q)
    if z.ndim != 1 or Q.shape != z.shape or np.any(np.diff(z) <= 0):
        raise ValueError("use a strictly increasing common redshift grid")
    idx = np.flatnonzero(z == anchor_z).item()
    u = 1 + z
    if interpretation == "minus_Hdot":
        integral = cumulative_trapezoid(2 * Q/u, z, initial=0)
        return anchor_H**2 + (integral-integral[idx])
    if interpretation == "acceleration":
        integral = cumulative_trapezoid(-2 * Q/u**3, z, initial=0)
        return u**2 * (anchor_H**2/(1+anchor_z)**2 + (integral-integral[idx]))
    raise ValueError("unknown interpretation")


def cloud_expansion(x, v, m):
    """Best scalar expansion of a fixed mass cloud, plus departure from that flow."""
    r = x - np.average(x, weights=m, axis=0)
    u = v - np.average(v, weights=m, axis=0)
    r2 = np.sum(m[:, None]*r*r)
    H = np.sum(m[:, None]*r*u)/r2
    pec = u-H*r
    speed2 = np.sum(m[:, None]*u*u)
    residual = np.sqrt(np.sum(m[:, None]*pec*pec)/speed2) if speed2 else 0.
    return np.sqrt(r2/m.sum()), H, residual
