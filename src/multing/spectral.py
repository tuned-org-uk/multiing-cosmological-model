"""Row encodings of a node snapshot and the ArrowSpace readout.

Encodings never contain forces, tier budgets, cancellation or acceleration.
Scales are FIXED physical constants (not per-snapshot), so dilation experiments stay meaningful."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata
from .physics import GYR_S, MPC_M

R_REF = 100.0   # Mpc
H_REF = 73.04e3 / MPC_M * GYR_S   # 1/Gyr
V_REF = H_REF * R_REF            # Mpc/Gyr

def _com(x, m):
    return (m[:, None] * x).sum(0) / m.sum()

def nn_distances(x, k=5):
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return np.sort(d, axis=1)[:, :k]

def encode_cartesian(x, v, m, props, m_ref):
    """Naive rows [x,y,z,vx,vy,vz,m,r,k] in COM frame, one fixed scale per block."""
    com = _com(x, m); vc = _com(v, m)
    return np.column_stack([(x - com) / R_REF, (v - vc) / V_REF, m / m_ref, props.r / props.r.mean(), props.k / props.k.mean()])

def encode_scalar(x, v, m, props, m_ref, k_nn=5):
    """Rotation-invariant scalar rows: radius, radial/tangential speed, mass, nn distances."""
    com = _com(x, m); vc = _com(v, m)
    r = x - com; u = v - vc
    rr = np.linalg.norm(r, axis=1); rhat = r / rr[:, None]
    vr = (u * rhat).sum(1)
    vt = np.linalg.norm(u - vr[:, None] * rhat, axis=1)
    nn = nn_distances(x, k_nn)
    return np.column_stack([rr / R_REF, vr / V_REF, vt / V_REF, m / m_ref, nn[:, 0] / R_REF, nn.mean(1) / R_REF])

def encode_mass_only(x, v, m, props, m_ref):
    return (m / m_ref)[:, None]

ENCODERS = {"cartesian": encode_cartesian, "scalar": encode_scalar}

DEFAULT_PARAMS = {"eps": 2.0, "k": 6, "topk": 3, "p": 2.0, "sigma": 2.0}

def arrowspace_readout(rows, params=None):
    """Build ArrowSpace on rows (items x features). Returns per-item lambdas, feature-Laplacian eigenvalues."""
    from arrowspace import ArrowSpaceBuilder
    p = dict(DEFAULT_PARAMS if params is None else params)
    aspace, gl = ArrowSpaceBuilder().build(p, np.ascontiguousarray(rows, dtype=np.float64))
    lam = np.asarray(aspace.lambdas(), dtype=float)
    L = np.asarray(gl.to_dense(), dtype=float)
    ev = np.linalg.eigvalsh(0.5 * (L + L.T))
    return lam, ev, L.shape

def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])

def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q
