"""Physics diagnostics for the MULTING pair law: tier budgets, cancellation, virial identity, probe Jacobian."""
from __future__ import annotations
import numpy as np
from .physics import Law, tier_weights, G


def pair_tiers(x, m, q, law: Law):
    """Return d and the three positive tier magnitudes f0,f1,f2 (NxN, zero diagonal).
    Signed pair force toward the partner is f0 - f1 + f2 (positive = attractive)."""
    W0, W1, W2 = tier_weights(x, m, q, law)
    d = np.linalg.norm(x[None] - x[:, None], axis=-1)
    np.fill_diagonal(d, 1.0)
    return d, W0 * d, W1 * d, W2 * d


def node_cancellation(x, m, q, law: Law):
    """C_i = 1 - sum_j |f0-f1+f2| / sum_j (f0+f1+f2): 1 when tiers cancel within every pair of node i."""
    _, f0, f1, f2 = pair_tiers(x, m, q, law)
    net = np.abs(f0 - f1 + f2).sum(1)
    gross = (f0 + f1 + f2).sum(1)
    return 1.0 - net / gross


def global_budget(x, m, q, law: Law):
    """Gross tier budgets and signed net budget summed over pairs (each pair once)."""
    _, f0, f1, f2 = pair_tiers(x, m, q, law)
    g0, g1, g2 = 0.5 * f0.sum(), 0.5 * f1.sum(), 0.5 * f2.sum()
    return dict(f0=g0, f1=g1, f2=g2, net=g0 - g1 + g2, gross=g0 + g1 + g2,
                cancellation=1 - abs(g0 - g1 + g2) / (g0 + g1 + g2))


def pair_sign_fractions(x, m, q, law: Law):
    """Fraction of pairs that are net attractive vs net repulsive."""
    _, f0, f1, f2 = pair_tiers(x, m, q, law)
    iu = np.triu_indices(len(m), 1)
    net = (f0 - f1 + f2)[iu]
    return dict(attractive=float((net > 0).mean()), repulsive=float((net < 0).mean()))


def dilate(x, s):
    """Dilate positions about the (unweighted) centroid by factor s; node properties are NOT changed."""
    c = x.mean(0)
    return c + s * (x - c)


def sign_change_scales(f0, f1, f2):
    """Positive roots s of f0 s^-2 - f1 s^-3 + f2 s^-4 = 0, i.e. f0 s^2 - f1 s + f2 = 0 (single pair, reference scale)."""
    disc = f1 * f1 - 4 * f0 * f2
    if disc < 0:
        return []
    r = [(f1 - np.sqrt(disc)) / (2 * f0), (f1 + np.sqrt(disc)) / (2 * f0)]
    return [v for v in r if v > 0]


# --- virial identity --------------------------------------------------------------
def potential_parts(x, m, q, law: Law):
    """Signed potential pieces U0 (~1/d), U1 (~1/d^2), U2 (~1/d^3), summed over pairs."""
    d, f0, f1, f2 = pair_tiers(x, m, q, law)
    iu = np.triu_indices(len(m), 1)
    dd = d[iu]
    return (-(f0[iu] * dd).sum(), (f1[iu] * dd / 2).sum() * 1.0, (-(f2[iu] * dd) / 3).sum())

def virial_W_direct(x, v, m, F):
    com = (m[:, None] * x).sum(0) / m.sum()
    return float(((x - com) * F).sum())

def virial_W_from_potential(x, m, q, law: Law):
    U0, U1, U2 = potential_parts(x, m, q, law)
    return U0 + 2 * U1 + 3 * U2

def moment_of_inertia(x, m):
    com = (m[:, None] * x).sum(0) / m.sum()
    return float((m * ((x - com) ** 2).sum(1)).sum())

def kinetic_com(v, m):
    vc = (m[:, None] * v).sum(0) / m.sum()
    return float(0.5 * (m * ((v - vc) ** 2).sum(1)).sum())


# --- probe response (tidal) -----------------------------------------------------------
def probe_accel(xp, qm_probe, m_probe, others_x, others_m, others_q, law: Law):
    """Acceleration of a probe of mass m_probe and charge-like q = qm_probe*m_probe in the field of fixed nodes."""
    qp = qm_probe * m_probe
    dv = others_x - xp
    d = np.linalg.norm(dv, axis=1)
    e = dv / d[:, None]
    h = (law.G * others_m / d**2
         - law.beta1 * law.G * (qp * others_m + m_probe * others_q) / (m_probe * d**3)
         + law.beta2 * law.G * qp * others_q / (m_probe * d**4))
    return (h[:, None] * e).sum(0)

def probe_jacobian_analytic(xp, qm_probe, m_probe, others_x, others_m, others_q, law: Law):
    """J_ab = d a_a / d x_b for the probe, with all other nodes frozen."""
    qp = qm_probe * m_probe
    dv = others_x - xp
    d = np.linalg.norm(dv, axis=1)
    e = dv / d[:, None]
    A = law.G * others_m
    B = -law.beta1 * law.G * (qp * others_m + m_probe * others_q) / m_probe
    C = law.beta2 * law.G * qp * others_q / m_probe
    h = A / d**2 + B / d**3 + C / d**4
    hp = -2 * A / d**3 - 3 * B / d**4 - 4 * C / d**5
    J = np.zeros((3, 3))
    I = np.eye(3)
    for k in range(len(d)):
        ee = np.outer(e[k], e[k])
        J += -(hp[k] * ee + h[k] / d[k] * (I - ee))
    return J

def probe_jacobian_numeric(xp, qm_probe, m_probe, others_x, others_m, others_q, law: Law, h=1e-4):
    J = np.zeros((3, 3))
    for b in range(3):
        xa = xp.copy(); xb = xp.copy(); xa[b] += h; xb[b] -= h
        J[:, b] = (probe_accel(xa, qm_probe, m_probe, others_x, others_m, others_q, law)
                   - probe_accel(xb, qm_probe, m_probe, others_x, others_m, others_q, law)) / (2 * h)
    return J

def tidal_stretch(J):
    """Largest eigenvalue of the symmetric part of J (rotation-invariant), plus trace."""
    S = 0.5 * (J + J.T)
    return float(np.linalg.eigvalsh(S).max()), float(np.trace(J))
