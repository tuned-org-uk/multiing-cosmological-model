"""MULTING three-tier pair force (Buckholtz 2026, Eqs. 1-4) and typical-node relations (Eqs. 10-14).

Units: length Mpc, mass Msun, time Gyr. Forces are written as acceleration-producing
"attractive-positive" magnitudes f(d); the vector on i is f * (x_j - x_i)/d.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

MPC_M = 3.0856775814913673e22
MSUN_KG = 1.988409870698051e30
GYR_S = 3.15576e16
G_SI = 6.6743e-11
C_SI = 299792458.0
KEV_J = 1.602176634e-16
MP_KG = 1.67262192369e-27

G = G_SI * MSUN_KG * GYR_S**2 / MPC_M**3      # Mpc^3 / (Msun Gyr^2)
C = C_SI * GYR_S / MPC_M                       # Mpc / Gyr
ENERGY_UNIT_J = MSUN_KG * MPC_M**2 / GYR_S**2  # Msun Mpc^2 / Gyr^2 in J
OMEGA_M = 0.315

def E_of_z(z):
    return np.sqrt(OMEGA_M * (1 + z) ** 3 + (1 - OMEGA_M))

def rho_crit0(H0_kmsmpc):
    H0 = H0_kmsmpc * 1e3 / MPC_M * GYR_S       # 1/Gyr
    return 3 * H0**2 / (8 * np.pi * G)         # Msun/Mpc^3

# --- typical-node relations -------------------------------------------------
T0_KEV, T_PIV, MGAS_PIV, Z_PIV, B_EXP, C_EXP, MU_MOL = 3.7163, 2.27, 2.28e13, 0.25, 2.24, -1.00, 0.6

def gas_mass(T_kev, z):
    return MGAS_PIV * (T_kev / T_PIV) ** B_EXP * (E_of_z(z) / E_of_z(Z_PIV)) ** C_EXP

def m0_from_gas_fraction(fgas=0.13):
    """The paper gives no numeric m0; T0 was tuned for fgas=0.13 at z=0, so invert that."""
    return gas_mass(T0_KEV, 0.0) / fgas

@dataclass(frozen=True)
class NodeProps:
    m: np.ndarray   # Msun
    r: np.ndarray   # Mpc
    k: np.ndarray   # Msun Mpc^2/Gyr^2 (thermal energy)

def node_props(m, m0, H0_kmsmpc=73.04, z=0.0):
    """Eqs. (11)-(14) applied to an arbitrary mass m at redshift z (scaling used for heterogeneity)."""
    m = np.asarray(m, float)
    r0 = (3 * m0 / (4 * np.pi * 500 * rho_crit0(H0_kmsmpc))) ** (1 / 3)
    r = r0 * (m / m0) ** (1 / 3) * E_of_z(z) ** (-2 / 3)
    T = T0_KEV * (m / m0) ** (2 / 3) * E_of_z(z) ** (2 / 3)          # keV
    mgas = gas_mass(T, z)
    k_J = 1.5 * mgas * MSUN_KG / (MU_MOL * MP_KG) * T * KEV_J
    return NodeProps(m=m, r=r, k=k_J / ENERGY_UNIT_J)

# --- force law -----------------------------------------------------------------
@dataclass(frozen=True)
class Law:
    beta1: float
    beta2: float
    G: float = G
    c: float = C

def q_of(props: NodeProps, law: Law):
    return props.k * props.r / law.c**2        # Msun*Mpc

def tier_weights(x, m, q, law: Law):
    """Return W0,W1,W2 (NxN, zero diagonal): w_l = f_l(d)/d, so acceleration terms are sums of w*(xj-xi)/m_i."""
    dx = x[None, :, :] - x[:, None, :]
    d = np.linalg.norm(dx, axis=-1)
    np.fill_diagonal(d, np.inf)
    mm = m[:, None] * m[None, :]
    qm = q[:, None] * m[None, :] + m[:, None] * q[None, :]
    qq = q[:, None] * q[None, :]
    g = law.G
    W0 = g * mm / d**3
    W1 = law.beta1 * g * qm / d**4
    W2 = law.beta2 * g * qq / d**5
    return W0, W1, W2

def laplacian(W):
    return np.diag(W.sum(1)) - W

def force_graph(x, m, q, law):
    W0, W1, W2 = tier_weights(x, m, q, law)
    L = laplacian(W0 - W1 + W2)
    return -L @ x

def force_pairwise(x, m, q, law, tiers=(1, 1, 1)):
    n = len(m)
    F = np.zeros_like(x)
    for i in range(n):
        for j in range(n):
            if i == j: continue
            dv = x[j] - x[i]; d = np.linalg.norm(dv)
            f = (tiers[0] * law.G * m[i] * m[j] / d**2
                 - tiers[1] * law.beta1 * law.G * (q[i] * m[j] + m[i] * q[j]) / d**3
                 + tiers[2] * law.beta2 * law.G * q[i] * q[j] / d**4)
            F[i] += f * dv / d
    return F

def potential(x, m, q, law):
    W0, W1, W2 = tier_weights(x, m, q, law)
    dx = x[None] - x[:, None]; d = np.linalg.norm(dx, axis=-1); np.fill_diagonal(d, 1.0)
    # U = -a/d + b/(2d^2) - c/(3 d^3), with w_l = f_l/d  ->  a/d = W0 d^2 ... use explicit forms
    a = W0 * d**3; b = W1 * d**4; c = W2 * d**5
    U = -a / d + b / (2 * d**2) - c / (3 * d**3)
    return 0.5 * U.sum()

def tier_budget(x, m, q, law):
    """Gross attractive/repulsive pair-force budgets and their net (sum over pairs of |f_l|)."""
    W0, W1, W2 = tier_weights(x, m, q, law)
    dx = x[None] - x[:, None]; d = np.linalg.norm(dx, axis=-1); np.fill_diagonal(d, 1.0)
    f0, f1, f2 = 0.5 * (W0 * d).sum(), 0.5 * (W1 * d).sum(), 0.5 * (W2 * d).sum()
    return f0, f1, f2

# --- integrator ----------------------------------------------------------------
def accel(x, m, q, law):
    return force_graph(x, m, q, law) / m[:, None]

def leapfrog(x, v, m, q, law, dt, steps, record=1):
    a = accel(x, m, q, law)
    out = []
    for s in range(steps):
        v = v + 0.5 * dt * a
        x = x + dt * v
        a = accel(x, m, q, law)
        v = v + 0.5 * dt * a
        if (s + 1) % record == 0:
            out.append((x.copy(), v.copy()))
    return x, v, out
