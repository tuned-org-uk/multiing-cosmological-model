"""Stage A gate: internal-consistency checks of the MULTING pair-force simulator."""
import numpy as np, pytest
from multing.physics import *

M0 = m0_from_gas_fraction()
LAW = Law(1.4233e10, 7.7443e17)          # paper Table 2, H0 anchor 73.04

def make(n=6, seed=1, box=300.0, spread=0.3):
    rng = np.random.default_rng(seed)
    # well-separated nodes (min separation enforced), heterogeneous mass
    while True:
        x = rng.uniform(-box/2, box/2, (n, 3))
        d = np.linalg.norm(x[:, None]-x[None], axis=-1) + np.eye(n)*1e9
        if d.min() > 50: break
    m = M0 * rng.uniform(1-spread, 1+spread, n)
    p = node_props(m, M0)
    return x, m, q_of(p, LAW)

def paper_force_scalar(mA, mP, kA, kP, rA, rP, s, law):
    """Literal transcription of Eqs. (1)-(4); positive = repulsive along A->P (paper sign convention)."""
    G_, c = law.G, law.c
    F0 = -G_*mA*mP/s**2
    F1 = law.beta1*(-G_*kA*c**-2*mP*rA/s**3) + law.beta1*(-G_*mA*kP*c**-2*rP/s**3)
    F2 = law.beta2*(-G_*kA*kP*c**-4*rA*rP/s**4)
    return F0 - F1 + F2

def test_literal_paper_equations_match_implementation():
    x = np.array([[0, 0, 0.], [77., 0, 0]])
    m = np.array([M0, 0.8*M0]); p = node_props(m, M0); q = q_of(p, LAW)
    Fp = paper_force_scalar(m[0], m[1], p.k[0], p.k[1], p.r[0], p.r[1], 77., LAW)
    F = force_pairwise(x, m, q, LAW)
    # paper: negative F_P on P = attractive; force on P along +x equals Fp; on A equals -Fp
    assert np.isclose(F[1, 0], Fp, rtol=1e-10)
    assert np.isclose(F[0, 0], -Fp, rtol=1e-10)

def test_graph_operator_equals_pairwise_sum():
    x, m, q = make()
    assert np.allclose(force_graph(x, m, q, LAW), force_pairwise(x, m, q, LAW), rtol=1e-10)

def test_laplacians_are_psd_and_rows_sum_to_zero():
    x, m, q = make()
    for W in tier_weights(x, m, q, LAW):
        L = laplacian(W)
        assert np.allclose(L.sum(1), 0, atol=1e-6*np.abs(L).max())
        assert np.linalg.eigvalsh(L).min() > -1e-9*np.abs(L).max()

def test_momentum_conservation_and_zero_torque():
    x, m, q = make(n=8)
    F = force_pairwise(x, m, q, LAW)
    assert np.abs(F.sum(0)).max() < 1e-10*np.abs(F).max()           # Newton III
    tau = np.cross(x, F).sum(0)
    assert np.abs(tau).max() < 1e-9*np.abs(np.cross(x, F)).max()    # central forces

def test_newtonian_limit_two_body_kepler():
    law0 = Law(0.0, 0.0)
    m = np.array([M0, M0]); q = np.zeros(2)
    a = 20.0; Mt = m.sum()
    x = np.array([[-a/2, 0, 0], [a/2, 0, 0.]])
    vc = np.sqrt(G*Mt/a)/2.0
    v = np.array([[0, -vc, 0], [0, vc, 0.]])
    P = 2*np.pi*np.sqrt(a**3/(G*Mt))
    steps = 4000
    x1, v1, _ = leapfrog(x, v, m, q, law0, P/steps, steps)
    assert np.allclose(x1, x, atol=1e-3*a)                          # returns after one period
    # matches closed-form separation throughout
    assert np.isclose(np.linalg.norm(x1[1]-x1[0]), a, rtol=1e-4)

def test_newtonian_limit_equals_inverse_square():
    x = np.array([[0, 0, 0.], [10., 0, 0]]); m = np.array([M0, M0]); q = np.zeros(2)
    F = force_pairwise(x, m, q, Law(0, 0))
    assert np.isclose(F[0, 0], G*M0*M0/100.0, rtol=1e-12)

def test_force_is_minus_gradient_of_potential():
    x, m, q = make(n=5)
    F = force_graph(x, m, q, LAW)
    h = 1e-4
    Fnum = np.zeros_like(x)
    for i in range(len(m)):
        for k in range(3):
            xp = x.copy(); xm = x.copy(); xp[i, k] += h; xm[i, k] -= h
            Fnum[i, k] = -(potential(xp, m, q, LAW) - potential(xm, m, q, LAW))/(2*h)
    assert np.allclose(F, Fnum, rtol=1e-5, atol=1e-8*np.abs(F).max())

def _energy(x, v, m, q, law):
    return 0.5*(m[:, None]*v**2).sum() + potential(x, m, q, law)

def test_energy_conservation_converges_second_order():
    x, m, q = make(n=5, seed=3)
    rng = np.random.default_rng(0)
    v = rng.normal(0, 1.0, x.shape); v -= (m[:, None]*v).sum(0)/m.sum()
    T = 2.0
    errs = []
    E0 = _energy(x, v, m, q, LAW)
    for steps in (200, 400, 800):
        x1, v1, _ = leapfrog(x, v, m, q, LAW, T/steps, steps)
        errs.append(abs(_energy(x1, v1, m, q, LAW)-E0)/abs(E0))
    # error shrinks with dt, observed order close to 2
    assert errs[2] < errs[1] < errs[0]
    order = np.log2(errs[0]/errs[1])
    assert 1.6 < order < 2.6, (errs, order)

def test_com_momentum_conserved_in_evolution():
    x, m, q = make(n=6, seed=5)
    v = np.zeros_like(x)
    x1, v1, _ = leapfrog(x, v, m, q, LAW, 0.01, 500)
    assert np.abs((m[:, None]*v1).sum(0)).max() < 1e-9*(m[:, None]*np.abs(v1)).sum()

def test_typical_node_gas_fraction_calibration():
    p = node_props(np.array([M0]), M0)
    mgas = gas_mass(T0_KEV, 0.0)
    assert np.isclose(mgas/M0, 0.13, rtol=1e-12)

def test_paper_cancellation_at_typical_pair():
    """Paper reports strong tier cancellation; the transcription must reproduce |net| << gross at s~45 Mpc."""
    x = np.array([[0, 0, 0.], [45., 0, 0]]); m = np.array([M0, M0]); q = q_of(node_props(m, M0), LAW)
    f0, f1, f2 = tier_budget(x, m, q, LAW)
    net = f0 - f1 + f2
    assert abs(net)/(f0+f1+f2) < 0.05
