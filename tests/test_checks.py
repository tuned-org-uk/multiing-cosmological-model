"""Stage B/C physics checks on the diagnostics and spectral encodings."""
import numpy as np, pytest
from multing.physics import *
from multing.analysis import *
from multing.ic import initial_cloud
from multing.runs import run
from multing.spectral import *

LAW = Law(1.4233e10, 7.7443e17)
M0 = m0_from_gas_fraction()

def cloud(n=40, seed=2):
    x, v, m, p = initial_cloud(n=n, seed=seed, radius=200.0)
    return x, v, m, p, q_of(p, LAW)

def test_tier_scaling_under_dilation_is_exact():
    x, v, m, p, q = cloud()
    _, a0, a1, a2 = pair_tiers(x, m, q, LAW)
    for s in (0.5, 1.7, 3.0):
        _, b0, b1, b2 = pair_tiers(dilate(x, s), m, q, LAW)
        assert np.allclose(b0, a0 * s**-2, rtol=1e-12)
        assert np.allclose(b1, a1 * s**-3, rtol=1e-12)
        assert np.allclose(b2, a2 * s**-4, rtol=1e-12)

def test_predicted_sign_change_scale_for_a_pair():
    m = np.array([M0, 0.9*M0]); p = node_props(m, M0); q = q_of(p, LAW)
    x = np.array([[0, 0, 0.], [45., 0, 0]])
    _, f0, f1, f2 = pair_tiers(x, m, q, LAW)
    roots = sign_change_scales(f0[0, 1], f1[0, 1], f2[0, 1])
    assert len(roots) == 2
    for s in roots:
        _, g0, g1, g2 = pair_tiers(dilate(x, s), m, q, LAW)
        net = g0[0, 1] - g1[0, 1] + g2[0, 1]
        assert abs(net) < 1e-9 * (g0[0, 1] + g1[0, 1] + g2[0, 1])
        assert np.isclose(node_cancellation(dilate(x, s), m, q, LAW)[0], 1.0, atol=1e-9)
    lo, hi = roots
    sgn = lambda s: np.sign((lambda t: t[1][0, 1] - t[2][0, 1] + t[3][0, 1])(pair_tiers(dilate(x, s), m, q, LAW)))
    assert sgn(0.5*lo) > 0 and sgn(np.sqrt(lo*hi)) < 0 and sgn(2*hi) > 0   # attractive / repulsive / attractive

def test_cancellation_bounds():
    x, v, m, p, q = cloud()
    C = node_cancellation(x, m, q, LAW)
    assert (C >= -1e-12).all() and (C <= 1 + 1e-12).all()

def test_virial_W_equals_potential_combination():
    x, v, m, p, q = cloud(n=25)
    F = force_graph(x, m, q, LAW)
    assert np.isclose(virial_W_direct(x, v, m, F), virial_W_from_potential(x, m, q, LAW), rtol=1e-9)

def test_time_dependent_virial_identity():
    """1/2 d2I/dt2 = 2T + W along a real MULTING trajectory (COM frame)."""
    x, v, m, p, q = cloud(n=30, seed=4)
    dt = 0.005
    r = run(LAW, x, v, m, q, dt, 1.0, every=1)
    I = np.array([moment_of_inertia(xx, m) for xx in r["x"]])
    for k in (50, 100, 150):
        Idd = (I[k+1] - 2*I[k] + I[k-1]) / dt**2
        T = kinetic_com(r["v"][k], m)
        F = force_graph(r["x"][k], m, q, LAW)
        W = virial_W_direct(r["x"][k], r["v"][k], m, F)
        assert np.isclose(0.5*Idd, 2*T + W, rtol=2e-4), (0.5*Idd, 2*T + W)

def test_ballistic_expansion_exact():
    x, v, m, p, q = cloud(n=30)
    H0 = np.linalg.norm(v[0]) / np.linalg.norm(x[0] - (m[:, None]*x).sum(0)/m.sum())
    com = (m[:, None]*x).sum(0)/m.sum()
    H0 = (m*((x-com)*v).sum(1)).sum() / (m*((x-com)**2).sum(1)).sum()
    r = run(LAW, x, v, m, q, 0.02, 4.0, every=50, ballistic=True)
    for t, xx, vv in zip(r["t"], r["x"], r["v"]):
        Ht, s = hubble_diag(xx, vv, m)
        assert np.isclose(Ht, H0/(1 + H0*t), rtol=1e-10)
        assert np.allclose(vv - Ht*(xx - (m[:, None]*xx).sum(0)/m.sum()), 0, atol=1e-9)

from multing.ic import hubble_diag

def test_probe_jacobian_matches_finite_difference():
    x, v, m, p, q = cloud(n=20)
    xp = np.array([3.0, -7.0, 11.0]); qm = 0.7*q.mean()/m.mean()
    Ja = probe_jacobian_analytic(xp, qm, M0, x, m, q, LAW)
    Jn = probe_jacobian_numeric(xp, qm, M0, x, m, q, LAW)
    assert np.allclose(Ja, Jn, rtol=1e-5, atol=1e-9*np.abs(Ja).max())

def test_newtonian_probe_field_is_traceless_and_tiers_break_it():
    x, v, m, p, q = cloud(n=20)
    xp = np.array([3.0, -7.0, 11.0]); qm = q.mean()/m.mean()
    J0 = probe_jacobian_analytic(xp, qm, M0, x, m, q, Law(0, 0))
    assert abs(np.trace(J0)) < 1e-9*np.abs(J0).max()                 # Laplace: div g = 0 outside sources
    J = probe_jacobian_analytic(xp, qm, M0, x, m, q, LAW)
    assert abs(np.trace(J)) > 1e-3*np.abs(J).max()                   # MULTING tiers act as effective sources

def test_probe_response_depends_on_q_over_m_only_with_tiers():
    x, v, m, p, q = cloud(n=20)
    xp = np.array([3.0, -7.0, 11.0])
    a_n = [probe_accel(xp, qm, M0, x, m, q, Law(0, 0)) for qm in (0.0, 1e3)]
    assert np.allclose(a_n[0], a_n[1])                               # equivalence principle in Newtonian limit
    a_t = [probe_accel(xp, qm, M0, x, m, q, LAW) for qm in (0.0, 1e3)]
    assert not np.allclose(a_t[0], a_t[1])                           # violated by tiers (testable prediction)

def test_scalar_encoding_is_rotation_invariant_exactly():
    x, v, m, p, q = cloud(n=60)
    R = random_rotation(np.random.default_rng(0))
    A = encode_scalar(x, v, m, p, M0); B = encode_scalar(x @ R.T, v @ R.T, m, p, M0)
    assert np.allclose(A, B, atol=1e-10)

def test_encoders_do_not_see_the_force_law():
    import inspect
    for f in (encode_scalar, encode_cartesian):
        assert "law" not in inspect.signature(f).parameters

def test_arrowspace_repeat_is_deterministic_enough():
    x, v, m, p, q = cloud(n=60)
    rows = encode_scalar(x, v, m, p, M0)
    a, _, _ = arrowspace_readout(rows); b, _, _ = arrowspace_readout(rows)
    assert spearman(a, b) > 0.999

def _noise_floor(rows, reps=6, scale=1e-12, seed=0):
    base, _, _ = arrowspace_readout(rows)
    rng = np.random.default_rng(seed)
    return float(np.mean([spearman(base, arrowspace_readout(rows + scale*rng.normal(size=rows.shape))[0]) for _ in range(reps)]))

def test_arrowspace_rotation_judged_against_perturbation_floor():
    """ArrowSpace output is exactly repeatable but jumps under ~1e-14 input noise (discrete graph step),
    so rotation invariance is judged against that measured floor, not against 1.0."""
    x, v, m, p, q = cloud(n=60)
    rows = encode_scalar(x, v, m, p, M0)
    floor = _noise_floor(rows)
    assert 0.8 < floor < 1.0
    rots = [spearman(arrowspace_readout(rows)[0],
                     arrowspace_readout(encode_scalar(x @ R.T, v @ R.T, m, p, M0))[0])
            for R in (random_rotation(np.random.default_rng(k)) for k in range(6))]
    assert np.mean(rots) > floor - 0.05
    cart = [spearman(arrowspace_readout(encode_cartesian(x, v, m, p, M0))[0],
                     arrowspace_readout(encode_cartesian(x @ R.T, v @ R.T, m, p, M0))[0])
            for R in (random_rotation(np.random.default_rng(k)) for k in range(6))]
    assert np.mean(rots) > np.mean(cart) + 0.2          # scalar encoding is the rotation-robust one
