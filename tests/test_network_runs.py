import numpy as np
from multing.network_runs import *
from multing.network_runs import _w_com
from multing.ic import initial_cloud
from multing.physics import Law, G
from multing.runs import run
from multing.physics import q_of, node_props, m0_from_gas_fraction

LAW = Law(1.4233e10, 7.7443e17)
NOFORCE = Law(0.0, 0.0, G=0.0)

def cloud(n=40, sigma=0.0, seed=3):
    x, v, m, p = initial_cloud(n=n, seed=seed, sigma_v=sigma)
    return x, v, m

def test_rule_A_has_no_momentum_term_on_a_uniform_flow():
    x, v, m = cloud()                         # v = H x exactly (sigma = 0), COM frame
    aA = NetworkModel(x, v, m, LAW, "A").acc(x, v)
    aE = NetworkModel(x, v, m, LAW, "evolving").acc(x, v)
    assert np.max(np.abs(aA - aE)) < 1e-9

def test_rule_C_conserves_node_momentum_without_forces():
    x, v, m = cloud(sigma=0.3)
    mod = NetworkModel(x, v, m, NOFORCE, "C")
    o = mod.run(3.0, nsnap=4)
    p = [mod.state(X, V)[1][:, None] * V for X, V in zip(o["x"], o["v"])]
    assert np.allclose(p[-1], p[0], rtol=1e-6, atol=1e-6)

def test_evolving_keeps_velocity_without_forces():
    x, v, m = cloud(sigma=0.3)
    o = NetworkModel(x, v, m, NOFORCE, "evolving").run(3.0, nsnap=3)
    assert np.allclose(o["v"][-1], v, atol=1e-8)

def test_merger_term_is_inward_and_matches_formula():
    x, v, m = cloud()
    base = NetworkModel(x, v, m, LAW, "A"); plus = NetworkModel(x, v, m, LAW, "A+B+"); minus = NetworkModel(x, v, m, LAW, "A+B-")
    dB = plus.acc(x, v) - base.acc(x, v)
    assert np.allclose(minus.acc(x, v) - base.acc(x, v), -dB)
    r = x - _w_com(x, plus.w); rh = r / np.linalg.norm(r, axis=1)[:, None]
    assert np.all((dB * rh).sum(1) < 0)
    z, mm, p = plus.state(x, v); Hc = cloud_scale(x, v, plus.w)[1]
    expect = 1.1 * Hc * (1/3) * 0.25 * np.sqrt(G * mm / p.r)
    assert np.allclose(np.linalg.norm(dB, axis=1), expect, rtol=1e-9)

def test_frozen_matches_plain_leapfrog():
    x, v, m = cloud(n=30, sigma=0.3)
    mref = m0_from_gas_fraction()
    p = node_props(m, mref, 73.04, 0.0)
    ref = run(LAW, x.copy(), v.copy(), m, q_of(p, LAW), dt=0.002, T=1.0, every=500)
    o = NetworkModel(x, v, m, LAW, "frozen").run(1.0, nsnap=2)
    assert np.max(np.abs(o["x"][-1] - ref["x"][-1])) < 1e-3

def test_solver_tolerance_converged():
    x, v, m = cloud(n=40, sigma=0.3)
    mod = NetworkModel(x, v, m, LAW, "A+B+")
    a = mod.run(4.0, nsnap=3, rtol=1e-9, atol=1e-9)["rec"][-1]["s"]
    b = mod.run(4.0, nsnap=3, rtol=1e-11, atol=1e-11)["rec"][-1]["s"]
    assert abs(a - b) / b < 1e-7

def test_network_protocol_reduces_to_pair_q():
    from multing.protocol import q_net, KMS
    s = 60.0
    mref = m0_from_gas_fraction()
    x = np.array([[s/2, 0, 0], [-s/2, 0, 0]]); v = np.zeros((2, 3)); m = np.array([mref, mref])
    mod = NetworkModel(x, v, m, LAW, "evolving")
    z, mm, p = mod.state(x, v)
    q = q_of(p, LAW)[0]
    f = LAW.G * (mm[0]**2 / s**2 - 2 * LAW.beta1 * q * mm[0] / s**3 + LAW.beta2 * q * q / s**4)
    expect = -2 * f / mm[0] / s * KMS**2
    assert np.isclose(q_net(mod, x, v), expect, rtol=1e-9)
