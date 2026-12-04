import numpy as np
from multing.stage_b import cloud_expansion, expand_pair


def test_constant_H_and_coasting_are_distinct():
    z = np.linspace(0, 1, 21)
    assert np.allclose(expand_pair(z, 0*z, .5, 70., "minus_Hdot"), 70**2)
    assert np.allclose(expand_pair(z, 0*z, .5, 70., "acceleration"), (70*(1+z)/1.5)**2)


def test_both_mappings_recover_the_same_lcdm_with_their_own_source():
    z = np.linspace(0, 1, 10001)
    mat = .315*(1+z)**3
    exact = mat+.685
    for mode, Q in [("minus_Hdot",1.5*mat), ("acceleration",.685-.5*mat)]:
        assert np.allclose(expand_pair(z,Q,0.,1.,mode),exact,rtol=1e-8)


def test_cloud_fit_is_frame_independent():
    r = np.eye(3); u = 0.1*r + 99; m = np.arange(1,4)
    _, H, residual = cloud_expansion(r+35,u,m)
    assert np.isclose(H,.1) and residual < 1e-11


def test_isolated_two_node_flow_follows_mechanical_branch():
    """Independent scalar radial ODE vs 3-D KDK; includes all three tiers, no accretion."""
    from scipy.integrate import solve_ivp
    from multing.physics import Law, G, node_props, q_of, leapfrog
    law = Law(1.4233e10,7.7443e17)
    m = np.full(2, 6e14); q = q_of(node_props(m,m[0],67.4),law)[0]
    d0, h0 = 45., .075
    def radial(t, state):
        d, w = state
        f = G*(m[0]**2/d**2-2*law.beta1*q*m[0]/d**3+law.beta2*q*q/d**4)
        return w, -2*f/m[0]
    sol = solve_ivp(radial,(0.,1.),[d0,h0*d0],rtol=1e-12,atol=1e-13)
    assert sol.success
    x = np.array([[-d0/2,0.,0.],[d0/2,0.,0.]])
    xx,vv,_ = leapfrog(x,h0*x,m,np.full(2,q),law,.001,1000,record=1000)
    d,w = sol.y[:,-1]
    assert np.isclose(np.linalg.norm(xx[1]-xx[0]),d,rtol=1e-7)
    assert np.isclose(cloud_expansion(xx,vv,m)[1],w/d,rtol=1e-7)
