import pathlib, types, zipfile
import numpy as np, pytest
from multing.pair_runs import *

ZIP = pathlib.Path("/tmp/multing-v25.zip")

@pytest.mark.skipif(not ZIP.exists(), reason="pinned archive not downloaded")
def test_force_matches_upstream_archive():
    up = types.ModuleType("u"); z = zipfile.ZipFile(ZIP)
    mem, = [s for s in z.namelist() if s.endswith("/code/multing_core.py")]
    exec(compile(z.read(mem), mem, "exec"), up.__dict__)
    for zz in (0.5, 1.0, 1.9):
        Qu = up.addot_over_a(zz, LAW.beta1, LAW.beta2) / up.KMSMPC_TO_SI**2
        s = S0/(1+zz); Qm = accel_s(s, 0.0, "acc_archive")/s/CONV**2
        assert np.isclose(Qm, Qu, rtol=1e-4)

def test_archive_accretion_variant_reproduces_corrected_branch():
    h0, H, zero = curve("acc_archive", [1.0, 1.2])
    assert abs(H[0] - 53.98) < 0.1 and abs(zero - 1.13503) < 3e-4

def test_anchor_is_met_for_every_variant():
    for v in VARIANTS:
        h0, H, _ = curve(v, [Z_REF]); assert abs(H[0] - H_ANCHOR) < 1e-3

def test_accretion_at_rest_conserves_momentum_without_forces():
    """Force-free pair, matter accreted at rest: m * s_dot is constant."""
    nolaw = Law(0.0, 0.0, G=0.0)
    r = integrate("acc_rest", 0.075, z_max=1.0, law=nolaw)
    m = M0 * (1 + r["z"]) ** -1.1
    sdot = r["H"] * CONV * (S0/(1 + r["z"]))
    p = m * sdot
    assert np.allclose(p, p[0], rtol=1e-6)

def test_frozen_equals_evolving_when_properties_do_not_evolve_at_z0():
    # at today (z=0) the two variants have identical acceleration
    s = S0
    assert np.isclose(accel_s(s, 3.0, "frozen"), accel_s(s, 3.0, "evolving"), rtol=1e-12)
