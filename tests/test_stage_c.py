import pathlib, numpy as np, pytest
from multing.stage_c import *

ZIP = pathlib.Path("/tmp/multing-v25.zip")
pytestmark = pytest.mark.skipif(not ZIP.exists(), reason="pinned archive not downloaded")

def test_table2_reproduced_by_own_force_code():
    d = load_data(str(ZIP)); assert len(d[0]) == 33
    assert abs(chi2(d, *PAPER_B)[0] - 15.78) < 0.01
    assert abs(chi2(d, *PAPER_B_FREE, H_anchor=73.22)[0] - 15.75) < 0.01

def test_anchor_is_met_and_accretion_matters_at_fixed_couplings():
    d = load_data(str(ZIP))
    assert abs(H_curve([Z_REF], *PAPER_B)[0] - 73.04) < 1e-6
    assert chi2(d, *PAPER_B, alpha=0.0)[0] > chi2(d, *PAPER_B)[0] + 1.0

def test_single_coupling_one_percent_change_roughly_doubles_chi2():
    d = load_data(str(ZIP)); c0 = chi2(d, *PAPER_B)[0]
    assert chi2(d, PAPER_B[0] * 1.01, PAPER_B[1])[0] > 1.7 * c0
