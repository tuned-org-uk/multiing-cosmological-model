"""Usage: uv run python scripts/stage_b_reference.py /path/to/zenodo_archive_v25.zip

Only loads the reviewed, checksum-pinned canonical multing_core.py in memory.
Reference: Thomas J. Buckholtz, https://doi.org/10.5281/zenodo.24448265 (CC BY 4.0).
"""
import csv
import hashlib
import sys
import types
import zipfile
from pathlib import Path
import numpy as np
from multing.ic import initial_cloud
from multing.physics import Law, node_props, q_of, GYR_S, MPC_M, MSUN_KG, accel, m0_from_gas_fraction
from multing.stage_b import expand_pair, cloud_expansion


def main(path):
    if hashlib.md5(path.read_bytes()).hexdigest() != '6e4b181560e94e7aefbca3846c3267f2':
        raise ValueError("not the pinned v25 archive")
    upstream = types.ModuleType("buckholtz_v25")
    with zipfile.ZipFile(path) as archive:
        member, = [s for s in archive.namelist() if s.endswith('/code/multing_core.py')]
        exec(compile(archive.read(member),member,'exec'),upstream.__dict__)
    law = Law(1.4233e10,7.7443e17)
    ref = .0233
    z = np.unique(np.r_[np.linspace(0,2.33,23301),ref])
    Q = upstream.addot_over_a(z,law.beta1,law.beta2)/upstream.KMSMPC_TO_SI**2
    y = expand_pair(z,Q,ref,73.04,'minus_Hdot')
    check = upstream.H2_of_z(z,73.04,law.beta1,law.beta2,ref)/upstream.KMSMPC_TO_SI**2
    assert np.allclose(check,y,rtol=1e-12)
    mechanical = expand_pair(z,Q,ref,73.04,'acceleration')
    i = np.flatnonzero(mechanical <= 0)[0]
    zero = z[i-1]+(z[i]-z[i-1])*mechanical[i-1]/(mechanical[i-1]-mechanical[i])
    print(f"Mechanical branch: first H^2 zero at z={zero:.8f}")
    out = Path(__file__).resolve().parents[1]/'results'
    with (out/'stage_b_pair.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['z','archive_H2','mechanical_H2'])
        for zi in (0,ref,.05,.1,.2,.5,1.,1.965,2.33):
            w.writerow([zi,np.interp(zi,z,y),np.interp(zi,z,mechanical)])
    # Compare the same effective radius at z_eff=0.1, integrating BACKWARD from today.
    # This first network experiment uses fixed properties, not the pair accretion model.
    h0 = np.sqrt(y[0]); conv = 1e3*GYR_S/MPC_M
    m0 = upstream.M0_kg/MSUN_KG
    with (out/'stage_b_cloud.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['N','seed','dt_Gyr','z_eff','H_rms','nonhomologous_fraction','min_sep_Mpc'])
        for n in (40,80,120):
            for seed in (1,2,3):
                xx,_,m_orig,_ = initial_cloud(n=n,seed=seed,radius=250*(n/120)**(1/3))
                m = m_orig*(m0/m0_from_gas_fraction())
                q = q_of(node_props(m,m0,H0_kmsmpc=67.4),law)
                for step in (.02,.01):
                    x = xx.copy(); v = h0*conv*(x-np.average(x,axis=0,weights=m))
                    a = accel(x,m,q,law); r0,_,_=cloud_expansion(x,v,m)
                    prev = np.array([0.,h0,0.])
                    for _ in range(round(3/step)):
                        v -= step*a/2; x += -step*v; a=accel(x,m,q,law); v -= step*a/2
                        r,h,e = cloud_expansion(x,v,m); now=np.array([r0/r-1,h/conv,e])
                        if prev[0] < .1 <= now[0]:
                            vals=prev+(.1-prev[0])/(now[0]-prev[0])*(now-prev)
                            d=np.linalg.norm(x[:,None]-x[None],axis=-1);np.fill_diagonal(d,np.inf)
                            w.writerow([n,seed,step,*vals,d.min()]); break
                        prev=now
                    else: raise RuntimeError("no crossing in 3 Gyr")


if __name__ == '__main__':
    main(Path(sys.argv[1]))
