import sys, numpy as np, time
from multing.physics import *
from multing.ic import *
law = Law(1.4233e10, 7.7443e17)
x, v, m, p = initial_cloud(n=int(sys.argv[1]) if len(sys.argv)>1 else 120, seed=1)
q = q_of(p, law)
dt, T = 0.005, 8.0
steps = int(T/dt)
t0=time.time()
rec=[]
for s in range(0, steps, 40):
    x, v, _ = leapfrog(x, v, m, q, law, dt, 40)
    H, sr = hubble_diag(x, v, m)
    d = np.linalg.norm(x[:,None]-x[None],axis=-1)+np.eye(len(m))*1e9
    rec.append(((s+40)*dt, H, sr, d.min()))
    if (s//40)%20==0: print(f"t={rec[-1][0]:.2f} Gyr H={H/ (1e3/MPC_M*GYR_S):.2f} km/s/Mpc rms={sr:.1f} Mpc dmin={d.min():.1f}")
print("elapsed", time.time()-t0)
