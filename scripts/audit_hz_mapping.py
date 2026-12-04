"""Audit of paper Sec. 2.3: does integrating 2A/(1+z) over z give H^2 - H0^2, with A = addot/a ?
Truth test on flat LCDM (known closed form) so no MULTING input is needed."""
import numpy as np
from scipy.integrate import quad
Om, H0 = 0.315, 1.0
H2 = lambda z: H0**2*(Om*(1+z)**3 + 1-Om)
# A = addot/a = H^2 + Hdot = H0^2 (1-Om - Om(1+z)^3/2)
A = lambda z: H0**2*((1-Om) - 0.5*Om*(1+z)**3)
print(" z    true H^2   paper-form H0^2+int 2A/(1+u)du   corrected (1+z)^2[H0^2-2 int A/(1+u)^3 du]")
for z in (0.1,0.5,1.0,2.0):
    paper = H0**2 + quad(lambda u: 2*A(u)/(1+u), 0, z)[0]
    corr = (1+z)**2*(H0**2 - 2*quad(lambda u: A(u)/(1+u)**3, 0, z)[0])
    print(f"{z:4.1f} {H2(z):10.5f} {paper:12.5f} {corr:20.5f}")
