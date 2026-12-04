# Stage B: pair reference and finite-cloud expansion

This audit supersedes the earlier suggestion that the archive might simply have an integration mistake. It does not replace the original exploratory runs.

## What the archive computes

Thomas J. Buckholtz's [version 3 supplement](https://doi.org/10.5281/zenodo.24448265) contains the v25 archive (MD5 6e4b181560e94e7aefbca3846c3267f2). In code/multing_core.py the pair source Q is the signed net force, including accretion, divided by reduced mass and separation. H2_of_z treats Q as minus the time derivative of H. This is consistent with the distinction made in section 4.15 of the [v2 manuscript](https://www.preprints.org/manuscript/202608.0943), but is not the ordinary relative-acceleration interpretation suggested by section 2.3. The difference is physical, not a quadrature bug.

The archive supplies M0=1.193082e45 kg, uses H0=67.4 km/s/Mpc for the critical density, and uses the Planck reference H(z) in the mass accretion rate. The anchor 73.04 is applied at z=0.0233, not today. These inputs differ from the original cloud assumptions. The audit uses the archive's published pair functions directly and checks our independent integrator against its H2_of_z on the same dense grid, not against a refit on the paper's observational grid.

## Controlled comparison

For y=H², both branches use the same Q(z), accretion prescription, rounded SH0ES-anchored couplings and anchor. The archive branch integrates y'=2Q/(1+z); the mechanical branch integrates y'=2(y-Q)/(1+z). Both pass an analytic flat-LCDM check when each is given the appropriate source. At z=1 the branches give H=130.43 and 53.98 km/s/Mpc respectively. The mechanical branch reaches zero H² at z=1.13503; grid refinement from 0.001 to 0.00005 in z changes the crossing by less than 0.000001. Negative H² is an incompatibility with a real expanding solution under this set of inputs. It does not rule out other couplings or imply an observed turnaround.

## Fixed-mass cloud check

We integrated backward from the archive branch's H(0), with 40, 80 and 120 nodes, three seeds, two timesteps, the same nominal number density and the same minimum initial separation. Node masses and radii now use the archive reference normalization, but they are held fixed during each run. No pair accretion term is copied onto multiple neighbours.

For constant masses, H_rms=d(log R_rms)/dt is also the least-squares rate of isotropic expansion about the center of mass. Define z_eff=R_rms(today)/R_rms(t)-1. This is a geometric label, not a photon redshift. At z_eff=0.1 the nine fine-step runs give H_rms=75.04 to 75.95 km/s/Mpc. Halving dt from 0.02 to 0.01 Gyr changes the crossing rate by less than 0.00006 km/s/Mpc. Residual velocities after subtracting the best isotropic expansion are 2.2% to 3.5% of the mass-weighted RMS speed. The archive pair rate at z=0.1 is 72.24 km/s/Mpc. This is a comparison of different systems and evolution laws, not an observational discrepancy. This grid does not establish a large-N limit.

## Reproduce

Download zenodo_archive_v25.zip from the versioned supplement above. From the repository root run:

```sh
uv sync --frozen
uv run pytest -q
uv run python scripts/stage_b_reference.py /path/to/zenodo_archive_v25.zip
```

Outputs: stage_b_pair.csv (squared rates, including nonphysical negative values) and stage_b_cloud.csv (interpolated crossing diagnostics; min_sep_Mpc is measured at the first saved integration endpoint after crossing).

## Gate

Do not fit chronometer data or assign cosmological meaning to a spectral event yet. An independent one-dimensional radial ODE and the three-dimensional two-node integrator agree in separation and expansion rate to relative tolerance 1e-7 after 1 Gyr with fixed properties and no accretion. Next isolate property evolution and the accretion contribution at the pair level. An N-node accretion extension then requires an explicit mass supply and a rule for incoming momentum; the scalar pair correction does not specify those vectors.
