# MULTING N-node simulator: status (2026-12-04)

Run: `uv run pytest` (24 tests) and `uv run python scripts/run_experiments.py` (about 5 s). Output goes to `results/REPORT.md` and `results/results.json`.

## Layout
- `src/multing/physics.py`: pair force (paper Eqs. 1-4), typical-node relations, leapfrog.
- `src/multing/analysis.py`: tier magnitudes, node cancellation C_i, dilation, virial terms, probe Jacobian.
- `src/multing/spectral.py`: cartesian and scalar row encodings, ArrowSpace readout, noise-floor helpers.
- `src/multing/runs.py`: runs that keep snapshots. Ballistic mode switches all forces off.
- `scripts/audit_hz_mapping.py`: audit of the paper's H(z) formula on flat LCDM.

## Checks that pass
Stage A (11): literal paper equations, graph operator vs pairwise sum, PSD Laplacians, momentum and torque, Kepler limit, force = -grad U, second-order energy convergence.
Added (13): exact s^-2, s^-3, s^-4 tier scaling under dilation; predicted sign-change scales; cancellation bounds; virial W = U0 + 2 U1 + 3 U2; time-dependent virial identity along a trajectory; exact ballistic Hubble flow; probe Jacobian vs finite difference; Newtonian probe field traceless; equivalence principle holds in the Newtonian limit and is broken by the tiers; scalar-encoding rotation invariance; encoders take no force-law input; ArrowSpace repeatability; rotation judged against the perturbation floor.

## Findings
1. ArrowSpace is exactly repeatable but any input perturbation from 1e-14 upward drops per-node rank agreement to about 0.97 (min 0.94). Rotation tests must be judged against that floor.
2. Cartesian rows are not rotation-robust (mean rank agreement 0.17). Scalar rows are (0.993, above the floor).
3. Mass, radius and thermal energy have rank correlation 1.0 in this node model. They are one variable.
4. The initial cloud is 99.9% net-repulsive pairs. Tier 1 and tier 2 cancel on a gross budget of 2e17 (code units), leaving net cancellation 0.68.
5. Negative result for per-node cancellation: lambda has rank correlation 0.42 with C_i on held-out clouds, but nearest-neighbour distance alone has -0.69, and a linear model reaches held-out R^2 0.933 with or without lambda.
6. Time series: lambda tracks rms radius, cancellation and H with the same magnitude because all three are monotone in time. MULTING, Newtonian and ballistic runs are not separated. This is not evidence for or against the method.
7. The tiers change the probe response. A probe with q/m = 0 still feels tier 1 from the other nodes. The Newtonian field is traceless; the MULTING field is not.

## Caveats
- N-node clouds, accretion and the node set are my extension; the paper computes one typical pair.
- m0 = 6.03e14 Msun is my inversion of the paper's 0.13 gas-fraction tuning, not a value from the paper.
- The dilation scan keeps velocities fixed, so it is a configuration scan, not a trajectory.
- Stage B (paper-pair H(z) comparison, accretion, convergence in N) and stage C (data) are not done.

## Stage B follow-up (2026-12-05)
- Pair runs: `scripts/stage_b_pair_runs.py` -> `results/STAGE_B_PAIR_RUNS.md`.
- Accretion rule decision: `results/ACCRETION_RULE_DECISION.md` (A comoving baseline, B merger layer, C stress test, D deferred).
- Network runs and departure test: `scripts/stage_b_network_runs.py` -> `results/STAGE_B_NETWORK.md`. Chronometer fit (stage C) still gated.
