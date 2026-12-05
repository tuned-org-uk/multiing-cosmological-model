# HANDOVER (temporary)

State at 2026-12-05. Delete this file when the steps below are done or moved into issues.

## Where things are
- Repo: https://github.com/tuned-org-uk/multiing-cosmological-model (private, branch main, last code commit e9795bb).
- Local dir: `/home/user/workspace/multing-sim` (uv, Python 3.13, arrowspace 0.30.0). Run `uv run pytest -q` (39 tests pass).
- EPICs #1 to #5. Stage B comments on #2: issuecomment-7414521905 (audit) and issuecomment-7435058278 (pair runs, rule decision, network runs).
- Pinned archive for checks: `/tmp/multing-v25.zip` (Zenodo 10.5281/zenodo.24448265, md5 6e4b181560e94e7aefbca3846c3267f2). Tests that need it skip if absent.

## Done
- Stage A passed. Stage B audit, matched pair runs, accretion rule memo, network runs with the departure test.
- Rule chosen (pending owner confirmation of sign and direction of B): A comoving smooth accretion + B merger term (both signs), C as stress test, D reservoir nodes deferred.

## Next steps
1. Update the EPIC 2 body checklist (not done). Preview in full, post only after an explicit yes.
2. Larger peculiar velocities: scan sigma_v (0.3 now) and T. Check whether rule A damping (peculiar fraction -0.0095) grows.
3. Node-level readout: per-node change in lambda against change in node departure. Compare with nearest-neighbour distance and row speed baselines. Explain the -0.53 seen for rule A (unexplained).
4. Test without velocities in the rows (positions, mass, radius, k only). The current scalar rows contain vr and vt, so the speed baseline is not independent.
5. Noise: mean lambda floor is 1.4e-2 (1e-12 row noise). Reruns shift rho by about 0.01. Use more seeds and a larger effect before any claim.
6. Merger term B: sign and direction are open (paper says the sign is first-pass). Its effect on H at cloud scale is about 0.15 km/s/Mpc, so the cloud cannot fix the sign. Pair runs can. Compare sign + and - on the pair with the archive curve.
7. Pair run: replace archive mdot = 1.1 H_LCDM m with 1.1 H_self m and report the change.
8. Option D (reservoir nodes): design only after the owner confirms. Needs a source for the m(z) growth and a conservation check. Present options with the interview-me skill first.
9. Stage C (chronometer fit) stays gated until steps 6 to 8 are done.
10. Email to the paper author: draft sent to the owner in chat. Send nothing without an explicit yes.

## Cautions
- Eq. 15 of the paper omits a square root. The code uses sqrt(G m / r).
- The archive Q is -dH/dt, not s_ddot/s. Both readings are in `results/STAGE_B_AUDIT.md`.
- Public items (issues, emails) cite public sources only.
